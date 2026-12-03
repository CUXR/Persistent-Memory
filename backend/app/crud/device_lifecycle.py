"""Conversation lifecycle for device intake (#49), evaluated on capture time.

Every request for an owner/device runs inside one transaction that first
locks the device row (`lock_device`), then applies its upload with
`DeviceLifecycle`. Nothing is kept in server memory between requests.

Rules (agreed prototype assumptions):

- A conversation starts at the first detected speech while a person is
  visible: the latest face check at or before the speech, if it is at most
  FACE_STALE old, or else the first check within FACE_CHECK_INTERVAL after it.
- Presence is inferred between consecutive face checks of the same person.
  One check with no face, or a different person, ends the conversation at that
  check. Missing checks (a transport outage) are not failures.
- A conversation ends after SILENCE_END without speech; its end is its last speech.
- It qualifies when first-to-last speech spans at least QUALIFY_AFTER and the
  face was confirmed through that point. Trailing silence never counts.
- Ending a provisional conversation deletes it, its transcript, and its audio,
  as soon as audio has arrived through its end. Qualified conversations stay.
- Uploads of each stream are applied in capture order. An upload older than
  one already applied is "late": a late frame changes nothing, and late audio
  only fills conversations that still exist. Nothing ever starts before the
  device boundary, so late uploads cannot recreate a deleted conversation.
- Frames and audio upload independently. Speech that could start a
  conversation waits, in order, until a face check covering it arrives (at
  most FRAME_WAIT); speech after a failed check that arrived before that check
  is detached and placed again.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from uuid import UUID, uuid4

from sqlalchemy import delete, exists, select
from sqlalchemy.orm import Session

from ..models.device import (
    CaptureDevice, DeviceAudioChunk, DeviceConversation, DeviceFaceCheck, DeviceSpeechSpan,
    DeviceTranscriptSegment,
)

QUALIFY_AFTER = timedelta(seconds=60)
SILENCE_END = timedelta(seconds=60)
FACE_CHECK_INTERVAL = timedelta(seconds=5)
# A check this old still shows who is visible when speech starts: one missed check.
FACE_STALE = timedelta(seconds=10)
# ASR timing may start slightly before the speech detector's span.
SEGMENT_TOLERANCE = timedelta(milliseconds=500)
# Face checks older than this before the device's latest boundary or audio can never be consulted again.
FACE_HISTORY = timedelta(minutes=2)
# Speech waits at most this long, in audio time, for the face check that covers it.
FRAME_WAIT = timedelta(seconds=60)
MAX_ATTEMPTS = 3
# A claim older than this belongs to a worker that died; another request may take it over.
STALE_CLAIM = timedelta(minutes=5)

ZERO = timedelta(0)


def utc(value: datetime) -> datetime:
    """SQLite returns naive datetimes; everything is stored in UTC."""
    return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)


def _later(a: datetime | None, b: datetime) -> datetime:
    return b if a is None else max(utc(a), b)


def lock_device(session: Session, owner_id: UUID, device_key: str) -> CaptureDevice:
    """Create the owner's device row if needed and lock it for this transaction.

    The insert comes first so that SQLite takes its write lock immediately;
    PostgreSQL holds the row lock from SELECT ... FOR UPDATE.
    """
    dialect = session.get_bind().dialect.name
    if dialect == "postgresql":
        from sqlalchemy.dialects.postgresql import insert
    elif dialect == "sqlite":
        from sqlalchemy.dialects.sqlite import insert
    else:  # pragma: no cover - only PostgreSQL and SQLite are supported
        raise RuntimeError(f"Unsupported database dialect {dialect}")
    now = datetime.now(timezone.utc)
    session.execute(insert(CaptureDevice).values(
        id=uuid4(), user_id=owner_id, device_key=device_key, created_at=now, updated_at=now,
    ).on_conflict_do_nothing(index_elements=["user_id", "device_key"]))
    return session.scalars(
        select(CaptureDevice)
        .where(CaptureDevice.user_id == owner_id, CaptureDevice.device_key == device_key)
        .with_for_update()
        .execution_options(populate_existing=True)
    ).one()


@dataclass(frozen=True)
class Span:
    start: datetime
    end: datetime


@dataclass(frozen=True)
class TranscriptPiece:
    """Transcriber output. Times are seconds from the start of the chunk."""

    start: float
    end: float
    text: str
    speaker: str = "unknown"
    confidence: float | None = None


@dataclass(frozen=True)
class _HeldSegment:
    chunk_id: UUID
    start_at: datetime
    end_at: datetime
    speaker: str
    text: str
    confidence: float | None
    is_final: bool


class DeviceLifecycle:
    """Applies one upload to a locked device. Call `finish()` before committing."""

    def __init__(self, session: Session, device: CaptureDevice) -> None:
        self.session = session
        self.device = device
        # Audio files to delete once the transaction commits.
        self.deleted_files: list[str] = []
        self.deleted_conversations: list[UUID] = []

    # ── Uploads ──────────────────────────────────────────────

    def apply_frame(self, captured_at: datetime, person_id: UUID | None) -> str:
        """Record one face check. Returns "in_order" or "late"."""
        t = utc(captured_at)
        device = self.device
        if device.last_frame_at is not None and t <= utc(device.last_frame_at):
            return "late"
        self.session.add(DeviceFaceCheck(device_id=device.id, captured_at=t, person_id=person_id))
        device.last_frame_at, device.last_frame_person_id = t, person_id
        self.session.flush()
        conversation = self.open_conversation()
        if conversation is not None:
            if person_id is not None and person_id == conversation.person_id:
                conversation.face_confirmed_through = _later(conversation.face_confirmed_through, t)
                self._maybe_qualify(conversation)
            else:
                self._end_by_face(conversation, t, "person_changed" if person_id else "face_lost")
        self._drain_waiting()
        return "in_order"

    def apply_audio(
        self, chunk: DeviceAudioChunk | None, started_at: datetime, ended_at: datetime, spans: list[Span],
    ) -> str:
        """Apply one audio chunk and its detected speech. Returns "in_order" or "late".

        `chunk` is None when the chunk has no speech and nothing was stored.
        """
        end = utc(ended_at)
        in_order = self.device.audio_through is None or end > utc(self.device.audio_through)
        for span in sorted(spans, key=lambda s: s.start):
            assert chunk is not None, "speech needs a stored chunk"
            self._place_span(span, chunk.id, allow_create=in_order)
        # Advance only after every span is placed, so no conversation is decided
        # before this chunk's speech has been attached to it.
        if in_order:
            self.device.audio_through = end
            self._expire_waiting()
            conversation = self.open_conversation()
            if conversation is not None and end - utc(conversation.last_speech_at) >= SILENCE_END:
                self._end_by_silence(conversation)
        self._finalize_ended()
        return "in_order" if in_order else "late"

    # ── Transcription and extraction bookkeeping ─────────────

    def claim_chunk(self, chunk_id: UUID | None = None) -> tuple[DeviceAudioChunk, UUID] | None:
        """Claim a chunk that needs transcription: the given one, or the oldest."""
        now = datetime.now(timezone.utc)
        # Speech still waiting for a face check has no conversation to receive its text yet.
        query = select(DeviceAudioChunk).where(
            DeviceAudioChunk.device_id == self.device.id,
            ~exists().where(DeviceSpeechSpan.chunk_id == DeviceAudioChunk.id,
                            DeviceSpeechSpan.conversation_id.is_(None)),
        )
        if chunk_id is not None:
            query = query.where(DeviceAudioChunk.id == chunk_id)
        for chunk in self.session.scalars(query.order_by(DeviceAudioChunk.started_at)):
            if _claimable(chunk.transcription_status, chunk.attempts, chunk.claimed_at, now):
                attempt = uuid4()
                chunk.transcription_status, chunk.attempt_id = "processing", attempt
                chunk.claimed_at, chunk.attempts = now, chunk.attempts + 1
                return chunk, attempt
        return None

    def record_transcription(self, chunk_id: UUID, attempt_id: UUID, pieces: list[TranscriptPiece]) -> bool:
        """Store a chunk's transcript. Returns False when the result is stale.

        Each piece goes to the conversation whose time window contains its
        start. Pieces outside every remaining conversation are dropped, so a
        slow transcriber cannot recreate a deleted conversation. Retries
        replace the chunk's earlier segments rather than duplicating them.
        """
        chunk = self.session.get(DeviceAudioChunk, chunk_id)
        if (chunk is None or chunk.device_id != self.device.id
                or chunk.transcription_status != "processing" or chunk.attempt_id != attempt_id):
            return False
        self.session.execute(delete(DeviceTranscriptSegment).where(DeviceTranscriptSegment.chunk_id == chunk.id))
        base = utc(chunk.started_at)
        for piece in pieces:
            text = " ".join(piece.text.split())
            if not text:
                continue
            start = base + timedelta(seconds=piece.start)
            conversation = self._covering(start, SEGMENT_TOLERANCE)
            if conversation is not None:
                self.session.add(DeviceTranscriptSegment(
                    conversation_id=conversation.id, chunk_id=chunk.id, start_at=start,
                    end_at=base + timedelta(seconds=max(piece.end, piece.start)), speaker=piece.speaker,
                    text=text, confidence=piece.confidence,
                ))
        chunk.transcription_status, chunk.error, chunk.claimed_at = "complete", None, None
        return True

    def fail_transcription(self, chunk_id: UUID, attempt_id: UUID, error: str) -> None:
        chunk = self.session.get(DeviceAudioChunk, chunk_id)
        if chunk is not None and chunk.attempt_id == attempt_id and chunk.transcription_status == "processing":
            chunk.transcription_status, chunk.error, chunk.claimed_at = "failed", error[:2000], None

    def claim_extraction(self) -> tuple[DeviceConversation, UUID] | None:
        """Claim an ended, qualified conversation whose transcription has settled."""
        now = datetime.now(timezone.utc)
        candidates = self.session.scalars(
            select(DeviceConversation).where(
                DeviceConversation.device_id == self.device.id,
                DeviceConversation.status == "qualified",
                DeviceConversation.extraction_status.is_not(None),
            ).order_by(DeviceConversation.started_at)
        )
        for conversation in candidates:
            if not _claimable(conversation.extraction_status, conversation.extraction_attempts,
                              conversation.extraction_claimed_at, now):
                continue
            if self._transcription_unsettled(conversation.id, now):
                continue
            attempt = uuid4()
            conversation.extraction_status, conversation.extraction_attempt_id = "processing", attempt
            conversation.extraction_claimed_at = now
            conversation.extraction_attempts += 1
            return conversation, attempt
        return None

    def finish_extraction(self, conversation_id: UUID, attempt_id: UUID, *, episode_id: UUID | None = None,
                          error: str | None = None) -> None:
        conversation = self.session.get(DeviceConversation, conversation_id)
        if (conversation is None or conversation.extraction_attempt_id != attempt_id
                or conversation.extraction_status != "processing"):
            return
        conversation.extraction_claimed_at = None
        if error is None:
            conversation.extraction_status, conversation.episode_id = "complete", episode_id
            conversation.extraction_error = None
        else:
            conversation.extraction_status, conversation.extraction_error = "failed", error[:2000]

    # ── Queries ──────────────────────────────────────────────

    def open_conversation(self) -> DeviceConversation | None:
        return self.session.scalar(
            select(DeviceConversation).where(
                DeviceConversation.device_id == self.device.id, DeviceConversation.ended_at.is_(None),
            ).order_by(DeviceConversation.started_at.desc()).limit(1)
        )

    def latest_conversation(self) -> DeviceConversation | None:
        return self.session.scalar(
            select(DeviceConversation).where(DeviceConversation.device_id == self.device.id)
            .order_by(DeviceConversation.started_at.desc()).limit(1)
        )

    def _covering(self, t: datetime, tolerance: timedelta = ZERO) -> DeviceConversation | None:
        """The conversation whose window [start, end) contains t, allowing
        `tolerance` before a start."""
        base = select(DeviceConversation).where(DeviceConversation.device_id == self.device.id)
        before = self.session.scalar(
            base.where(DeviceConversation.started_at <= t)
            .order_by(DeviceConversation.started_at.desc()).limit(1)
        )
        if before is not None and (before.ended_at is None or t < utc(before.ended_at)):
            return before
        if tolerance > ZERO:
            return self.session.scalar(
                base.where(DeviceConversation.started_at > t, DeviceConversation.started_at <= t + tolerance)
                .order_by(DeviceConversation.started_at).limit(1)
            )
        return None

    def _visible_at(self, t: datetime) -> tuple[UUID | None, datetime | None]:
        """Who was visible at time t, and the face check that says so."""
        checks = select(DeviceFaceCheck).where(DeviceFaceCheck.device_id == self.device.id)
        before = self.session.scalar(
            checks.where(DeviceFaceCheck.captured_at <= t).order_by(DeviceFaceCheck.captured_at.desc()).limit(1)
        )
        if before is not None and t - utc(before.captured_at) <= FACE_STALE:
            return before.person_id, utc(before.captured_at)
        after = self.session.scalar(
            checks.where(DeviceFaceCheck.captured_at > t).order_by(DeviceFaceCheck.captured_at).limit(1)
        )
        if after is not None and utc(after.captured_at) - t <= FACE_CHECK_INTERVAL:
            return after.person_id, utc(after.captured_at)
        return None, None

    def _spans(self, conversation_id: UUID) -> list[DeviceSpeechSpan]:
        return list(self.session.scalars(
            select(DeviceSpeechSpan).where(DeviceSpeechSpan.conversation_id == conversation_id)
        ))

    def _transcription_unsettled(self, conversation_id: UUID, now: datetime) -> bool:
        chunks = self.session.execute(
            select(DeviceAudioChunk.transcription_status, DeviceAudioChunk.attempts, DeviceAudioChunk.claimed_at)
            .join(DeviceSpeechSpan, DeviceSpeechSpan.chunk_id == DeviceAudioChunk.id)
            .where(DeviceSpeechSpan.conversation_id == conversation_id)
        ).all()
        return any(status in ("pending", "processing") or _claimable(status, attempts, claimed, now)
                   for status, attempts, claimed in chunks)

    # ── Lifecycle ────────────────────────────────────────────

    def _place_span(self, span: Span, chunk_id: UUID, *, allow_create: bool) -> None:
        start, end = utc(span.start), utc(span.end)
        conversation = self._covering(start)
        if conversation is not None:
            if (allow_create and conversation.ended_at is None
                    and start - utc(conversation.last_speech_at) >= SILENCE_END):
                self._end_by_silence(conversation)
            else:
                if conversation.ended_at is not None:
                    end = min(end, utc(conversation.ended_at))
                self.session.add(DeviceSpeechSpan(
                    device_id=self.device.id, conversation_id=conversation.id, chunk_id=chunk_id, start_at=start, end_at=end))
                conversation.last_speech_at = _later(conversation.last_speech_at, end)
                self._maybe_qualify(conversation)
                return
        if not allow_create:
            return
        if self.device.boundary_at is not None and start < utc(self.device.boundary_at):
            return
        if not self._decidable(start) or self._waiting_before(start):
            # The face check for this time has not arrived yet; keep the speech in order until it does.
            self.session.add(DeviceSpeechSpan(
                device_id=self.device.id, conversation_id=None, chunk_id=chunk_id, start_at=start, end_at=end))
            return
        person_id, check_at = self._visible_at(start)
        if person_id is None:
            return
        self._settle_provisional()
        conversation = DeviceConversation(
            id=uuid4(), user_id=self.device.user_id, device_id=self.device.id, person_id=person_id,
            status="provisional", started_at=start, last_speech_at=end, face_confirmed_through=check_at,
        )
        self.session.add(conversation)
        self.session.add(DeviceSpeechSpan(
            device_id=self.device.id, conversation_id=conversation.id, chunk_id=chunk_id, start_at=start, end_at=end))
        self.device.boundary_at = _later(self.device.boundary_at, start)
        self.session.flush()
        # Face checks that arrived ahead of this audio still apply.
        later_checks = self.session.scalars(
            select(DeviceFaceCheck).where(
                DeviceFaceCheck.device_id == self.device.id, DeviceFaceCheck.captured_at > check_at,
            ).order_by(DeviceFaceCheck.captured_at)
        ).all()
        for check in later_checks:
            if check.person_id == person_id:
                conversation.face_confirmed_through = utc(check.captured_at)
            else:
                self._end_by_face(conversation, utc(check.captured_at),
                                  "person_changed" if check.person_id else "face_lost")
                return
        self._maybe_qualify(conversation)

    # ── Speech waiting for a face check ──────────────────────

    def _decidable(self, t: datetime) -> bool:
        """Whether frames have arrived far enough to say who was visible at t.

        Frames apply in capture order, so once the latest one is no older than
        FACE_STALE before t, no earlier frame can still change the answer.
        """
        last = self.device.last_frame_at
        return last is not None and utc(last) >= t - FACE_STALE

    def _waiting(self) -> list[DeviceSpeechSpan]:
        return list(self.session.scalars(select(DeviceSpeechSpan).where(
            DeviceSpeechSpan.device_id == self.device.id, DeviceSpeechSpan.conversation_id.is_(None),
        ).order_by(DeviceSpeechSpan.start_at)))

    def _waiting_before(self, t: datetime) -> bool:
        return self.session.scalar(select(exists().where(
            DeviceSpeechSpan.device_id == self.device.id, DeviceSpeechSpan.conversation_id.is_(None),
            DeviceSpeechSpan.start_at < t,
        )))

    def _drain_waiting(self) -> None:
        """Place waiting speech, oldest first, as far as face checks now allow."""
        for row in self._waiting():
            span = Span(utc(row.start_at), utc(row.end_at))
            if not self._decidable(span.start):
                break
            chunk_id = row.chunk_id
            self.session.delete(row)
            self.session.flush()
            self._place_span(span, chunk_id, allow_create=True)

    def _expire_waiting(self) -> None:
        """Frames this far behind the audio are treated as showing no one."""
        audio = self.device.audio_through
        if audio is None:
            return
        for row in self._waiting():
            if utc(audio) - utc(row.start_at) < FRAME_WAIT:
                break
            self.session.delete(row)
        self.session.flush()

    def _end_by_silence(self, conversation: DeviceConversation) -> None:
        conversation.ended_at, conversation.end_reason = utc(conversation.last_speech_at), "silence"
        self.device.boundary_at = _later(self.device.boundary_at, utc(conversation.ended_at))
        self._finalize(conversation)

    def _end_by_face(self, conversation: DeviceConversation, t: datetime, reason: str) -> None:
        """End at a failed face check. Speech captured after it, which can
        arrive before the frame does, is detached and placed again."""
        orphans = [s for s in self._spans(conversation.id) if utc(s.start_at) >= t]
        held = [
            _HeldSegment(s.chunk_id, utc(s.start_at), utc(s.end_at), s.speaker, s.text, s.confidence, s.is_final)
            for s in self.session.scalars(select(DeviceTranscriptSegment).where(
                DeviceTranscriptSegment.conversation_id == conversation.id,
                DeviceTranscriptSegment.start_at >= t,
            ))
        ]
        orphan_spans = [(Span(utc(s.start_at), utc(s.end_at)), s.chunk_id) for s in orphans]
        for row in orphans:
            self.session.delete(row)
        self.session.execute(delete(DeviceTranscriptSegment).where(
            DeviceTranscriptSegment.conversation_id == conversation.id, DeviceTranscriptSegment.start_at >= t,
        ))
        self.session.flush()
        remaining = self._spans(conversation.id)
        self.device.boundary_at = _later(self.device.boundary_at, t)
        if not remaining:
            # The face check predates all of its speech: it never was a conversation.
            self._delete(conversation)
        else:
            conversation.ended_at, conversation.end_reason = t, reason
            conversation.last_speech_at = max(utc(s.end_at) for s in remaining)
            self._finalize(conversation)
        for span, chunk_id in sorted(orphan_spans, key=lambda item: item[0].start):
            self._place_span(span, chunk_id, allow_create=True)
        for segment in held:
            target = self._covering(segment.start_at, SEGMENT_TOLERANCE)
            if target is not None:
                self.session.add(DeviceTranscriptSegment(
                    conversation_id=target.id, chunk_id=segment.chunk_id, start_at=segment.start_at,
                    end_at=segment.end_at, speaker=segment.speaker, text=segment.text,
                    confidence=segment.confidence, is_final=segment.is_final,
                ))

    def _qualifies(self, conversation: DeviceConversation) -> bool:
        """First-to-last speech reaches QUALIFY_AFTER within confirmed face presence."""
        confirmed = utc(conversation.face_confirmed_through)
        reach = [min(utc(s.end_at), confirmed) for s in self._spans(conversation.id)
                 if utc(s.start_at) <= confirmed]
        return bool(reach) and max(reach) - utc(conversation.started_at) >= QUALIFY_AFTER

    def _maybe_qualify(self, conversation: DeviceConversation) -> None:
        self.session.flush()
        if conversation.status == "provisional" and self._qualifies(conversation):
            conversation.status = "qualified"
            conversation.qualified_at = utc(conversation.started_at) + QUALIFY_AFTER
            if conversation.ended_at is not None:
                conversation.extraction_status = "pending"

    def _finalize(self, conversation: DeviceConversation) -> None:
        """Decide an ended conversation once audio has arrived through its end."""
        self._maybe_qualify(conversation)
        if conversation.status == "qualified":
            if conversation.extraction_status is None:
                conversation.extraction_status = "pending"
            return
        audio = self.device.audio_through
        if audio is not None and utc(audio) >= utc(conversation.ended_at):
            self._delete(conversation)

    def _finalize_ended(self) -> None:
        for conversation in self.session.scalars(select(DeviceConversation).where(
            DeviceConversation.device_id == self.device.id, DeviceConversation.status == "provisional",
            DeviceConversation.ended_at.is_not(None),
        )).all():
            self._finalize(conversation)

    def _settle_provisional(self) -> None:
        """Before starting a conversation, decide any ended provisional one now."""
        for conversation in self.session.scalars(select(DeviceConversation).where(
            DeviceConversation.device_id == self.device.id, DeviceConversation.status == "provisional",
        )).all():
            if conversation.ended_at is None:
                raise RuntimeError("Cannot start a conversation while another is open")
            self._maybe_qualify(conversation)
            if conversation.status == "provisional":
                self._delete(conversation)

    def _delete(self, conversation: DeviceConversation) -> None:
        self.session.execute(delete(DeviceTranscriptSegment).where(
            DeviceTranscriptSegment.conversation_id == conversation.id))
        self.session.execute(delete(DeviceSpeechSpan).where(DeviceSpeechSpan.conversation_id == conversation.id))
        self.deleted_conversations.append(conversation.id)
        self.session.delete(conversation)
        self.session.flush()

    # ── Request-time cleanup ─────────────────────────────────

    def finish(self) -> None:
        """Delete audio no conversation uses, and face checks too old to matter."""
        self.session.flush()
        unused = self.session.scalars(select(DeviceAudioChunk).where(
            DeviceAudioChunk.device_id == self.device.id,
            ~exists().where(DeviceSpeechSpan.chunk_id == DeviceAudioChunk.id),
        )).all()
        for chunk in unused:
            self.session.execute(delete(DeviceTranscriptSegment).where(
                DeviceTranscriptSegment.chunk_id == chunk.id))
            self.deleted_files.append(chunk.audio_path)
            self.session.delete(chunk)
        horizons = [utc(t) for t in (self.device.boundary_at, self.device.audio_through) if t is not None]
        if horizons:
            self.session.execute(delete(DeviceFaceCheck).where(
                DeviceFaceCheck.device_id == self.device.id,
                DeviceFaceCheck.captured_at < max(horizons) - FACE_HISTORY,
            ))
        self.session.flush()


def _claimable(status: str | None, attempts: int, claimed_at: datetime | None, now: datetime) -> bool:
    if status == "pending":
        return True
    if status == "failed":
        return attempts < MAX_ATTEMPTS
    if status == "processing":
        return claimed_at is None or now - utc(claimed_at) >= STALE_CLAIM
    return False


__all__ = [
    "DeviceLifecycle",
    "FACE_CHECK_INTERVAL",
    "FACE_STALE",
    "MAX_ATTEMPTS",
    "QUALIFY_AFTER",
    "SILENCE_END",
    "Span",
    "TranscriptPiece",
    "lock_device",
    "utc",
]
