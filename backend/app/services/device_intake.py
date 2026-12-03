"""Device intake (#49): frame and audio uploads, lifecycle, and follow-up work.

A request stores its upload and applies it to the conversation lifecycle in
one transaction before it is acknowledged. Model work that the response does
not need (transcription, memory extraction) runs afterwards through
`process_pending`, which any later request also resumes, so a crashed worker
only delays it. Models are injected through `DeviceHooks`; see
`app/services/device_models.py` for the defaults.
"""
from __future__ import annotations

import base64
import binascii
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import io
import json
import logging
import os
from math import gcd
from pathlib import Path
from typing import Protocol
from uuid import UUID, uuid4

import numpy as np
from sqlalchemy import and_, exists, func, or_, select
from sqlalchemy.orm import Session, sessionmaker

from audio_pipeline.segment import SAMPLE_RATE
from ..crud.briefing_queries import PersonNotFoundError
from ..crud.device_lifecycle import (
    DeviceLifecycle, MAX_ATTEMPTS, Span, TranscriptPiece, lock_device, utc,
)
from ..crud.memory_store import MemoryStore
from ..crud.person_resolver import is_unnamed, person_name
from ..models.device import (
    CaptureDevice, DeviceAudioChunk, DeviceConversation, DeviceSpeechSpan, DeviceTranscriptSegment,
    DeviceUpload,
)
from ..models.person import Person
from ..models.user import User
from ..schema.briefing import Brief
from ..schema.device import (
    AudioReceipt, AudioUploadStatus, CaptureConversation, CaptureConversationDetail,
    CaptureConversationPage, ConversationRef, IntakeAck, TranscriptMatch, TranscriptSearchResult,
    TranscriptSegmentOut,
)
from .briefing import BriefingService

logger = logging.getLogger("app.services.device_intake")

MAX_FRAME_BYTES = 5 * 1024 * 1024
MAX_AUDIO_BYTES = 4 * 1024 * 1024
MIN_AUDIO_SECONDS = 0.5
MAX_AUDIO_SECONDS = 15.0
# Uploads stamped further ahead of the server clock than this are rejected.
MAX_CLOCK_AHEAD = timedelta(minutes=5)
FRAME_TYPES = {"image/jpeg", "image/png"}
AUDIO_TYPES = {"audio/wav", "audio/x-wav", "audio/wave", "audio/vnd.wave"}
PREVIEW_CHARS = 160
# Bounds one background pass so a request's follow-up work always ends.
MAX_BACKGROUND_STEPS = 20


# ── Errors ───────────────────────────────────────────────────


class IntakeError(Exception):
    status_code = 400

    def __init__(self, detail: str) -> None:
        super().__init__(detail)
        self.detail = detail


class InvalidUpload(IntakeError):
    status_code = 422


class UnsupportedMediaType(IntakeError):
    status_code = 415


class UploadTooLarge(IntakeError):
    status_code = 413


class IdempotencyConflict(IntakeError):
    status_code = 409


class ModelUnavailable(IntakeError):
    """A model needed to answer the request could not run. Retry later."""

    status_code = 503


class NotFound(IntakeError):
    status_code = 404


# ── Pluggable models ─────────────────────────────────────────


@dataclass(frozen=True)
class FaceObservation:
    """The conversation partner in a frame: the largest recognized face, if any."""

    person_id: UUID | None
    faces_detected: int


class FaceIdentifier(Protocol):
    def identify(self, session_factory: sessionmaker[Session], owner_id: UUID, image: bytes) -> FaceObservation:
        """Raise InvalidUpload for an undecodable image, ModelUnavailable if the model cannot run."""


class SpeechDetector(Protocol):
    def detect(self, audio: np.ndarray) -> list[tuple[float, float]]:
        """Speech spans, in seconds, in mono float32 audio at 16 kHz."""


class ChunkTranscriber(Protocol):
    def transcribe(self, audio_path: Path, speech: list[tuple[float, float]]) -> list[TranscriptPiece]:
        """Transcribe a retained chunk. Piece times are seconds from the chunk start."""


@dataclass(frozen=True)
class ExtractionJob:
    conversation_id: UUID
    person_id: UUID
    started_at: datetime
    ended_at: datetime
    wearer_name: str
    interlocutor_name: str
    transcript: str


class ConversationExtractor(Protocol):
    def extract(self, store: MemoryStore, job: ExtractionJob) -> UUID:
        """Extract and save memories for a qualified conversation; return the episode ID."""


@dataclass
class DeviceHooks:
    face: FaceIdentifier
    speech: SpeechDetector
    audio_directory: Path
    # None leaves chunks pending, and conversations pending extraction, until configured.
    transcriber: ChunkTranscriber | None = None
    extractor: ConversationExtractor | None = None


@dataclass(frozen=True)
class UploadMeta:
    upload_id: UUID
    sequence: int
    captured_at: datetime

    def __post_init__(self) -> None:
        if self.captured_at.tzinfo is None or self.captured_at.utcoffset() is None:
            raise InvalidUpload("X-Captured-At must include a timezone")
        if self.sequence < 0:
            raise InvalidUpload("X-Capture-Sequence must be >= 0")
        if utc(self.captured_at) > datetime.now(timezone.utc) + MAX_CLOCK_AHEAD:
            raise InvalidUpload("X-Captured-At is in the future")


# ── Audio helpers ────────────────────────────────────────────


def decode_wav(data: bytes) -> np.ndarray:
    """Decode a WAV upload to mono float32 at 16 kHz."""
    import soundfile as sf

    try:
        with sf.SoundFile(io.BytesIO(data)) as source:
            if source.format not in ("WAV", "WAVEX"):
                raise InvalidUpload("Audio must be a WAV file")
            if source.samplerate < 8000 or source.samplerate > 48000:
                raise InvalidUpload("Audio sample rate must be between 8 and 48 kHz")
            seconds = source.frames / source.samplerate
            if not MIN_AUDIO_SECONDS <= seconds <= MAX_AUDIO_SECONDS:
                raise InvalidUpload(
                    f"Audio must last {MIN_AUDIO_SECONDS:g} to {MAX_AUDIO_SECONDS:g} seconds")
            rate = source.samplerate
            audio = source.read(dtype="float32", always_2d=True).mean(axis=1)
    except InvalidUpload:
        raise
    except (RuntimeError, ValueError, TypeError) as exc:  # soundfile raises LibsndfileError(RuntimeError)
        raise InvalidUpload("Audio is not a readable WAV file") from exc
    if rate != SAMPLE_RATE:
        from scipy.signal import resample_poly
        divisor = gcd(rate, SAMPLE_RATE)
        audio = resample_poly(audio, SAMPLE_RATE // divisor, rate // divisor).astype(np.float32)
    if not np.isfinite(audio).all():
        raise InvalidUpload("Audio contains non-finite samples")
    return audio


def _write_wav(path: Path, audio: np.ndarray) -> None:
    import soundfile as sf

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "wb") as handle:
        sf.write(handle, audio, SAMPLE_RATE, format="WAV", subtype="PCM_16")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _unlink(paths: list[str]) -> None:
    for path in paths:
        try:
            Path(path).unlink(missing_ok=True)
        except OSError:
            logger.warning("Could not delete audio file %s", path, exc_info=True)


def _clean_spans(spans: list[tuple[float, float]], duration: float) -> list[tuple[float, float]]:
    cleaned = []
    for start, end in spans:
        start, end = max(0.0, float(start)), min(duration, float(end))
        if end > start:
            cleaned.append((start, end))
    return sorted(cleaned)


# ── Intake ───────────────────────────────────────────────────


class DeviceIntakeService:
    """One owner's device. Owner scoping is the caller's (get_current_owner)."""

    def __init__(self, session_factory: sessionmaker[Session], owner_id: UUID, device_key: str,
                 hooks: DeviceHooks) -> None:
        self.Session = session_factory
        self.owner_id = owner_id
        self.device_key = device_key
        self.hooks = hooks

    # ── Uploads ──────────────────────────────────────────────

    def receive_frame(self, meta: UploadMeta, image: bytes) -> IntakeAck:
        if not image:
            raise InvalidUpload("Frame body is empty")
        if len(image) > MAX_FRAME_BYTES:
            raise UploadTooLarge(f"Frames are limited to {MAX_FRAME_BYTES} bytes")
        replay = self._replay(meta, "frame")
        if replay is not None:
            return replay
        observation = self.hooks.face.identify(self.Session, self.owner_id, image)
        with self.Session.begin() as session:
            device = lock_device(session, self.owner_id, self.device_key)
            if self._ledger(session, device.id, meta.upload_id) is not None:
                duplicate = True
            else:
                duplicate = False
                lifecycle = DeviceLifecycle(session, device)
                ordering = lifecycle.apply_frame(meta.captured_at, observation.person_id)
                lifecycle.finish()
                session.add(DeviceUpload(
                    device_id=device.id, upload_key=meta.upload_id, kind="frame", sequence=meta.sequence,
                    captured_at=utc(meta.captured_at), received_at=datetime.now(timezone.utc),
                    ordering=ordering, person_id=observation.person_id,
                    faces_detected=observation.faces_detected,
                ))
        if duplicate:
            return self._replay(meta, "frame")
        _unlink(lifecycle.deleted_files)
        return self._ack(meta, "frame", ordering)

    def receive_audio(self, meta: UploadMeta, data: bytes) -> IntakeAck:
        if not data:
            raise InvalidUpload("Audio body is empty")
        if len(data) > MAX_AUDIO_BYTES:
            raise UploadTooLarge(f"Audio chunks are limited to {MAX_AUDIO_BYTES} bytes")
        replay = self._replay(meta, "audio")
        if replay is not None:
            return replay
        audio = decode_wav(data)
        duration = len(audio) / SAMPLE_RATE
        speech = _clean_spans(self.hooks.speech.detect(audio), duration)
        start = utc(meta.captured_at)
        end = start + timedelta(seconds=duration)
        path = None
        if speech:
            # Persist before acknowledging; deleted again if the transaction fails or loses
            # a race with a retry. Unique per attempt, so a losing retry deletes only its own file.
            path = (self.hooks.audio_directory / str(self.owner_id) / self.device_key
                    / f"{meta.upload_id}.{uuid4().hex[:12]}.wav")
            _write_wav(path, audio)
        try:
            with self.Session.begin() as session:
                device = lock_device(session, self.owner_id, self.device_key)
                if self._ledger(session, device.id, meta.upload_id) is not None:
                    duplicate = True
                else:
                    duplicate = False
                    chunk = None
                    if speech:
                        chunk = DeviceAudioChunk(
                            id=uuid4(), device_id=device.id, sequence=meta.sequence, started_at=start,
                            ended_at=end, audio_path=str(path), speech=[list(s) for s in speech],
                            transcription_status="pending",
                        )
                        session.add(chunk)
                        session.flush()
                    lifecycle = DeviceLifecycle(session, device)
                    spans = [Span(start + timedelta(seconds=a), start + timedelta(seconds=b)) for a, b in speech]
                    ordering = lifecycle.apply_audio(chunk, start, end, spans)
                    lifecycle.finish()
                    retained = chunk is not None and str(path) not in lifecycle.deleted_files
                    session.add(DeviceUpload(
                        device_id=device.id, upload_key=meta.upload_id, kind="audio", sequence=meta.sequence,
                        captured_at=start, received_at=datetime.now(timezone.utc), ordering=ordering,
                        speech_seconds=round(sum(b - a for a, b in speech), 3),
                        chunk_id=chunk.id if retained else None,
                    ))
        except BaseException:
            if path is not None:
                _unlink([str(path)])
            raise
        if duplicate:
            if path is not None:
                _unlink([str(path)])
            return self._replay(meta, "audio")
        _unlink(lifecycle.deleted_files)
        return self._ack(meta, "audio", ordering)

    def audio_status(self, upload_id: UUID) -> AudioUploadStatus:
        with self.Session() as session:
            device = self._device(session)
            upload = None if device is None else self._ledger(session, device.id, upload_id)
            if upload is None or upload.kind != "audio":
                raise NotFound("Audio upload not found")
            chunk = session.get(DeviceAudioChunk, upload.chunk_id) if upload.chunk_id else None
            return AudioUploadStatus(
                upload_id=upload.upload_key, sequence=upload.sequence, captured_at=utc(upload.captured_at),
                received_at=utc(upload.received_at), ordering=upload.ordering, retained=chunk is not None,
                transcription_status=chunk.transcription_status if chunk else "not_retained",
                error=chunk.error if chunk else None,
            )

    # ── Follow-up work ───────────────────────────────────────

    def process_pending(self) -> None:
        """Transcribe retained chunks, then extract memories from ended,
        qualified conversations. Safe to run concurrently and repeatedly."""
        try:
            if self.hooks.transcriber is not None:
                for _ in range(MAX_BACKGROUND_STEPS):
                    if not self._transcribe_next():
                        break
            if self.hooks.extractor is not None:
                for _ in range(MAX_BACKGROUND_STEPS):
                    if not self._extract_next():
                        break
        except Exception:  # Background work must never surface to the device.
            logger.exception("Device follow-up work failed (owner=%s device=%s)", self.owner_id, self.device_key)

    def _transcribe_next(self) -> bool:
        with self.Session.begin() as session:
            device = lock_device(session, self.owner_id, self.device_key)
            claimed = DeviceLifecycle(session, device).claim_chunk()
            if claimed is None:
                return False
            chunk, attempt = claimed
            chunk_id, path = chunk.id, Path(chunk.audio_path)
            speech = [tuple(s) for s in chunk.speech]
        try:
            pieces = self.hooks.transcriber.transcribe(path, speech)
        except Exception as exc:
            logger.warning("Transcription failed for chunk %s", chunk_id, exc_info=True)
            with self.Session.begin() as session:
                device = lock_device(session, self.owner_id, self.device_key)
                DeviceLifecycle(session, device).fail_transcription(chunk_id, attempt, f"{type(exc).__name__}: {exc}")
            return True
        with self.Session.begin() as session:
            device = lock_device(session, self.owner_id, self.device_key)
            DeviceLifecycle(session, device).record_transcription(chunk_id, attempt, pieces)
        return True

    def _extract_next(self) -> bool:
        with self.Session.begin() as session:
            device = lock_device(session, self.owner_id, self.device_key)
            claimed = DeviceLifecycle(session, device).claim_extraction()
            if claimed is None:
                return False
            conversation, attempt = claimed
            job = self._extraction_job(session, conversation)
        try:
            if not job.transcript.strip():
                raise ValueError("Conversation has no transcribed text")
            store = MemoryStore.from_session_factory(self.Session, owner_user_id=self.owner_id)
            episode_id, error = self.hooks.extractor.extract(store, job), None
        except Exception as exc:
            logger.warning("Extraction failed for conversation %s", job.conversation_id, exc_info=True)
            episode_id, error = None, f"{type(exc).__name__}: {exc}"
        with self.Session.begin() as session:
            device = lock_device(session, self.owner_id, self.device_key)
            DeviceLifecycle(session, device).finish_extraction(
                job.conversation_id, attempt, episode_id=episode_id, error=error)
        return True

    def _extraction_job(self, session: Session, conversation: DeviceConversation) -> ExtractionJob:
        user = session.get(User, self.owner_id)
        person = session.get(Person, conversation.person_id)
        wearer = (user.display_name or f"{user.first_name} {user.last_name}".strip()) if user else "Wearer"
        partner = person_name(person) if person else "Partner"
        names = {"user": wearer, "interlocutor": partner}
        segments = session.scalars(select(DeviceTranscriptSegment).where(
            DeviceTranscriptSegment.conversation_id == conversation.id,
        ).order_by(DeviceTranscriptSegment.start_at, DeviceTranscriptSegment.id)).all()
        transcript = "\n".join(f"{names.get(s.speaker, 'Speaker')}: {s.text}" for s in segments)
        return ExtractionJob(
            conversation_id=conversation.id, person_id=conversation.person_id,
            started_at=utc(conversation.started_at), ended_at=utc(conversation.ended_at),
            wearer_name=wearer, interlocutor_name=partner, transcript=transcript,
        )

    # ── Responses ────────────────────────────────────────────

    def _device(self, session: Session) -> CaptureDevice | None:
        return session.scalar(select(CaptureDevice).where(
            CaptureDevice.user_id == self.owner_id, CaptureDevice.device_key == self.device_key))

    @staticmethod
    def _ledger(session: Session, device_id: UUID, upload_id: UUID) -> DeviceUpload | None:
        return session.scalar(select(DeviceUpload).where(
            DeviceUpload.device_id == device_id, DeviceUpload.upload_key == upload_id))

    def _replay(self, meta: UploadMeta, kind: str) -> IntakeAck | None:
        """The acknowledgement for an upload that was already processed, if it was."""
        with self.Session() as session:
            device = self._device(session)
            upload = None if device is None else self._ledger(session, device.id, meta.upload_id)
            if upload is None:
                return None
            if (upload.kind != kind or upload.sequence != meta.sequence
                    or utc(upload.captured_at) != utc(meta.captured_at)):
                raise IdempotencyConflict("Idempotency-Key was already used for a different upload")
        return self._ack(meta, kind, upload.ordering, duplicate=True, upload=upload)

    def _ack(self, meta: UploadMeta, kind: str, ordering: str, *, duplicate: bool = False,
             upload: DeviceUpload | None = None) -> IntakeAck:
        with self.Session() as session:
            device = self._device(session)
            if upload is None:
                upload = self._ledger(session, device.id, meta.upload_id)
            current = device.last_frame_person_id
            open_conversation = DeviceLifecycle(session, device).open_conversation()
            conversation = None if open_conversation is None else ConversationRef(
                id=open_conversation.id, status=open_conversation.status, person_id=open_conversation.person_id,
                started_at=utc(open_conversation.started_at), last_speech_at=utc(open_conversation.last_speech_at),
            )
            audio = None
            if kind == "audio":
                chunk = session.get(DeviceAudioChunk, upload.chunk_id) if upload.chunk_id else None
                audio = AudioReceipt(
                    speech_seconds=upload.speech_seconds or 0.0, retained=chunk is not None,
                    transcription_status=chunk.transcription_status if chunk else "not_retained",
                )
        return IntakeAck(
            upload_id=meta.upload_id, kind=kind, sequence=meta.sequence, captured_at=utc(meta.captured_at),
            duplicate=duplicate, ordering=ordering, person_id=current, brief=self._brief(current),
            conversation=conversation, faces_detected=upload.faces_detected if kind == "frame" else None,
            audio=audio,
        )

    def _brief(self, person_id: UUID | None) -> Brief | None:
        if person_id is None:
            return None
        store = MemoryStore.from_session_factory(self.Session, owner_user_id=self.owner_id)
        try:
            return BriefingService(store).brief(person_id)
        except PersonNotFoundError:
            return None


# ── Transcript reads ─────────────────────────────────────────


class InvalidCursor(IntakeError):
    status_code = 400


def _encode_cursor(started_at: datetime, conversation_id: UUID) -> str:
    raw = json.dumps({"t": utc(started_at).isoformat(), "i": str(conversation_id)}, separators=(",", ":"))
    return base64.urlsafe_b64encode(raw.encode()).rstrip(b"=").decode()


def _decode_cursor(cursor: str) -> tuple[datetime, UUID]:
    try:
        payload = json.loads(base64.urlsafe_b64decode(cursor + "=" * (-len(cursor) % 4)))
        return utc(datetime.fromisoformat(payload["t"])), UUID(payload["i"])
    except (binascii.Error, UnicodeDecodeError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise InvalidCursor("Invalid cursor") from exc


def _escape_like(text: str) -> str:
    return text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


class CaptureTranscripts:
    """Owner-scoped reads of captured conversations, provisional ones included.

    Saved conversation memories (episodes, summaries, facts) are #35's read API;
    these are the raw captures behind them, readable from the first transcribed chunk.
    """

    def __init__(self, session_factory: sessionmaker[Session], owner_id: UUID) -> None:
        self.Session = session_factory
        self.owner_id = owner_id

    def recent(self, *, limit: int, cursor: str | None = None) -> CaptureConversationPage:
        query = self._owned()
        if cursor is not None:
            started, last_id = _decode_cursor(cursor)
            query = query.where(or_(
                DeviceConversation.started_at < started,
                and_(DeviceConversation.started_at == started, DeviceConversation.id < last_id),
            ))
        with self.Session() as session:
            rows = session.execute(query.order_by(
                DeviceConversation.started_at.desc(), DeviceConversation.id.desc()).limit(limit + 1)).all()
            page = rows[:limit]
            items = [self._summary(session, conversation, device_key) for conversation, device_key in page]
        next_cursor = _encode_cursor(page[-1][0].started_at, page[-1][0].id) if len(rows) > limit else None
        return CaptureConversationPage(items=items, next_cursor=next_cursor)

    def detail(self, conversation_id: UUID) -> CaptureConversationDetail:
        with self.Session() as session:
            row = session.execute(self._owned().where(DeviceConversation.id == conversation_id)).first()
            if row is None:
                raise NotFound("Conversation not found")
            conversation, device_key = row
            summary = self._summary(session, conversation, device_key)
            segments = [_segment_out(s) for s in self._segments(session, conversation.id)]
        return CaptureConversationDetail(**summary.model_dump(), segments=segments)

    def search(self, text: str, *, limit: int) -> TranscriptSearchResult:
        needle = " ".join(text.lower().split())
        if not needle:
            raise InvalidUpload("q is blank")
        with self.Session() as session:
            rows = session.execute(
                select(DeviceTranscriptSegment, DeviceConversation, CaptureDevice.device_key)
                .join(DeviceConversation, DeviceConversation.id == DeviceTranscriptSegment.conversation_id)
                .join(CaptureDevice, CaptureDevice.id == DeviceConversation.device_id)
                .where(DeviceConversation.user_id == self.owner_id,
                       func.lower(DeviceTranscriptSegment.text).like(f"%{_escape_like(needle)}%", escape="\\"))
                .order_by(DeviceTranscriptSegment.start_at.desc(), DeviceTranscriptSegment.id.desc())
                .limit(limit)
            ).all()
            summaries: dict[UUID, CaptureConversation] = {}
            items = []
            for segment, conversation, device_key in rows:
                if conversation.id not in summaries:
                    summaries[conversation.id] = self._summary(session, conversation, device_key)
                items.append(TranscriptMatch(conversation=summaries[conversation.id], segment=_segment_out(segment)))
        return TranscriptSearchResult(items=items)

    def _owned(self):
        return (select(DeviceConversation, CaptureDevice.device_key)
                .join(CaptureDevice, CaptureDevice.id == DeviceConversation.device_id)
                .where(DeviceConversation.user_id == self.owner_id))

    @staticmethod
    def _segments(session: Session, conversation_id: UUID) -> list[DeviceTranscriptSegment]:
        return list(session.scalars(select(DeviceTranscriptSegment).where(
            DeviceTranscriptSegment.conversation_id == conversation_id,
        ).order_by(DeviceTranscriptSegment.start_at, DeviceTranscriptSegment.id)))

    def _summary(self, session: Session, conversation: DeviceConversation, device_key: str) -> CaptureConversation:
        person = session.get(Person, conversation.person_id)
        unnamed = person is None or is_unnamed(person)
        pending = session.scalar(select(exists().where(
            DeviceSpeechSpan.conversation_id == conversation.id,
            DeviceAudioChunk.id == DeviceSpeechSpan.chunk_id,
            or_(DeviceAudioChunk.transcription_status.in_(("pending", "processing")),
                and_(DeviceAudioChunk.transcription_status == "failed", DeviceAudioChunk.attempts < MAX_ATTEMPTS)),
        )))
        preview = " ".join(s.text for s in self._segments(session, conversation.id))
        if len(preview) > PREVIEW_CHARS:
            preview = preview[:PREVIEW_CHARS - 1].rstrip() + "…"
        return CaptureConversation(
            id=conversation.id, device_id=device_key, person_id=conversation.person_id,
            display_name=None if unnamed else person_name(person), is_unnamed=unnamed,
            status=conversation.status, started_at=utc(conversation.started_at),
            last_speech_at=utc(conversation.last_speech_at),
            qualified_at=utc(conversation.qualified_at) if conversation.qualified_at else None,
            ended_at=utc(conversation.ended_at) if conversation.ended_at else None,
            end_reason=conversation.end_reason, transcription_pending=bool(pending),
            extraction_status=conversation.extraction_status, episode_id=conversation.episode_id,
            preview=preview,
        )


def _segment_out(segment: DeviceTranscriptSegment) -> TranscriptSegmentOut:
    return TranscriptSegmentOut(
        id=segment.id, start_at=utc(segment.start_at), end_at=utc(segment.end_at), speaker=segment.speaker,
        text=segment.text, confidence=segment.confidence,
    )


__all__ = [
    "CaptureTranscripts",
    "ChunkTranscriber",
    "ConversationExtractor",
    "DeviceHooks",
    "DeviceIntakeService",
    "ExtractionJob",
    "FaceIdentifier",
    "FaceObservation",
    "IdempotencyConflict",
    "IntakeError",
    "InvalidUpload",
    "ModelUnavailable",
    "NotFound",
    "SpeechDetector",
    "TranscriptPiece",
    "UploadMeta",
    "decode_wav",
]
