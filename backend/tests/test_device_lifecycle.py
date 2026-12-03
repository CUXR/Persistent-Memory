"""Device intake lifecycle (#49): qualification, endings, cleanup, ordering, retries.

Runs the intake service on SQLite with fake face, speech, ASR, and extraction
models; no model is downloaded. Times are seconds after T0 on the device clock.
"""
from datetime import timedelta
from pathlib import Path
import threading
from uuid import uuid4

import pytest
from sqlalchemy import select

from app.crud.device_lifecycle import utc
from app.models.device import (
    CaptureDevice, DeviceAudioChunk, DeviceConversation, DeviceFaceCheck, DeviceSpeechSpan,
    DeviceTranscriptSegment, DeviceUpload,
)
from app.services.device_intake import CaptureTranscripts, IdempotencyConflict, NotFound, UploadMeta
from briefing_helpers import add_person, add_user, make_store
from device_helpers import Device, at, conversations, make_hooks, rows, wav_body


@pytest.fixture
def store(tmp_path):
    s = make_store(f"sqlite+pysqlite:///{tmp_path / 'devices.sqlite'}")
    yield s
    s.close()


@pytest.fixture
def hooks(tmp_path):
    return make_hooks(tmp_path / "audio")


@pytest.fixture
def sam(store):
    return add_person(store, "Sam", "Lee")


@pytest.fixture
def alex(store):
    return add_person(store, "Alex", "Kim")


@pytest.fixture
def device(store, hooks):
    return Device(store, hooks)


def live(device, person, start, end, speech_for=lambda t: ((0.5, 9.5),)):
    """Interleave as a device would: the frames at t and t+5, then audio for [t, t+10)."""
    t = start
    while t < end:
        device.frame(t, person(t) if callable(person) else person)
        device.frame(t + 5, person(t + 5) if callable(person) else person)
        device.audio(t, speech_for(t), label=f"t{t:g}")
        t += 10


def segments(store, conversation_id):
    with store.Session() as session:
        return list(session.scalars(select(DeviceTranscriptSegment).where(
            DeviceTranscriptSegment.conversation_id == conversation_id,
        ).order_by(DeviceTranscriptSegment.start_at)))


def audio_files(hooks):
    return sorted(p.name for p in Path(hooks.audio_directory).rglob("*.wav"))


def silence(device, start, end):
    t = start
    while t < end:
        device.audio(t, ())
        t += 10


# ── Briefs and starting ──────────────────────────────────────


def test_frames_return_the_brief_before_any_speech(device, sam):
    ack = device.frame(0, sam)
    assert ack.person_id == sam
    assert ack.brief.display_name == "Sam Lee"
    assert ack.conversation is None
    nobody = device.frame(5, None)
    assert nobody.person_id is None and nobody.brief is None


def test_audio_also_returns_the_current_brief(device, sam):
    device.frame(0, sam)
    ack = device.audio(0, ((0.5, 3.0),))
    assert ack.brief.person_id == sam
    assert ack.conversation.status == "provisional"
    assert ack.audio.retained and ack.audio.transcription_status in ("pending", "complete")


def test_speech_with_nobody_visible_is_not_kept(store, device, hooks):
    device.frame(0, None)
    ack = device.audio(0, ((1, 9),))
    assert not ack.audio.retained and ack.audio.transcription_status == "not_retained"
    assert conversations(store) == [] and audio_files(hooks) == []


def test_conversation_starts_at_first_speech(store, device, sam):
    device.frame(0, sam)
    device.audio(0, ())
    device.frame(10, sam)
    device.audio(10, ((2.25, 6),))
    (conversation,) = conversations(store)
    assert utc(conversation.started_at) == at(12.25)


# ── Transcripts during the first minute ─────────────────────


def test_first_minute_transcript_is_readable_and_searchable(store, device, sam):
    device.frame(0, sam)
    device.frame(5, sam)
    device.audio(0, ((1, 9),), label="hello there")
    reader = CaptureTranscripts(store.Session, store.owner_user_id)
    (item,) = reader.recent(limit=10).items
    assert item.status == "provisional" and item.display_name == "Sam Lee"
    assert [s.text for s in reader.detail(item.id).segments] == ["hello there part 0"]
    (match,) = reader.search("HELLO", limit=10).items
    assert match.conversation.id == item.id


def test_transcription_runs_after_the_acknowledgement(store, hooks, sam):
    device = Device(store, hooks, auto_process=False)
    device.frame(0, sam)
    ack = device.audio(0, ((1, 9),))
    assert ack.audio.transcription_status == "pending"
    assert hooks.transcriber.calls == 0
    assert device.service.audio_status(ack.upload_id).transcription_status == "pending"
    device.service.process_pending()
    assert device.service.audio_status(ack.upload_id).transcription_status == "complete"


# ── Qualification boundaries ─────────────────────────────────


def first_to_last(span_end):
    """Speech from 1.0 s to `span_end` s after the last chunk starts at 60 s."""
    def speech(t):
        if t == 0:
            return ((1.0, 9.5),)
        if t == 60:
            return ((0.0, span_end),)
        return ((0.5, 9.5),) if t < 60 else ()
    return speech


def test_exactly_sixty_seconds_qualifies(store, device, sam):
    live(device, sam, 0, 70, first_to_last(1.0))  # last speech ends at 61.0
    (conversation,) = conversations(store)
    assert conversation.status == "qualified"
    assert utc(conversation.qualified_at) == at(61)


def test_just_under_sixty_seconds_does_not_qualify(store, device, sam):
    live(device, sam, 0, 70, first_to_last(0.99))  # 59.99 s
    (conversation,) = conversations(store)
    assert conversation.status == "provisional"


def test_trailing_silence_does_not_count(store, device, hooks, sam):
    live(device, sam, 0, 140, lambda t: ((1, 4),) if t == 0 else ())
    assert conversations(store) == []
    assert audio_files(hooks) == []


def test_qualifying_keeps_the_same_conversation_and_first_minute(store, device, sam):
    live(device, sam, 0, 80)
    (conversation,) = conversations(store)
    assert conversation.status == "qualified"
    texts = [s.text for s in segments(store, conversation.id)]
    assert texts[:3] == ["t0 part 0", "t10 part 0", "t20 part 0"]
    assert len(texts) == 8


def test_face_must_be_confirmed_through_the_sixty_seconds(store, device, sam):
    """Audio ahead of frames: the conversation qualifies only once frames catch up."""
    device.frame(0, sam)
    device.frame(5, sam)
    for t in range(0, 70, 10):
        device.audio(t, ((0.5, 9.5),))
    assert conversations(store)[0].status == "provisional"
    for t in range(10, 65, 5):
        device.frame(t, sam)
    assert conversations(store)[0].status == "provisional"  # confirmed through 60.0 < 60.5
    device.frame(65, sam)
    assert conversations(store)[0].status == "qualified"


# ── Silence ──────────────────────────────────────────────────


def test_sixty_seconds_of_silence_ends_at_last_speech(store, device, sam):
    live(device, sam, 0, 80)
    live(device, sam, 80, 140, lambda t: ())
    (conversation,) = conversations(store)
    assert conversation.end_reason == "silence"
    assert utc(conversation.ended_at) == at(79.5)  # last speech, not the silence
    assert conversation.status == "qualified"


def test_silence_of_exactly_sixty_seconds_ends_and_restarts(store, device, sam):
    device.frames(0, 80, sam)
    device.audio(0, ((1.0, 10.0),))                 # speech ends at 10.0
    device.audio(10, (), duration=10)
    device.audio(20, (), duration=10)
    device.audio(30, (), duration=10)
    device.audio(40, (), duration=10)
    device.audio(50, (), duration=15)               # through 65.0
    device.audio(65, ((5.0, 9.0),))                 # next speech at exactly 70.0
    (conversation,) = conversations(store)          # the short first one was deleted
    assert utc(conversation.started_at) == at(70)


def test_silence_just_under_sixty_seconds_continues(store, device, sam):
    device.frames(0, 80, sam)
    device.audio(0, ((1.0, 10.0),))
    for t in range(10, 50, 10):
        device.audio(t, ())
    device.audio(50, (), duration=15)
    device.audio(65, ((4.99, 9.0),))                # 69.99: gap of 59.99 s
    (conversation,) = conversations(store)
    assert utc(conversation.started_at) == at(1) and conversation.ended_at is None


def test_short_conversation_followed_by_silence_is_deleted_with_its_data(store, device, hooks, sam):
    live(device, sam, 0, 30)
    assert len(conversations(store)) == 1 and audio_files(hooks)
    live(device, sam, 30, 100, lambda t: ())
    assert conversations(store) == []
    assert rows(store, DeviceTranscriptSegment) == [] and rows(store, DeviceSpeechSpan) == []
    assert rows(store, DeviceAudioChunk) == [] and audio_files(hooks) == []


# ── Face loss and person change ──────────────────────────────


def test_face_loss_ends_continuity_and_deletes_a_short_conversation(store, device, sam):
    live(device, lambda t: sam if t < 35 else None, 0, 70)
    assert conversations(store) == []


def test_face_loss_ends_a_qualified_conversation_at_the_failed_check(store, device, sam):
    live(device, lambda t: sam if t < 85 else None, 0, 120)
    (conversation,) = conversations(store)
    assert conversation.status == "qualified" and conversation.end_reason == "face_lost"
    assert utc(conversation.ended_at) == at(85)
    assert all(utc(s.start_at) < at(85) for s in segments(store, conversation.id))


def test_person_change_starts_fresh_without_mixing_people(store, device, hooks, sam, alex):
    live(device, lambda t: sam if t < 80 else alex, 0, 120)
    first, second = conversations(store)
    assert (first.person_id, first.status, first.end_reason) == (sam, "qualified", "person_changed")
    assert utc(first.ended_at) == at(80)
    assert second.person_id == alex and second.status == "provisional" and second.ended_at is None
    assert utc(second.started_at) == at(80.5)
    assert {s.text.split()[0] for s in segments(store, first.id)} == {f"t{t}" for t in range(0, 80, 10)}
    assert {s.text.split()[0] for s in segments(store, second.id)} == {"t80", "t90", "t100", "t110"}
    # Memory extraction ran once, for Sam's conversation only, after it ended.
    (job,) = hooks.extractor.jobs
    assert job.person_id == sam and "t80" not in job.transcript


def test_speech_that_arrived_before_the_failed_frame_moves_to_the_next_person(store, device, sam, alex):
    for t in range(0, 80, 5):
        device.frame(t, sam)
    for t in range(0, 100, 10):
        device.audio(t, ((0.5, 9.5),), label=f"t{t}")  # audio runs ahead of the frames
    device.frame(80, alex)
    device.frame(85, alex)
    sam_conversation, alex_conversation = conversations(store)
    assert sam_conversation.person_id == sam and utc(sam_conversation.ended_at) == at(80)
    assert alex_conversation.person_id == alex and utc(alex_conversation.started_at) == at(80.5)
    assert [s.text for s in segments(store, alex_conversation.id)] == ["t80 part 0", "t90 part 0"]
    assert all(utc(s.start_at) < at(80) for s in segments(store, sam_conversation.id))


def test_a_transport_outage_is_not_a_failed_face_check(store, device, sam):
    device.frames(0, 10, sam)
    for t in range(0, 70, 10):
        device.audio(t, ((0.5, 9.5),))
    assert conversations(store)[0].status == "provisional"
    device.frame(65, sam)  # frames resume after the outage
    (conversation,) = conversations(store)
    assert conversation.status == "qualified" and conversation.ended_at is None


def test_speech_waits_for_the_frame_that_shows_who_is_there(store, device, sam):
    device.audio(0, ((0.5, 9.5),), label="early")
    assert conversations(store) == []
    device.frame(0, sam)
    device.frame(5, sam)
    (conversation,) = conversations(store)
    assert utc(conversation.started_at) == at(0.5)
    assert [s.text for s in segments(store, conversation.id)] == ["early part 0"]


# ── Request-time cleanup ─────────────────────────────────────


def test_abandoned_provisional_stays_until_the_next_request(store, device, hooks, sam, alex):
    live(device, sam, 0, 20)
    # The device goes quiet: nothing deletes the conversation in the background.
    assert len(conversations(store)) == 1
    other = Device(store, hooks, "phone")
    other.frame(500, alex)
    assert len(conversations(store)) == 1  # another device's requests leave it alone
    silence(device, 500, 510)
    assert conversations(store) == []


def test_at_most_one_provisional_per_device(store, device, sam, alex):
    live(device, lambda t: sam if t < 30 else alex, 0, 60)
    with store.Session() as session:
        statuses = [c.status for c in session.scalars(select(DeviceConversation))]
    assert statuses.count("provisional") <= 1


def test_qualified_conversations_survive_cleanup(store, device, hooks, sam, alex):
    live(device, sam, 0, 80)
    live(device, alex, 80, 100)
    live(device, None, 100, 200, lambda t: ())
    (conversation,) = conversations(store)
    assert conversation.person_id == sam and conversation.status == "qualified"
    assert len(segments(store, conversation.id)) == 8
    assert len(audio_files(hooks)) == 8


# ── Retries, duplicates, and late uploads ────────────────────


def test_duplicate_uploads_are_acknowledged_without_reapplying(store, device, hooks, sam):
    key = uuid4()
    device.frame(0, sam)
    first = device.audio(0, ((1, 9),), sequence=0, key=key)
    again = device.audio(0, ((1, 9),), sequence=0, key=key)
    assert not first.duplicate and again.duplicate
    assert again.upload_id == first.upload_id and again.conversation.id == first.conversation.id
    assert len(rows(store, DeviceSpeechSpan)) == 1 and len(rows(store, DeviceUpload)) == 2
    assert len(rows(store, DeviceTranscriptSegment)) == 1


def test_reusing_a_key_for_different_content_conflicts(device, sam):
    key = uuid4()
    device.frame(0, sam, sequence=0, key=key)
    with pytest.raises(IdempotencyConflict):
        device.frame(5, sam, sequence=1, key=key)
    with pytest.raises(IdempotencyConflict):
        device.audio(0, (), sequence=0, key=key)


def test_duplicate_retry_after_cleanup_does_not_resurrect(store, device, sam):
    device.frames(0, 10, sam)
    key = uuid4()
    device.audio(0, ((1, 9),), key=key, sequence=0)
    silence(device, 10, 80)
    assert conversations(store) == []
    again = device.audio(0, ((1, 9),), key=key, sequence=0)
    assert again.duplicate and not again.audio.retained
    assert conversations(store) == []


def test_late_audio_does_not_resurrect_a_deleted_conversation(store, device, sam):
    device.frames(0, 40, sam)
    device.audio(0, ((1, 9),))
    silence(device, 20, 90)
    assert conversations(store) == []
    late = device.audio(10, ((0.5, 9.5),), sequence=99)  # the missing chunk turns up
    assert late.ordering == "late" and not late.audio.retained
    assert conversations(store) == []


def test_late_audio_fills_a_surviving_conversation_in_capture_order(store, device, sam):
    device.frames(0, 90, sam)
    for t in range(0, 90, 10):
        if t != 30:
            device.audio(t, ((0.5, 9.5),), label=f"t{t}")
    late = device.audio(30, ((0.5, 9.5),), label="t30")
    assert late.ordering == "late" and late.audio.retained
    (conversation,) = conversations(store)
    assert [s.text.split()[0] for s in segments(store, conversation.id)] == [f"t{t}" for t in range(0, 90, 10)]


def test_late_frames_change_nothing(store, device, sam):
    live(device, sam, 0, 40)
    late = device.frame(12, None)  # an older frame retried after newer ones
    assert late.ordering == "late" and late.person_id == sam
    assert conversations(store)[0].ended_at is None


def test_offline_queue_replays_like_live_capture(store, hooks, sam):
    """Uploads hours late, in order, give the same result as live ones."""
    device = Device(store, hooks)
    live(device, sam, 0, 80)
    live(device, sam, 80, 150, lambda t: ())
    assert [c.status for c in conversations(store)] == ["qualified"]
    assert conversations(store)[0].end_reason == "silence"


def test_late_transcription_cannot_recreate_a_deleted_conversation(store, hooks, sam):
    device = Device(store, hooks, auto_process=False)
    device.frames(0, 10, sam)
    device.audio(0, ((1, 9),))

    def delete_while_transcribing():
        silence(device, 10, 80)

    hooks.transcriber.during = delete_while_transcribing
    device.service.process_pending()
    assert conversations(store) == [] and rows(store, DeviceTranscriptSegment) == []


def test_failed_transcription_is_retried(store, hooks, sam):
    device = Device(store, hooks)
    hooks.transcriber.fail_next = 1
    device.frame(0, sam)
    ack = device.audio(0, ((1, 9),))
    assert device.service.audio_status(ack.upload_id).transcription_status == "complete"
    assert hooks.transcriber.calls == 2


def test_extraction_runs_once_per_conversation(store, device, hooks, sam):
    live(device, sam, 0, 200)  # qualifies at one minute and keeps going
    assert hooks.extractor.jobs == []  # no memory per minute while it continues
    live(device, sam, 200, 270, lambda t: ())
    (conversation,) = conversations(store)
    assert len(hooks.extractor.jobs) == 1
    assert conversation.extraction_status == "complete" and conversation.episode_id is not None
    device.frame(300, sam)
    assert len(hooks.extractor.jobs) == 1


# ── Concurrency and owners ───────────────────────────────────


def test_concurrent_requests_keep_one_provisional_and_no_duplicates(store, hooks, sam, alex):
    device = Device(store, hooks)
    device.frame(0, sam)
    key = uuid4()
    errors = []

    def upload(i):
        try:
            other = Device(store, hooks)
            meta = UploadMeta(upload_id=key, sequence=0, captured_at=at(0))
            other.service.receive_audio(meta, wav_body(10, ((1, 9),)))
            other.service.receive_frame(UploadMeta(uuid4(), 10 + i, at(5 + i * 0.01)),
                                        f"face:{sam if i % 2 else alex}".encode())
            other.service.receive_audio(UploadMeta(uuid4(), 10 + i, at(10 + i)), wav_body(10, ((1, 9),)))
        except Exception as exc:  # pragma: no cover - surfaced below
            errors.append(exc)

    threads = [threading.Thread(target=upload, args=(i,)) for i in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    with store.Session() as session:
        statuses = [c.status for c in session.scalars(select(DeviceConversation))]
        keyed = session.scalars(select(DeviceUpload).where(DeviceUpload.upload_key == key)).all()
    assert statuses.count("provisional") <= 1
    assert len(keyed) == 1
    # Losing retries removed only their own files; every retained chunk still has audio.
    chunks = rows(store, DeviceAudioChunk)
    assert all(Path(c.audio_path).exists() for c in chunks)
    assert len(audio_files(hooks)) == len(chunks)


def test_owners_and_devices_are_isolated(store, hooks, sam):
    stranger = uuid4()
    add_user(store, stranger)
    their_person = add_person(store, "Sam", "Lee", owner_id=stranger)
    mine = Device(store, hooks, "glasses-1")
    theirs = Device(store, hooks, "glasses-1", owner_id=stranger)
    mine.frame(0, sam)
    their_ack = theirs.frame(0, their_person)
    live(mine, sam, 0, 20)
    assert their_ack.brief.person_id == their_person
    # Same device name, separate rows.
    with store.Session() as session:
        assert session.scalar(select(CaptureDevice).where(CaptureDevice.user_id == stranger)) is not None
        assert len(session.scalars(select(CaptureDevice)).all()) == 2
    their_reader = CaptureTranscripts(store.Session, stranger)
    assert their_reader.recent(limit=10).items == []
    assert their_reader.search("part", limit=10).items == []
    my_conversation = conversations(store)[0]
    with pytest.raises(NotFound):
        their_reader.detail(my_conversation.id)
    # A brief for another owner's person is never returned.
    assert theirs.frame(10, sam).brief is None


def test_no_scheduled_cleanup_is_needed(store, device, sam):
    """Deletion happens only inside requests: a short conversation left alone stays put."""
    live(device, sam, 0, 20)
    with store.Session() as session:
        before = session.scalar(select(DeviceConversation))
    assert before is not None
    silence(device, 20, 90)
    assert conversations(store) == []


def test_face_check_history_is_pruned(store, device, sam):
    live(device, sam, 0, 600, lambda t: ())
    assert len(rows(store, DeviceFaceCheck)) < 40


def test_times_are_stored_in_utc(store, device, sam):
    device.frame(0, sam)
    device.audio(0, ((1, 9),))
    (conversation,) = conversations(store)
    assert utc(conversation.started_at) - at(0) == timedelta(seconds=1)
