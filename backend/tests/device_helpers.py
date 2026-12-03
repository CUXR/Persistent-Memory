"""Fakes and a device driver shared by the device intake tests. No models load."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import io
from pathlib import Path
from uuid import UUID, uuid4

import numpy as np
import soundfile as sf
from sqlalchemy import select

from app.crud.device_lifecycle import TranscriptPiece
from app.models.episode import Episode
from app.models.memory import EpisodeParticipant
from app.services.device_intake import (
    DeviceHooks, DeviceIntakeService, ExtractionJob, FaceObservation, InvalidUpload, UploadMeta,
)

T0 = datetime(2026, 3, 1, 12, 0, tzinfo=timezone.utc)
RATE = 16_000
FRAME = 160  # 10 ms


def at(seconds: float) -> datetime:
    return T0 + timedelta(seconds=seconds)


def frame_body(person_id: UUID | None) -> bytes:
    """Fake frames name the person they show."""
    return b"none" if person_id is None else f"face:{person_id}".encode()


def wav_body(duration: float = 10.0, speech: list[tuple[float, float]] = (), *, rate: int = RATE) -> bytes:
    """A WAV whose tone marks speech, which FakeSpeech detects to 10 ms."""
    samples = np.zeros(int(round(duration * rate)), dtype=np.float32)
    for start, end in speech:
        a, b = int(round(start * rate)), int(round(end * rate))
        samples[a:b] = 0.3 * np.sin(2 * np.pi * 220 * np.arange(b - a) / rate)
    buffer = io.BytesIO()
    sf.write(buffer, samples, rate, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


class FakeFace:
    def __init__(self) -> None:
        self.calls = 0

    def identify(self, session_factory, owner_id, image: bytes) -> FaceObservation:
        self.calls += 1
        text = image.decode(errors="replace")
        if text == "none":
            return FaceObservation(person_id=None, faces_detected=0)
        if not text.startswith("face:"):
            raise InvalidUpload("Frame is not a readable JPEG or PNG image")
        return FaceObservation(person_id=UUID(text[5:]), faces_detected=1)


class FakeSpeech:
    def detect(self, audio: np.ndarray) -> list[tuple[float, float]]:
        frames = np.abs(audio[: len(audio) // FRAME * FRAME]).reshape(-1, FRAME).max(axis=1) > 0.05
        spans, start = [], None
        for i, active in enumerate(list(frames) + [False]):
            if active and start is None:
                start = i
            elif not active and start is not None:
                spans.append((start * FRAME / RATE, i * FRAME / RATE))
                start = None
        return spans


class FakeTranscriber:
    """One piece per speech span, labelled with the upload that carried it."""

    def __init__(self) -> None:
        self.labels: dict[str, str] = {}
        self.calls = 0
        self.fail_next = 0
        self.during = None  # Callable run mid-transcription, e.g. a racing upload

    def transcribe(self, audio_path: Path, speech) -> list[TranscriptPiece]:
        self.calls += 1
        if self.during is not None:
            during, self.during = self.during, None
            during()
        if self.fail_next:
            self.fail_next -= 1
            raise RuntimeError("ASR crashed")
        upload_id = audio_path.name.split(".")[0]
        label = self.labels.get(upload_id, upload_id)
        return [TranscriptPiece(start=a, end=b, text=f"{label} part {i}", speaker="interlocutor", confidence=0.9)
                for i, (a, b) in enumerate(speech)]


class FakeExtractor:
    def __init__(self) -> None:
        self.jobs: list[ExtractionJob] = []

    def extract(self, store, job: ExtractionJob) -> UUID:
        self.jobs.append(job)
        with store.Session.begin() as session:
            episode = Episode(user_id=store.owner_user_id, person_id=job.person_id, start_time=job.started_at,
                              end_time=job.ended_at, transcript=job.transcript, dialogue_summary="summary")
            session.add(episode)
            session.flush()
            session.add(EpisodeParticipant(episode_id=episode.id, person_id=job.person_id))
            return episode.id


def make_hooks(audio_directory: Path) -> DeviceHooks:
    return DeviceHooks(face=FakeFace(), speech=FakeSpeech(), audio_directory=audio_directory,
                       transcriber=FakeTranscriber(), extractor=FakeExtractor())


class Device:
    """Drives one owner's device through the service, numbering each stream."""

    def __init__(self, store, hooks: DeviceHooks, device_key: str = "glasses-1", *, owner_id=None,
                 auto_process: bool = True) -> None:
        self.store = store
        self.hooks = hooks
        self.service = DeviceIntakeService(store.Session, owner_id or store.owner_user_id, device_key, hooks)
        self.sequence = {"frame": 0, "audio": 0}
        self.auto_process = auto_process

    def _meta(self, kind, seconds, sequence, key):
        if sequence is None:
            sequence = self.sequence[kind]
            self.sequence[kind] += 1
        return UploadMeta(upload_id=key or uuid4(), sequence=sequence, captured_at=at(seconds))

    def frame(self, seconds: float, person_id: UUID | None, *, sequence=None, key=None):
        ack = self.service.receive_frame(self._meta("frame", seconds, sequence, key), frame_body(person_id))
        if self.auto_process:
            self.service.process_pending()
        return ack

    def audio(self, seconds: float, speech=(), *, duration: float = 10.0, sequence=None, key=None,
              label: str | None = None):
        meta = self._meta("audio", seconds, sequence, key)
        if label is not None:
            self.hooks.transcriber.labels[str(meta.upload_id)] = label
        ack = self.service.receive_audio(meta, wav_body(duration, speech))
        if self.auto_process:
            self.service.process_pending()
        return ack

    def frames(self, start: float, end: float, person_id: UUID | None, *, every: float = 5.0):
        t = start
        while t <= end + 1e-9:
            self.frame(t, person_id)
            t += every

    def talk(self, start: float, end: float, *, chunk: float = 10.0, speech=((0.5, 9.5),)):
        """Audio chunks from start to end, each with the same chunk-relative speech."""
        t = start
        while t < end - 1e-9:
            self.audio(t, speech, duration=chunk, label=f"t{t:g}")
            t += chunk


def conversations(store):
    from app.models.device import DeviceConversation

    with store.Session() as session:
        return list(session.scalars(select(DeviceConversation).order_by(DeviceConversation.started_at)))


def rows(store, model):
    with store.Session() as session:
        return list(session.scalars(select(model)))
