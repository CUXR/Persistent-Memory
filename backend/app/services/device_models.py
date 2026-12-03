"""Default models behind device intake. Each loads once per process, on first use.

Tests and other deployments replace them through `DeviceHooks`. Incremental
ASR with diarization (#50) replaces `WhisperChunkTranscriber`.
"""
from __future__ import annotations

import asyncio
import math
import threading
from pathlib import Path
from uuid import UUID

import numpy as np
from sqlalchemy.orm import Session, sessionmaker

from audio_pipeline.segment import SAMPLE_RATE
from ..crud.device_lifecycle import TranscriptPiece
from ..crud.memory_store import MemoryStore
from .device_intake import ExtractionJob, FaceObservation, InvalidUpload, ModelUnavailable


class InsightFaceIdentifier:
    """Recognize the conversation partner with the existing face recognizer.

    The model loads once per process; each request rebuilds the owner's
    index from the database, so no recognition state is held between
    requests. When several faces are visible, the largest is the partner.
    New faces still become people on first sight until #54 lands.
    """

    def __init__(self) -> None:
        self._detector = None
        self._lock = threading.Lock()

    def _load(self):
        with self._lock:
            if self._detector is None:
                try:
                    from face_recog_local import DET_SIZE, MODEL_NAME
                    from insightface.app import FaceAnalysis
                except ImportError as exc:
                    raise ModelUnavailable("Face recognition is not installed on this server") from exc
                detector = FaceAnalysis(name=MODEL_NAME, providers=["CPUExecutionProvider"])
                detector.prepare(ctx_id=0, det_size=DET_SIZE)
                self._detector = detector
            return self._detector

    def identify(self, session_factory: sessionmaker[Session], owner_id: UUID, image: bytes) -> FaceObservation:
        try:
            import cv2
            from face_recog_local import FaceRecognizer
        except ImportError as exc:
            raise ModelUnavailable("Face recognition is not installed on this server") from exc
        frame = cv2.imdecode(np.frombuffer(image, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise InvalidUpload("Frame is not a readable JPEG or PNG image")
        detector = self._load()
        with session_factory() as db:
            faces = FaceRecognizer(db, owner_id, detector=detector).recognize_faces(frame)
        if not faces:
            return FaceObservation(person_id=None, faces_detected=0)
        largest = max(faces, key=lambda f: (f["bbox"][2] - f["bbox"][0]) * (f["bbox"][3] - f["bbox"][1]))
        return FaceObservation(person_id=UUID(largest["person_id"]), faces_detected=len(faces))


class SileroSpeechDetector:
    def __init__(self) -> None:
        self._vad = None
        self._lock = threading.Lock()

    def detect(self, audio: np.ndarray) -> list[tuple[float, float]]:
        with self._lock:
            if self._vad is None:
                try:
                    import silero_vad  # noqa: F401
                    import torch  # noqa: F401
                    from audio_pipeline.vad import SileroVAD
                except ImportError as exc:
                    raise ModelUnavailable("Speech detection is not installed on this server") from exc
                self._vad = SileroVAD()
            timestamps = self._vad.get_speech_timestamps(audio, SAMPLE_RATE)
        return [(t["start"] / SAMPLE_RATE, t["end"] / SAMPLE_RATE) for t in timestamps]


class WhisperChunkTranscriber:
    """Transcribe each detected speech span of a chunk. Speakers stay unknown."""

    def __init__(self) -> None:
        self._engine = None
        self._lock = threading.Lock()

    def transcribe(self, audio_path: Path, speech: list[tuple[float, float]]) -> list[TranscriptPiece]:
        from app.schema.asr import SpeechSegment
        from app.services.asr_assembly import collapse_repetitions, filter_empty_or_silent, normalize_text
        from app.services.asr_engine import WhisperEngine

        with self._lock:
            if self._engine is None:
                self._engine = WhisperEngine()
            raw = [self._engine.transcribe(SpeechSegment(
                start_time=start, end_time=end, audio_path=audio_path,
                speaker_id="unknown", speaker_label="unknown",
            )) for start, end in speech if end > start]
        return [TranscriptPiece(
            start=r.segment.start_time, end=r.segment.end_time,
            text=normalize_text(collapse_repetitions(r.text)), confidence=math.exp(r.avg_logprob),
        ) for r in filter_empty_or_silent(raw)]


class LLMConversationExtractor:
    """Summarize and extract facts once, when a qualified conversation ends."""

    def extract(self, store: MemoryStore, job: ExtractionJob) -> UUID:
        from .conversation_ingestion import ingest_conversation

        result = asyncio.run(ingest_conversation(
            job.transcript, job.wearer_name, job.interlocutor_name, job.started_at, job.ended_at, store,
            person_id=job.person_id,
        ))
        return result.episode_id


__all__ = ["InsightFaceIdentifier", "LLMConversationExtractor", "SileroSpeechDetector", "WhisperChunkTranscriber"]
