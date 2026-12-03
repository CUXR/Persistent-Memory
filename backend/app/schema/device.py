"""Device intake and capture-transcript contracts (#49). Fixtures: docs/contracts/devices/."""
from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional
from uuid import UUID

from pydantic import BaseModel, Field

from .briefing import Brief

Ordering = Literal["in_order", "late"]
ConversationStatus = Literal["provisional", "qualified"]
EndReason = Literal["silence", "face_lost", "person_changed"]
TranscriptionStatus = Literal["pending", "processing", "complete", "failed", "not_retained"]
ExtractionStatus = Literal["pending", "processing", "complete", "failed"]


class ConversationRef(BaseModel):
    """The device's current conversation. Clients never need to send its ID back."""

    id: UUID
    status: ConversationStatus
    person_id: UUID
    started_at: datetime
    last_speech_at: datetime


class AudioReceipt(BaseModel):
    # Seconds of detected speech in this chunk.
    speech_seconds: float
    # False when the chunk held no speech in a conversation, so it was not kept.
    retained: bool
    transcription_status: TranscriptionStatus


class IntakeAck(BaseModel):
    """Returned once an upload is durably stored. Receipt does not mean transcribed."""

    upload_id: UUID
    kind: Literal["frame", "audio"]
    sequence: int
    captured_at: datetime
    # True when this Idempotency-Key was already processed; nothing was applied again.
    duplicate: bool = False
    # "late" uploads arrived after a newer one of the same kind and change no lifecycle state.
    ordering: Ordering
    # The person in view per the latest face check, and their full brief.
    person_id: Optional[UUID] = None
    brief: Optional[Brief] = None
    conversation: Optional[ConversationRef] = None
    # Frames only: faces the detector found in this frame.
    faces_detected: Optional[int] = None
    audio: Optional[AudioReceipt] = None


class AudioUploadStatus(BaseModel):
    upload_id: UUID
    sequence: int
    captured_at: datetime
    received_at: datetime
    ordering: Ordering
    retained: bool
    transcription_status: TranscriptionStatus
    error: Optional[str] = None


class TranscriptSegmentOut(BaseModel):
    id: UUID
    start_at: datetime
    end_at: datetime
    speaker: str
    text: str
    confidence: Optional[float] = None


class CaptureConversation(BaseModel):
    """A conversation captured by a device. Provisional ones may still be deleted."""

    id: UUID
    device_id: str
    person_id: UUID
    display_name: Optional[str] = None
    is_unnamed: bool
    status: ConversationStatus
    started_at: datetime
    last_speech_at: datetime
    qualified_at: Optional[datetime] = None
    ended_at: Optional[datetime] = None
    end_reason: Optional[EndReason] = None
    # True while some of its audio is still waiting to be transcribed.
    transcription_pending: bool
    extraction_status: Optional[ExtractionStatus] = None
    episode_id: Optional[UUID] = None
    preview: str = ""


class CaptureConversationDetail(CaptureConversation):
    segments: list[TranscriptSegmentOut] = Field(default_factory=list)


class CaptureConversationPage(BaseModel):
    items: list[CaptureConversation]
    next_cursor: Optional[str] = None


class TranscriptMatch(BaseModel):
    conversation: CaptureConversation
    segment: TranscriptSegmentOut


class TranscriptSearchResult(BaseModel):
    items: list[TranscriptMatch]


__all__ = [
    "AudioReceipt",
    "AudioUploadStatus",
    "CaptureConversation",
    "CaptureConversationDetail",
    "CaptureConversationPage",
    "ConversationRef",
    "IntakeAck",
    "TranscriptMatch",
    "TranscriptSearchResult",
    "TranscriptSegmentOut",
]
