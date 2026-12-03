"""Device intake (#49): capture devices, uploads, and conversations built from them.

All times are capture times from the device clock, stored in UTC. Requests for
one owner/device are serialized by locking its `capture_devices` row, so no
state lives in server memory.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import (
    Boolean, CheckConstraint, DateTime, Float, ForeignKey, Index, Integer, String, Text,
    UniqueConstraint, Uuid, text,
)
from sqlalchemy.orm import Mapped, mapped_column
from sqlalchemy.types import JSON

from ..core.database import Base, TimestampMixin, UUIDPrimaryKeyMixin


class CaptureDevice(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """One owner's device, and the lock row that serializes its requests."""

    __tablename__ = "capture_devices"
    __table_args__ = (UniqueConstraint("user_id", "device_key", name="uq_capture_devices_user_device"),)

    user_id: Mapped[Any] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    # Client-chosen identifier, unique per owner.
    device_key: Mapped[str] = mapped_column(String(100), nullable=False)
    # Latest in-order face check.
    last_frame_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    last_frame_person_id: Mapped[Any | None] = mapped_column(
        ForeignKey("people.id", ondelete="SET NULL"), nullable=True)
    # End of the latest in-order audio chunk.
    audio_through: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    # No conversation may start before this time, so late uploads cannot
    # recreate a conversation that was ended or deleted.
    boundary_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class DeviceFaceCheck(UUIDPrimaryKeyMixin, Base):
    """Recent in-order face checks, used to decide who was visible at a speech time."""

    __tablename__ = "device_face_checks"
    __table_args__ = (Index("ix_device_face_checks_device_captured", "device_id", "captured_at"),)

    device_id: Mapped[Any] = mapped_column(ForeignKey("capture_devices.id", ondelete="CASCADE"), nullable=False)
    captured_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    # Null when no usable face was detected.
    person_id: Mapped[Any | None] = mapped_column(ForeignKey("people.id", ondelete="SET NULL"), nullable=True)


class DeviceUpload(UUIDPrimaryKeyMixin, Base):
    """Idempotency ledger. Kept after cleanup so retries are never reapplied."""

    __tablename__ = "device_uploads"
    __table_args__ = (
        UniqueConstraint("device_id", "upload_key", name="uq_device_uploads_device_key"),
        CheckConstraint("kind IN ('frame', 'audio')", name="kind"),
    )

    device_id: Mapped[Any] = mapped_column(ForeignKey("capture_devices.id", ondelete="CASCADE"), nullable=False)
    upload_key: Mapped[Any] = mapped_column(Uuid(as_uuid=True), nullable=False)
    kind: Mapped[str] = mapped_column(String(10), nullable=False)
    sequence: Mapped[int] = mapped_column(Integer, nullable=False)
    captured_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    received_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    ordering: Mapped[str] = mapped_column(String(10), nullable=False)
    # Frames: the recognized person. Audio: the chunk, while it is retained.
    person_id: Mapped[Any | None] = mapped_column(Uuid(as_uuid=True), nullable=True)
    faces_detected: Mapped[int | None] = mapped_column(Integer, nullable=True)
    speech_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    chunk_id: Mapped[Any | None] = mapped_column(Uuid(as_uuid=True), nullable=True)


class DeviceAudioChunk(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """A retained audio upload. Deleted, with its file, once no conversation uses it."""

    __tablename__ = "device_audio_chunks"
    __table_args__ = (
        CheckConstraint(
            "transcription_status IN ('pending', 'processing', 'complete', 'failed')",
            name="transcription_status",
        ),
    )

    device_id: Mapped[Any] = mapped_column(
        ForeignKey("capture_devices.id", ondelete="CASCADE"), nullable=False, index=True)
    sequence: Mapped[int] = mapped_column(Integer, nullable=False)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    ended_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    audio_path: Mapped[str] = mapped_column(Text, nullable=False)
    # Chunk-relative speech spans in seconds: [[start, end], ...].
    speech: Mapped[list] = mapped_column(JSON, nullable=False, default=list)
    transcription_status: Mapped[str] = mapped_column(String(20), nullable=False, default="pending")
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    attempt_id: Mapped[Any | None] = mapped_column(Uuid(as_uuid=True), nullable=True)
    claimed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)


class DeviceConversation(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """A conversation with one person, provisional until it qualifies (>= 60 s)."""

    __tablename__ = "device_conversations"
    __table_args__ = (
        CheckConstraint("status IN ('provisional', 'qualified')", name="status"),
        CheckConstraint(
            "extraction_status IS NULL OR extraction_status IN ('pending', 'processing', 'complete', 'failed')",
            name="extraction_status",
        ),
        Index("ix_device_conversations_user_started", "user_id", "started_at"),
        Index("ix_device_conversations_device_started", "device_id", "started_at"),
        # At most one provisional conversation per owner/device.
        Index(
            "uq_device_conversations_one_provisional", "device_id", unique=True,
            sqlite_where=text("status = 'provisional'"), postgresql_where=text("status = 'provisional'"),
        ),
    )

    user_id: Mapped[Any] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), nullable=False)
    device_id: Mapped[Any] = mapped_column(ForeignKey("capture_devices.id", ondelete="CASCADE"), nullable=False)
    person_id: Mapped[Any] = mapped_column(ForeignKey("people.id", ondelete="CASCADE"), nullable=False, index=True)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="provisional")
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    last_speech_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    # Latest face check that confirmed the same person.
    face_confirmed_through: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    qualified_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    end_reason: Mapped[str | None] = mapped_column(String(20), nullable=True)
    # Set once a qualified conversation ends; memory extraction runs once per conversation.
    extraction_status: Mapped[str | None] = mapped_column(String(20), nullable=True)
    extraction_attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    extraction_attempt_id: Mapped[Any | None] = mapped_column(Uuid(as_uuid=True), nullable=True)
    extraction_claimed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    extraction_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    episode_id: Mapped[Any | None] = mapped_column(ForeignKey("episodes.id", ondelete="SET NULL"), nullable=True)


class DeviceSpeechSpan(UUIDPrimaryKeyMixin, Base):
    """Detected speech; drives qualification and silence.

    A span with no conversation is waiting for the face check that says who
    was visible, because frames and audio upload independently.
    """

    __tablename__ = "device_speech_spans"
    __table_args__ = (Index("ix_device_speech_spans_device_start", "device_id", "start_at"),)

    device_id: Mapped[Any] = mapped_column(ForeignKey("capture_devices.id", ondelete="CASCADE"), nullable=False)
    conversation_id: Mapped[Any | None] = mapped_column(
        ForeignKey("device_conversations.id", ondelete="CASCADE"), nullable=True, index=True)
    chunk_id: Mapped[Any] = mapped_column(
        ForeignKey("device_audio_chunks.id", ondelete="CASCADE"), nullable=False, index=True)
    start_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    end_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class DeviceTranscriptSegment(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """Transcribed text, readable as soon as it is written, provisional or not."""

    __tablename__ = "device_transcript_segments"
    __table_args__ = (Index("ix_device_transcript_segments_conv_start", "conversation_id", "start_at"),)

    conversation_id: Mapped[Any] = mapped_column(
        ForeignKey("device_conversations.id", ondelete="CASCADE"), nullable=False)
    chunk_id: Mapped[Any] = mapped_column(
        ForeignKey("device_audio_chunks.id", ondelete="CASCADE"), nullable=False, index=True)
    start_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    end_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    speaker: Mapped[str] = mapped_column(String(20), nullable=False, default="unknown")
    text: Mapped[str] = mapped_column(Text, nullable=False)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    is_final: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)


__all__ = [
    "CaptureDevice",
    "DeviceAudioChunk",
    "DeviceConversation",
    "DeviceFaceCheck",
    "DeviceSpeechSpan",
    "DeviceTranscriptSegment",
    "DeviceUpload",
]
