"""Device intake (#49): devices, upload ledger, audio chunks, conversations, transcripts."""
from alembic import op
import sqlalchemy as sa

revision = "0004_device_intake"
down_revision = "0003_voice_discovery"
branch_labels = None
depends_on = None


def _timestamps():
    return [
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    ]


def upgrade():
    op.create_table(
        "capture_devices",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("user_id", sa.Uuid(), nullable=False),
        sa.Column("device_key", sa.String(length=100), nullable=False),
        sa.Column("last_frame_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("last_frame_person_id", sa.Uuid(), nullable=True),
        sa.Column("audio_through", sa.DateTime(timezone=True), nullable=True),
        sa.Column("boundary_at", sa.DateTime(timezone=True), nullable=True),
        *_timestamps(),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], name=op.f("fk_capture_devices_user_id_users"),
                                ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["last_frame_person_id"], ["people.id"],
                                name=op.f("fk_capture_devices_last_frame_person_id_people"), ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_capture_devices")),
        sa.UniqueConstraint("user_id", "device_key", name="uq_capture_devices_user_device"),
    )
    op.create_index(op.f("ix_capture_devices_user_id"), "capture_devices", ["user_id"])

    op.create_table(
        "device_face_checks",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("device_id", sa.Uuid(), nullable=False),
        sa.Column("captured_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("person_id", sa.Uuid(), nullable=True),
        sa.ForeignKeyConstraint(["device_id"], ["capture_devices.id"],
                                name=op.f("fk_device_face_checks_device_id_capture_devices"), ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["person_id"], ["people.id"], name=op.f("fk_device_face_checks_person_id_people"),
                                ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_device_face_checks")),
    )
    op.create_index("ix_device_face_checks_device_captured", "device_face_checks", ["device_id", "captured_at"])

    op.create_table(
        "device_uploads",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("device_id", sa.Uuid(), nullable=False),
        sa.Column("upload_key", sa.Uuid(), nullable=False),
        sa.Column("kind", sa.String(length=10), nullable=False),
        sa.Column("sequence", sa.Integer(), nullable=False),
        sa.Column("captured_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("received_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("ordering", sa.String(length=10), nullable=False),
        sa.Column("person_id", sa.Uuid(), nullable=True),
        sa.Column("faces_detected", sa.Integer(), nullable=True),
        sa.Column("speech_seconds", sa.Float(), nullable=True),
        sa.Column("chunk_id", sa.Uuid(), nullable=True),
        sa.CheckConstraint("kind IN ('frame', 'audio')", name=op.f("ck_device_uploads_kind")),
        sa.ForeignKeyConstraint(["device_id"], ["capture_devices.id"],
                                name=op.f("fk_device_uploads_device_id_capture_devices"), ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_device_uploads")),
        sa.UniqueConstraint("device_id", "upload_key", name="uq_device_uploads_device_key"),
    )

    op.create_table(
        "device_audio_chunks",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("device_id", sa.Uuid(), nullable=False),
        sa.Column("sequence", sa.Integer(), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("ended_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("audio_path", sa.Text(), nullable=False),
        sa.Column("speech", sa.JSON(), nullable=False),
        sa.Column("transcription_status", sa.String(length=20), nullable=False),
        sa.Column("attempts", sa.Integer(), nullable=False),
        sa.Column("attempt_id", sa.Uuid(), nullable=True),
        sa.Column("claimed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("error", sa.Text(), nullable=True),
        *_timestamps(),
        sa.CheckConstraint("transcription_status IN ('pending', 'processing', 'complete', 'failed')",
                           name=op.f("ck_device_audio_chunks_transcription_status")),
        sa.ForeignKeyConstraint(["device_id"], ["capture_devices.id"],
                                name=op.f("fk_device_audio_chunks_device_id_capture_devices"), ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_device_audio_chunks")),
    )
    op.create_index(op.f("ix_device_audio_chunks_device_id"), "device_audio_chunks", ["device_id"])

    op.create_table(
        "device_conversations",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("user_id", sa.Uuid(), nullable=False),
        sa.Column("device_id", sa.Uuid(), nullable=False),
        sa.Column("person_id", sa.Uuid(), nullable=False),
        sa.Column("status", sa.String(length=20), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("last_speech_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("face_confirmed_through", sa.DateTime(timezone=True), nullable=False),
        sa.Column("qualified_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("ended_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("end_reason", sa.String(length=20), nullable=True),
        sa.Column("extraction_status", sa.String(length=20), nullable=True),
        sa.Column("extraction_attempts", sa.Integer(), nullable=False),
        sa.Column("extraction_attempt_id", sa.Uuid(), nullable=True),
        sa.Column("extraction_claimed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("extraction_error", sa.Text(), nullable=True),
        sa.Column("episode_id", sa.Uuid(), nullable=True),
        *_timestamps(),
        sa.CheckConstraint("status IN ('provisional', 'qualified')", name=op.f("ck_device_conversations_status")),
        sa.CheckConstraint(
            "extraction_status IS NULL OR extraction_status IN ('pending', 'processing', 'complete', 'failed')",
            name=op.f("ck_device_conversations_extraction_status"),
        ),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], name=op.f("fk_device_conversations_user_id_users"),
                                ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["device_id"], ["capture_devices.id"],
                                name=op.f("fk_device_conversations_device_id_capture_devices"), ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["person_id"], ["people.id"], name=op.f("fk_device_conversations_person_id_people"),
                                ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["episode_id"], ["episodes.id"],
                                name=op.f("fk_device_conversations_episode_id_episodes"), ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_device_conversations")),
    )
    op.create_index("ix_device_conversations_user_started", "device_conversations", ["user_id", "started_at"])
    op.create_index("ix_device_conversations_device_started", "device_conversations", ["device_id", "started_at"])
    op.create_index(op.f("ix_device_conversations_person_id"), "device_conversations", ["person_id"])
    op.create_index(
        "uq_device_conversations_one_provisional", "device_conversations", ["device_id"], unique=True,
        sqlite_where=sa.text("status = 'provisional'"), postgresql_where=sa.text("status = 'provisional'"),
    )

    op.create_table(
        "device_speech_spans",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("device_id", sa.Uuid(), nullable=False),
        sa.Column("conversation_id", sa.Uuid(), nullable=True),
        sa.Column("chunk_id", sa.Uuid(), nullable=False),
        sa.Column("start_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("end_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["device_id"], ["capture_devices.id"],
                                name=op.f("fk_device_speech_spans_device_id_capture_devices"), ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["conversation_id"], ["device_conversations.id"],
                                name=op.f("fk_device_speech_spans_conversation_id_device_conversations"),
                                ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["chunk_id"], ["device_audio_chunks.id"],
                                name=op.f("fk_device_speech_spans_chunk_id_device_audio_chunks"), ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_device_speech_spans")),
    )
    op.create_index(op.f("ix_device_speech_spans_conversation_id"), "device_speech_spans", ["conversation_id"])
    op.create_index(op.f("ix_device_speech_spans_chunk_id"), "device_speech_spans", ["chunk_id"])
    op.create_index("ix_device_speech_spans_device_start", "device_speech_spans", ["device_id", "start_at"])

    op.create_table(
        "device_transcript_segments",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("conversation_id", sa.Uuid(), nullable=False),
        sa.Column("chunk_id", sa.Uuid(), nullable=False),
        sa.Column("start_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("end_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("speaker", sa.String(length=20), nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("confidence", sa.Float(), nullable=True),
        sa.Column("is_final", sa.Boolean(), nullable=False),
        *_timestamps(),
        sa.ForeignKeyConstraint(["conversation_id"], ["device_conversations.id"],
                                name=op.f("fk_device_transcript_segments_conversation_id_device_conversations"),
                                ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["chunk_id"], ["device_audio_chunks.id"],
                                name=op.f("fk_device_transcript_segments_chunk_id_device_audio_chunks"),
                                ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_device_transcript_segments")),
    )
    op.create_index("ix_device_transcript_segments_conv_start", "device_transcript_segments",
                    ["conversation_id", "start_at"])
    op.create_index(op.f("ix_device_transcript_segments_chunk_id"), "device_transcript_segments", ["chunk_id"])


def downgrade():
    op.drop_table("device_transcript_segments")
    op.drop_table("device_speech_spans")
    op.drop_table("device_conversations")
    op.drop_table("device_audio_chunks")
    op.drop_table("device_uploads")
    op.drop_table("device_face_checks")
    op.drop_table("capture_devices")
