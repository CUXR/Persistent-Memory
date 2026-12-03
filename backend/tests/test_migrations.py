"""Exercise real Alembic upgrades separately from create_all-based fixtures."""
import os
from pathlib import Path
import subprocess
import sys

from sqlalchemy import create_engine, inspect, text


ROOT = Path(__file__).resolve().parents[2]


def migrate(url, *arguments):
    result = subprocess.run(
        [sys.executable, "-m", "alembic", "-c", "backend/alembic.ini", *arguments],
        cwd=ROOT, env={**os.environ, "DATABASE_URL": url},
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout


def test_empty_database_upgrade_and_downgrade(tmp_path):
    url = f"sqlite+pysqlite:///{tmp_path / 'fresh.sqlite'}"
    migrate(url, "upgrade", "head")
    engine = create_engine(url)
    assert "audio_jobs" in inspect(engine).get_table_names()
    assert "voice_discovery" in {column["name"] for column in inspect(engine).get_columns("audio_jobs")}
    assert "voice_embedding" in {column["name"] for column in inspect(engine).get_columns("users")}
    assert {"capture_devices", "device_conversations", "device_transcript_segments"} <= set(
        inspect(engine).get_table_names())
    with engine.connect() as connection:
        assert connection.scalar(text("SELECT version_num FROM alembic_version")) == "0004_device_intake"
    engine.dispose()
    seed = subprocess.run(
        [sys.executable, "backend/scripts/seed_memory_store.py"], cwd=ROOT,
        env={**os.environ, "DATABASE_URL": url}, capture_output=True, text=True,
    )
    assert seed.returncode == 0, seed.stderr
    assert "Seeded person:" in seed.stdout
    migrate(url, "downgrade", "base")
    engine = create_engine(url)
    assert inspect(engine).get_table_names() == ["alembic_version"]
    engine.dispose()


def test_audio_upgrade_preserves_existing_users_and_partner_voices(tmp_path):
    url = f"sqlite+pysqlite:///{tmp_path / 'existing.sqlite'}"
    migrate(url, "upgrade", "0001_baseline")
    engine = create_engine(url)
    with engine.begin() as connection:
        connection.execute(text("""
            INSERT INTO users (id, first_name, last_name, username, preferences, created_at, updated_at)
            VALUES ('11111111111111111111111111111111', 'Seed', 'Owner', 'seed', '{}', CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)
        """))
        connection.execute(text("""
            INSERT INTO people (id, user_id, first_name, last_name, persona90, voice_embedding,
                                voice_embedding_model, created_at, updated_at)
            VALUES ('22222222222222222222222222222222', '11111111111111111111111111111111',
                    'Emily', 'Chen', '[]', '[1, 0]', 'legacy', CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)
        """))
    engine.dispose()
    migrate(url, "upgrade", "head")
    engine = create_engine(url)
    with engine.connect() as connection:
        assert connection.scalar(text("SELECT username FROM users")) == "seed"
        assert connection.scalar(text("SELECT voice_embedding FROM users")) is None
        assert connection.scalar(text("SELECT voice_embedding FROM people")) == "[1, 0]"
        assert connection.scalar(text("SELECT voice_embedding_model FROM people")) == "legacy"
    engine.dispose()


def test_postgres_migration_compiles_vector_schema():
    sql = migrate("postgresql+psycopg://unused:unused@localhost/unused", "upgrade", "head", "--sql")
    assert "CREATE EXTENSION IF NOT EXISTS vector" in sql
    assert "CREATE TABLE audio_jobs" in sql
    assert "ALTER TABLE users ADD COLUMN voice_embedding VECTOR(512)" in sql
    assert ("CREATE UNIQUE INDEX uq_device_conversations_one_provisional ON device_conversations "
            "(device_id) WHERE status = 'provisional'") in sql


def test_device_lock_is_a_row_lock_on_postgres():
    from sqlalchemy import select
    from sqlalchemy.dialects import postgresql
    from sqlalchemy.dialects.postgresql import insert

    from app.models.device import CaptureDevice

    upsert = insert(CaptureDevice).values(user_id=None, device_key="d").on_conflict_do_nothing(
        index_elements=["user_id", "device_key"])
    assert "ON CONFLICT (user_id, device_key) DO NOTHING" in str(upsert.compile(dialect=postgresql.dialect()))
    lock = select(CaptureDevice).with_for_update()
    assert str(lock.compile(dialect=postgresql.dialect())).endswith("FOR UPDATE")


def test_audio_cli_help_does_not_require_database_configuration():
    environment = {key: value for key, value in os.environ.items() if key != "DATABASE_URL"}
    result = subprocess.run(
        [sys.executable, "-m", "app.cli.audio", "--help"], cwd=ROOT,
        env=environment, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "capture-file" in result.stdout
