from collections.abc import Generator
from functools import lru_cache
from uuid import UUID

from fastapi import Depends, Header, HTTPException, Path, status
from sqlalchemy.orm import Session, sessionmaker

from app.core import database
from app.core.config import get_settings
from app.core.database import get_db
from app.crud.memory_store import MemoryStore
from app.models.user import User
from app.services.briefing import BriefingService
from app.services.device_intake import CaptureTranscripts, DeviceHooks, DeviceIntakeService


def get_db_session() -> Generator[Session, None, None]:
    yield from get_db()


def get_session_factory() -> sessionmaker[Session]:
    """The app-wide session factory. Tests override this dependency."""
    if database.SessionLocal is None:
        raise RuntimeError("Database driver not available for configured database_url")
    return database.SessionLocal


def get_current_owner(
    x_owner_id: str | None = Header(None, alias="X-Owner-Id"),
    session_factory: sessionmaker[Session] = Depends(get_session_factory),
) -> UUID:
    """The requesting owner. Every owner-scoped route depends on this.

    Development stand-in (#35): the client names its owner in the X-Owner-Id
    header, which is not authentication. Real user accounts replace this
    function, and routes stay unchanged.
    """
    try:
        owner_id = UUID(x_owner_id) if x_owner_id else None
    except ValueError:
        owner_id = None
    if owner_id is not None:
        with session_factory() as session:
            if session.get(User, owner_id) is None:
                owner_id = None
    if owner_id is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED,
                            detail="X-Owner-Id must name an existing user")
    return owner_id


@lru_cache
def _default_device_hooks() -> DeviceHooks:
    from app.services.device_models import (
        InsightFaceIdentifier, LLMConversationExtractor, SileroSpeechDetector, WhisperChunkTranscriber,
    )

    settings = get_settings()
    return DeviceHooks(
        face=InsightFaceIdentifier(),
        speech=SileroSpeechDetector(),
        audio_directory=settings.recording_directory / "device",
        transcriber=WhisperChunkTranscriber() if settings.device_transcription_enabled else None,
        extractor=(LLMConversationExtractor()
                   if settings.device_extraction_enabled and settings.openai_api_key else None),
    )


def get_device_hooks() -> DeviceHooks:
    """Models used by device intake, loaded once per process. Tests override this."""
    return _default_device_hooks()


def get_device_intake(
    device_id: str = Path(..., min_length=1, max_length=100, pattern=r"^[A-Za-z0-9._-]+$"),
    owner_id: UUID = Depends(get_current_owner),
    session_factory: sessionmaker[Session] = Depends(get_session_factory),
    hooks: DeviceHooks = Depends(get_device_hooks),
) -> DeviceIntakeService:
    if device_id in (".", ".."):
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="Invalid device ID")
    return DeviceIntakeService(session_factory, owner_id, device_id, hooks)


def get_capture_transcripts(
    owner_id: UUID = Depends(get_current_owner),
    session_factory: sessionmaker[Session] = Depends(get_session_factory),
) -> CaptureTranscripts:
    return CaptureTranscripts(session_factory, owner_id)


def get_briefing_service(
    owner_id: UUID = Depends(get_current_owner),
    session_factory: sessionmaker[Session] = Depends(get_session_factory),
) -> BriefingService:
    store = MemoryStore.from_session_factory(session_factory, owner_user_id=owner_id)
    return BriefingService(store)
