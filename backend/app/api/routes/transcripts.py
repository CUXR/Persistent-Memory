"""Owner-scoped reads of device-captured conversations (#49), mounted under /transcripts.

Provisional conversations are readable from their first transcribed chunk.
"""
from uuid import UUID

from fastapi import APIRouter, Depends, Query

from app.api.deps import get_capture_transcripts
from app.api.routes.devices import call
from app.schema.device import CaptureConversationDetail, CaptureConversationPage, TranscriptSearchResult
from app.services.device_intake import CaptureTranscripts

router = APIRouter()


@router.get("/conversations", response_model=CaptureConversationPage)
async def recent_conversations(
    limit: int = Query(20, ge=1, le=50), cursor: str | None = Query(None, min_length=1, max_length=500),
    transcripts: CaptureTranscripts = Depends(get_capture_transcripts),
) -> CaptureConversationPage:
    """Newest first, across the owner's devices."""
    return await call(lambda: transcripts.recent(limit=limit, cursor=cursor))


@router.get("/conversations/{conversation_id:uuid}", response_model=CaptureConversationDetail)
async def conversation_detail(
    conversation_id: UUID, transcripts: CaptureTranscripts = Depends(get_capture_transcripts),
) -> CaptureConversationDetail:
    """One conversation and its transcript in capture order."""
    return await call(transcripts.detail, conversation_id)


@router.get("/search", response_model=TranscriptSearchResult)
async def search_transcripts(
    q: str = Query(..., min_length=1, max_length=200), limit: int = Query(20, ge=1, le=50),
    transcripts: CaptureTranscripts = Depends(get_capture_transcripts),
) -> TranscriptSearchResult:
    """Transcript segments containing `q` (case-insensitive), newest first."""
    return await call(lambda: transcripts.search(q, limit=limit))
