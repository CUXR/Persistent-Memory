"""Device intake (#49), mounted under /devices. Contract: docs/contracts/devices/."""
from __future__ import annotations

from datetime import datetime
from typing import Callable, TypeVar
from uuid import UUID

from fastapi import APIRouter, BackgroundTasks, Depends, Header, HTTPException, Request
from starlette.concurrency import run_in_threadpool

from app.api.deps import get_device_intake
from app.schema.device import AudioUploadStatus, IntakeAck
from app.services.device_intake import (
    AUDIO_TYPES, FRAME_TYPES, MAX_AUDIO_BYTES, MAX_FRAME_BYTES, DeviceIntakeService, IntakeError,
    UnsupportedMediaType, UploadMeta, UploadTooLarge,
)

router = APIRouter()
T = TypeVar("T")


def raise_http(error: IntakeError) -> HTTPException:
    return HTTPException(status_code=error.status_code, detail=error.detail)


async def call(function: Callable[..., T], *args) -> T:
    try:
        return await run_in_threadpool(function, *args)
    except IntakeError as error:
        raise raise_http(error) from error


def upload_meta(
    idempotency_key: UUID = Header(..., alias="Idempotency-Key",
                                   description="Client-generated UUID; reuse it for every retry of this upload"),
    sequence: int = Header(..., alias="X-Capture-Sequence", ge=0,
                           description="Position in this device's frame or audio stream"),
    captured_at: datetime = Header(..., alias="X-Captured-At",
                                   description="Capture time, ISO 8601 with timezone; audio: first sample"),
) -> UploadMeta:
    try:
        return UploadMeta(upload_id=idempotency_key, sequence=sequence, captured_at=captured_at)
    except IntakeError as error:
        raise raise_http(error) from error


async def read_body(request: Request, limit: int, types: set[str]) -> bytes:
    content_type = request.headers.get("content-type", "").split(";")[0].strip().lower()
    if content_type not in types:
        raise raise_http(UnsupportedMediaType(f"Content-Type must be one of {', '.join(sorted(types))}"))
    declared = request.headers.get("content-length")
    if declared is not None and declared.isdigit() and int(declared) > limit:
        raise raise_http(UploadTooLarge(f"Body is limited to {limit} bytes"))
    body = bytearray()
    async for part in request.stream():
        body.extend(part)
        if len(body) > limit:
            raise raise_http(UploadTooLarge(f"Body is limited to {limit} bytes"))
    return bytes(body)


@router.post("/{device_id}/frames", response_model=IntakeAck)
async def upload_frame(
    request: Request, background: BackgroundTasks, meta: UploadMeta = Depends(upload_meta),
    service: DeviceIntakeService = Depends(get_device_intake),
) -> IntakeAck:
    """A camera frame, about every 5 seconds. Returns the brief of the person in view."""
    body = await read_body(request, MAX_FRAME_BYTES, FRAME_TYPES)
    ack = await call(service.receive_frame, meta, body)
    # A frame can end a qualified conversation, which then needs extraction.
    background.add_task(service.process_pending)
    return ack


@router.post("/{device_id}/audio", response_model=IntakeAck)
async def upload_audio(
    request: Request, background: BackgroundTasks, meta: UploadMeta = Depends(upload_meta),
    service: DeviceIntakeService = Depends(get_device_intake),
) -> IntakeAck:
    """An audio chunk (WAV), about every 8-10 seconds. Acknowledged before transcription."""
    body = await read_body(request, MAX_AUDIO_BYTES, AUDIO_TYPES)
    ack = await call(service.receive_audio, meta, body)
    background.add_task(service.process_pending)
    return ack


@router.get("/{device_id}/audio/{upload_id}", response_model=AudioUploadStatus)
async def audio_status(
    upload_id: UUID, service: DeviceIntakeService = Depends(get_device_intake),
) -> AudioUploadStatus:
    """Whether an acknowledged audio chunk was kept, and its transcription status."""
    return await call(service.audio_status, upload_id)
