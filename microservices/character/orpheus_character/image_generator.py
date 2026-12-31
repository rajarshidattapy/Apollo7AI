from __future__ import annotations

import asyncio
import random
import time
import uuid
from collections.abc import Awaitable, Callable, Sequence
from datetime import UTC
from pathlib import Path
from typing import Any, Protocol

from .elevenlabs_flows import ElevenLabsFlows, GeneratedMedia, image_request
from .imaging import normalize_generated_bytes

IMAGE_RESOLUTION = "1K"
OUTPUT_SIZE = "1024x1536"

EventRecorder = Callable[[dict[str, Any]], Awaitable[None]]


class GenerationFailed(RuntimeError):
    def __init__(self, operation: str, public_error: dict[str, Any]):
        super().__init__(public_error.get("message", f"{operation} failed"))
        self.operation = operation
        self.public_error = public_error


def _error_details(error: Exception) -> dict[str, Any]:
    return {
        "type": type(error).__name__,
        "code": getattr(error, "code", None),
        "status_code": getattr(error, "status_code", None),
        "message": "The image generation request could not be completed.",
    }


class ImageClient(Protocol):
    async def generate(
        self, *, model: str, prompt: str, references: Sequence[bytes]
    ) -> GeneratedMedia: ...


class ElevenLabsImageClient:
    """Calls ElevenLabs directly. The app proxy and local runs use this."""

    def __init__(self, api_key: str, *, flows: ElevenLabsFlows | None = None):
        self.flows = flows or ElevenLabsFlows(api_key)

    async def generate(
        self, *, model: str, prompt: str, references: Sequence[bytes]
    ) -> GeneratedMedia:
        body = image_request(
            model=model,
            prompt=prompt,
            aspect_ratio="2:3",
            resolution=IMAGE_RESOLUTION,
            references=[(content, "image/png") for content in references],
        )
        return await asyncio.to_thread(
            self.flows.generate, "image", body, timeout_seconds=180
        )


class ImageGenerator:
    """Retries generations and records an event for every billable attempt."""

    def __init__(
        self,
        *,
        client: ImageClient,
        model: str,
        attempts: int = 3,
        sleeper: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ):
        self.client = client
        self.model = model
        self.attempts = attempts
        self.sleeper = sleeper

    async def edit(
        self,
        *,
        job_id: str,
        run_id: int,
        operation: str,
        angle: str | None,
        references: Sequence[Path],
        prompt: str,
        record: EventRecorder,
    ) -> bytes:
        last_error: dict[str, Any] = {
            "type": "GenerationFailed",
            "message": "The image generation request could not be completed.",
        }
        for attempt in range(1, self.attempts + 1):
            started_at = time.time()
            event_id = str(
                uuid.uuid5(
                    uuid.UUID("5ed82776-b956-48f4-82d8-72834b14882d"),
                    f"{job_id}:{operation}:{angle or ''}:{attempt}",
                )
            )

            def event(started_at=started_at, event_id=event_id, attempt=attempt, **values):
                return {
                    "event_id": event_id,
                    "job_id": job_id,
                    "run_id": run_id,
                    "operation": operation,
                    "angle": angle,
                    "attempt": attempt,
                    "started_at": _iso_from_epoch(started_at),
                    "finished_at": _iso_from_epoch(time.time()),
                    "latency_ms": round((time.time() - started_at) * 1000),
                    "provider": "elevenlabs",
                    "model": self.model,
                    "quality": IMAGE_RESOLUTION,
                    "size": OUTPUT_SIZE,
                    # ElevenLabs bills credits and does not report them here.
                    "usage": None,
                    "pricing": None,
                    "cost_usd": None,
                    "cost_status": "unknown",
                    **values,
                }

            generated: GeneratedMedia | None = None
            try:
                generated = await self.client.generate(
                    model=self.model,
                    prompt=prompt,
                    references=[reference.read_bytes() for reference in references],
                )
                image = normalize_generated_bytes(generated.content)
            except Exception as error:  # noqa: BLE001 - provider/decoder boundary
                last_error = _error_details(error)
                should_retry = (
                    getattr(error, "retryable", False) and attempt < self.attempts
                )
                await record(
                    event(
                        status="retrying" if should_retry else "failed",
                        request_id=generated.generation_id if generated else None,
                        bytes=0,
                        error=last_error,
                    )
                )
                if not should_retry:
                    break
                delay = (2 ** (attempt - 1)) + random.uniform(0, 0.25)
                await self.sleeper(delay)
                continue

            # Keep telemetry failures outside the API retry block. Reissuing a
            # successful image request because a Delta write failed would
            # create duplicate spend.
            await record(
                event(
                    status="succeeded",
                    request_id=generated.generation_id,
                    bytes=len(image),
                    error=None,
                )
            )
            return image
        raise GenerationFailed(operation, last_error)


def local_event(
    *,
    job_id: str,
    run_id: int,
    operation: str,
    latency_ms: int,
    byte_count: int,
) -> dict[str, Any]:
    now = time.time()
    return {
        "event_id": str(
            uuid.uuid5(
                uuid.UUID("5ed82776-b956-48f4-82d8-72834b14882d"),
                f"{job_id}:{operation}:local",
            )
        ),
        "job_id": job_id,
        "run_id": run_id,
        "operation": operation,
        "angle": None,
        "attempt": 1,
        "status": "succeeded",
        "started_at": _iso_from_epoch(now - latency_ms / 1000),
        "finished_at": _iso_from_epoch(now),
        "latency_ms": latency_ms,
        "provider": "local",
        "request_id": None,
        "model": None,
        "quality": None,
        "size": "2048x1536",
        "usage": None,
        "pricing": None,
        "cost_usd": 0.0,
        "cost_status": "not_billable",
        "bytes": byte_count,
        "error": None,
    }


def _iso_from_epoch(value: float) -> str:
    from datetime import datetime

    return datetime.fromtimestamp(value, UTC).isoformat()
