"""Studio jobs that the backend runs itself by calling ElevenLabs.

A job lives in one database row and advances in a background task. Every
ElevenLabs generation ID is saved as soon as it exists, so a job interrupted by a
restart continues on the next status request without paying twice.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import AsyncIterator, Collection
from contextlib import asynccontextmanager
from copy import deepcopy
from typing import Any
from uuid import NAMESPACE_URL, uuid4, uuid5

import httpx
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings, settings
from app.core.database import AsyncSessionLocal
from app.core.errors import AppError
from app.integrations.media_service.elevenlabs_flows import (
    IMAGE_POLL_SECONDS,
    VIDEO_POLL_SECONDS,
    ElevenLabsError,
    ElevenLabsFlows,
    generation_error,
)

logger = logging.getLogger("orpheus.studio_jobs")

JOB_PREFIX = "elevenlabs-"
WORKER_ID = uuid4().hex
# Only the process holding the lease runs a job. A dead process loses it.
LEASE_SECONDS = 60
HEARTBEAT_SECONDS = 20
# ElevenLabs answers 429 when the plan's parallel generations are all in use.
BUSY_RETRIES = 20
DOWNLOAD_ATTEMPTS = 3


class JobStopped(Exception):
    """The job was cancelled, removed, or belongs to another process."""


def is_studio_job(job_id: str) -> bool:
    return job_id.startswith(JOB_PREFIX)


def studio_job_id(kind: str, user_id: str, idempotency_key: str) -> str:
    """The same user and key always give the same job, so a repeat is not billed."""
    return JOB_PREFIX + str(uuid5(NAMESPACE_URL, f"{kind}:{user_id}:{idempotency_key}"))


def public_error(error: Exception) -> dict[str, Any]:
    if isinstance(error, (AppError, ElevenLabsError)):
        return {"code": error.code, "message": str(error)}
    return {
        "code": "generation_failed",
        "message": "Generation stopped unexpectedly. Try again.",
    }


class StudioJobRunner:
    """Subclasses set the table, the JSON column with the job state, and ``run``."""

    model: Any
    state_field: str
    active_statuses: Collection[str]

    def __init__(
        self,
        runtime: Settings = settings,
        *,
        flows_transport: httpx.BaseTransport | None = None,
    ):
        self.settings = runtime
        self.flows_transport = flows_transport
        self.poll_seconds = {"image": IMAGE_POLL_SECONDS, "video": VIDEO_POLL_SECONDS}
        self.busy_seconds = 15.0
        self._tasks: dict[str, asyncio.Task[None]] = {}

    async def run(self, job_id: str) -> None:
        raise NotImplementedError

    def flows(self) -> ElevenLabsFlows:
        return ElevenLabsFlows(
            self.settings.elevenlabs_api_key or "",
            base_url=self.settings.elevenlabs_base_url,
            transport=self.flows_transport,
        )

    def require_provider(self) -> None:
        try:
            self.flows()
        except ElevenLabsError as error:
            raise AppError(
                code="ELEVENLABS_NOT_CONFIGURED",
                message="Set ELEVENLABS_API_KEY on the backend to generate media.",
                status_code=503,
            ) from error

    @asynccontextmanager
    async def locked(
        self, job_id: str, *, active: bool = False
    ) -> AsyncIterator[tuple[AsyncSession, Any, dict[str, Any]]]:
        """Change a job under a row lock. ``active`` refuses a stopped job."""
        async with AsyncSessionLocal() as session:
            job = await session.get(self.model, job_id, with_for_update=True)
            if job is None or (active and job.status not in self.active_statuses):
                raise JobStopped(job_id)
            state = deepcopy(getattr(job, self.state_field) or {})
            yield session, job, state
            setattr(job, self.state_field, state)
            await session.commit()

    async def load(self, job_id: str) -> tuple[Any, dict[str, Any]]:
        """Read a job, or stop if it is no longer active."""
        async with AsyncSessionLocal() as session:
            job = await session.get(self.model, job_id)
            if job is None or job.status not in self.active_statuses:
                raise JobStopped(job_id)
            return job, deepcopy(getattr(job, self.state_field) or {})

    def ensure_running(self, job_id: str) -> None:
        if job_id not in self._tasks:
            self._tasks[job_id] = asyncio.create_task(self._supervise(job_id))

    async def _supervise(self, job_id: str) -> None:
        heartbeat: asyncio.Task[None] | None = None
        try:
            async with self.locked(job_id, active=True) as (_, _job, state):
                lease = state.get("lease") or {}
                if lease.get("worker") != WORKER_ID and (
                    float(lease.get("until") or 0) > time.time()
                ):
                    return
                state["lease"] = self._lease()
            heartbeat = asyncio.create_task(self._heartbeat(job_id))
            try:
                await self.run(job_id)
            except JobStopped:
                pass
            except Exception as error:
                logger.exception("Studio job %s failed", job_id)
                async with self.locked(job_id, active=True) as (_, job, state):
                    job.status = "failed"
                    state["error"] = public_error(error)
            heartbeat.cancel()
            async with self.locked(job_id) as (_, _job, state):
                state.pop("lease", None)
        except JobStopped:
            pass
        except Exception:
            # The database is unreachable. The next status request tries again.
            logger.exception("Studio job %s was interrupted", job_id)
        finally:
            if heartbeat:
                heartbeat.cancel()
            self._tasks.pop(job_id, None)

    @staticmethod
    def _lease() -> dict[str, Any]:
        return {"worker": WORKER_ID, "until": time.time() + LEASE_SECONDS}

    async def _heartbeat(self, job_id: str) -> None:
        while True:
            await asyncio.sleep(HEARTBEAT_SECONDS)
            try:
                async with self.locked(job_id) as (_, _job, state):
                    state["lease"] = self._lease()
            except Exception as error:  # noqa: BLE001 - try again on the next beat
                logger.warning("Lease renewal failed for %s: %s", job_id, error)

    async def generate(
        self, job_id: str, slot: str, kind: str, body: dict[str, Any]
    ) -> tuple[bytes, str]:
        """Return the media for ``slot``, starting a generation only if needed."""
        _, state = await self.load(job_id)
        generation_id = (state.get("generations") or {}).get(slot)
        if not generation_id:
            generation_id = await self._create(job_id, kind, body)
            # Saved even if the job was cancelled meanwhile: it is already paid for.
            async with self.locked(job_id) as (_, _job, state):
                state.setdefault("generations", {})[slot] = generation_id
        try:
            return await self._collect(job_id, kind, generation_id)
        except ElevenLabsError as error:
            if error.status_code in {404, 422}:
                # This generation is lost, so another try must start a new one.
                async with self.locked(job_id) as (_, _job, state):
                    state.get("generations", {}).pop(slot, None)
            raise

    async def _create(self, job_id: str, kind: str, body: dict[str, Any]) -> str:
        flows = self.flows()
        for attempt in range(BUSY_RETRIES + 1):
            await self.load(job_id)
            try:
                return await asyncio.to_thread(flows.create, kind, body)
            except ElevenLabsError as error:
                # Only a refused request is safe to repeat. After any other failure
                # the generation may have started.
                if error.status_code != 429 or attempt == BUSY_RETRIES:
                    raise
            await asyncio.sleep(self.busy_seconds)
        raise AssertionError("unreachable")

    async def _collect(
        self, job_id: str, kind: str, generation_id: str
    ) -> tuple[bytes, str]:
        flows = self.flows()
        deadline = time.monotonic() + self.settings.media_job_timeout_seconds
        downloads = 0
        while True:
            await self.load(job_id)
            state: dict[str, Any] = {}
            try:
                state = await asyncio.to_thread(flows.get, kind, generation_id)
                if state.get("status") == "completed":
                    # Signed URLs expire, so each try uses a fresh one.
                    downloads += 1
                    return await asyncio.to_thread(flows.download, state)
            except ElevenLabsError as error:
                if not error.retryable or downloads >= DOWNLOAD_ATTEMPTS:
                    raise
            if state.get("status") == "failed":
                raise generation_error(state)
            if time.monotonic() >= deadline:
                raise ElevenLabsError(
                    "ElevenLabs is taking too long. Resume to keep waiting for the "
                    "same generation.",
                    code="elevenlabs_timeout",
                    status_code=504,
                    retryable=True,
                )
            await asyncio.sleep(self.poll_seconds[kind])
