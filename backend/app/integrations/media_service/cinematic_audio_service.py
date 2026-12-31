from __future__ import annotations

from typing import Any
from urllib.parse import urlsplit

import httpx
from pydantic import BaseModel, Field

from app.config import Settings, settings
from app.integrations.databricks_auth import service_token
from app.integrations.media_service.speech import synthesize


class AudioRender(BaseModel):
    provider: str = "elevenlabs"
    job_id: str
    duration_seconds: float
    audio_url: str
    captions_url: str | None = None
    data_url: str | None = None
    has_music: bool = False
    voices: dict[str, str] = Field(default_factory=dict)
    captions: list[dict[str, Any]] = Field(default_factory=list)
    cue_sheet: list[dict[str, Any]] = Field(default_factory=list)
    content: bytes | None = Field(default=None, repr=False)
    mime_type: str = "audio/wav"


class CinematicAudioServiceClient:
    def __init__(
        self,
        runtime: Settings = settings,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        self.settings = runtime
        self.transport = transport

    def _headers(self) -> dict[str, str]:
        headers = {"Accept": "application/json"}
        token = service_token(
            self.settings.audio_service_token, self.settings.audio_service_base_url
        )
        if token:
            headers["Authorization"] = f"Bearer {token}"
        return headers

    async def render(
        self,
        *,
        script: str,
        music: bool = True,
    ) -> AudioRender:
        if self.settings.cinematic_media_mode == "elevenlabs":
            return await self._render_direct(script=script)
        async with httpx.AsyncClient(
            base_url=self.settings.audio_service_base_url,
            timeout=self.settings.media_job_timeout_seconds,
            transport=self.transport,
        ) as client:
            response = await client.post(
                "/api/audio/render",
                json={"script": script, "music": music},
                headers=self._headers(),
            )
            response.raise_for_status()
            payload = response.json()
        audio_url = self._safe_asset_path(payload.get("audio_url"))
        job_id = str(payload.get("job") or payload.get("job_id") or "")
        if not job_id:
            raise ValueError("Audio service returned no job ID.")
        return AudioRender(
            provider=str(payload.get("provider") or "elevenlabs"),
            job_id=job_id,
            duration_seconds=float(
                payload.get("duration_seconds") or payload.get("duration") or 0
            ),
            audio_url=audio_url,
            captions_url=self._optional_asset_path(payload.get("srt_url")),
            data_url=self._optional_asset_path(payload.get("data_url")),
            has_music=bool(payload.get("has_music")),
            voices=payload.get("voices") or {},
            captions=payload.get("captions") or [],
            cue_sheet=payload.get("cue_sheet") or [],
        )

    async def _render_direct(self, *, script: str) -> AudioRender:
        speech = await synthesize(script, self.settings, transport=self.transport)
        return AudioRender(
            provider=speech.provider,
            job_id=speech.job_id,
            duration_seconds=speech.duration_seconds,
            audio_url=f"{speech.provider}://speech",
            voices=speech.voices,
            content=speech.content,
            mime_type=speech.mime_type,
        )

    async def asset(self, path: str) -> tuple[bytes, str]:
        safe_path = self._safe_asset_path(path)
        async with httpx.AsyncClient(
            base_url=self.settings.audio_service_base_url,
            timeout=120,
            transport=self.transport,
        ) as client:
            response = await client.get(
                safe_path,
                headers=self._headers(),
            )
            response.raise_for_status()
            return (
                response.content,
                response.headers.get(
                    "content-type",
                    "application/octet-stream",
                ),
            )

    @classmethod
    def _optional_asset_path(cls, value: Any) -> str | None:
        return cls._safe_asset_path(value) if value else None

    @staticmethod
    def _safe_asset_path(value: Any) -> str:
        if not isinstance(value, str):
            raise TypeError("Audio service returned an invalid asset path.")
        parsed = urlsplit(value)
        if parsed.scheme or parsed.netloc or not parsed.path.startswith("/out/"):
            raise ValueError("Audio service asset path is outside /out.")
        if ".." in parsed.path.split("/"):
            raise ValueError("Audio service asset path contains traversal.")
        return parsed.path


cinematic_audio_service_client = CinematicAudioServiceClient()
