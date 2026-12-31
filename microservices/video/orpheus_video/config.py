from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

from .elevenlabs_flows import (
    DEFAULT_IMAGE_MODEL,
    DEFAULT_VIDEO_MODEL,
    video_durations,
)
from .llm import DEFAULT_BASE_URL

T = TypeVar("T")

DEFAULT_PLANNER_MODEL = "gpt-5.6"
DEFAULT_TRANSCRIPTION_MODEL = "scribe_v2"


def _env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


def modal_client(client: Callable[[str, str], T], prefix: str) -> T | None:
    """Build a TRIBE or FaceFusion client, or None when it is not configured."""
    url, token = _env(f"{prefix}_URL"), _env(f"{prefix}_TOKEN")
    return client(url, token) if url and token else None


def _optional_int(name: str) -> int | None:
    value = _env(name)
    return int(value) if value else None


def _table_from_volume(volume: str, table: str) -> str:
    parts = Path(volume).parts
    if len(parts) >= 5 and parts[1] == "Volumes":
        return f"{parts[2]}.{parts[3]}.{table}"
    return ""


@dataclass(frozen=True)
class Settings:
    app_env: str
    databricks_host: str
    volume_root: Path
    preprocessing_job_id: int | None
    scene_video_job_id: int | None
    assembly_job_id: int | None
    character_service_url: str
    character_service_app_name: str
    openai_model: str
    image_model: str
    video_model: str
    transcription_model: str
    prompt_version: str
    openai_base_url: str = DEFAULT_BASE_URL
    provider_proxy_url: str = ""
    provider_proxy_app_name: str = ""
    warehouse_id: str = ""
    jobs_table: str = ""
    events_table: str = ""
    max_reference_bytes: int = 20 * 1024 * 1024
    max_audio_bytes: int = 250 * 1024 * 1024
    video_resolution: str = "1080p"
    video_timeout_seconds: int = 1800

    @classmethod
    def from_env(cls) -> Settings:
        app_env = _env("APP_ENV", "development").lower()
        volume = _env("VIDEO_VOLUME_PATH")
        if not volume:
            if app_env in {"local", "test", "development"}:
                volume = str(Path.cwd() / ".local-video-volume")
            else:
                raise RuntimeError("VIDEO_VOLUME_PATH is required")
        jobs_table = _env("VIDEO_JOBS_TABLE") or _table_from_volume(
            volume, "video_jobs"
        )
        events_table = _env("VIDEO_EVENTS_TABLE") or _table_from_volume(
            volume, "video_generation_events"
        )
        return cls(
            app_env=app_env,
            databricks_host=_env("DATABRICKS_HOST").rstrip("/"),
            volume_root=Path(volume),
            preprocessing_job_id=_optional_int("VIDEO_PREPROCESSING_JOB_ID"),
            scene_video_job_id=_optional_int("VIDEO_SCENE_JOB_ID"),
            assembly_job_id=_optional_int("VIDEO_ASSEMBLY_JOB_ID"),
            character_service_url=_env("CHARACTER_SERVICE_URL").rstrip("/"),
            character_service_app_name=_env("CHARACTER_SERVICE_APP_NAME"),
            openai_model=_env("OPENAI_MODEL") or DEFAULT_PLANNER_MODEL,
            openai_base_url=_env("OPENAI_BASE_URL") or DEFAULT_BASE_URL,
            image_model=_env("ELEVENLABS_IMAGE_MODEL") or DEFAULT_IMAGE_MODEL,
            video_model=_env("ELEVENLABS_VIDEO_MODEL") or DEFAULT_VIDEO_MODEL,
            transcription_model=(
                _env("ELEVENLABS_TRANSCRIPTION_MODEL") or DEFAULT_TRANSCRIPTION_MODEL
            ),
            prompt_version=_env("VIDEO_PROMPT_VERSION", "video-workflow-v1"),
            provider_proxy_url=_env("VIDEO_PROVIDER_PROXY_URL").rstrip("/"),
            provider_proxy_app_name=_env("VIDEO_PROVIDER_PROXY_APP_NAME"),
            warehouse_id=_env("DATABRICKS_WAREHOUSE_ID"),
            jobs_table=jobs_table,
            events_table=events_table,
            video_resolution=_env("ELEVENLABS_VIDEO_RESOLUTION") or "1080p",
            video_timeout_seconds=int(_env("VIDEO_TIMEOUT_SECONDS", "1800")),
        )

    @property
    def local_execution(self) -> bool:
        return self.app_env in {"local", "test", "development"}

    @property
    def video_durations(self) -> tuple[int, ...]:
        return video_durations(self.video_model)

    def require_app_runtime(self) -> None:
        missing = [
            name
            for name, value in (
                ("VIDEO_PREPROCESSING_JOB_ID", self.preprocessing_job_id),
                ("VIDEO_SCENE_JOB_ID", self.scene_video_job_id),
                ("VIDEO_ASSEMBLY_JOB_ID", self.assembly_job_id),
                ("DATABRICKS_HOST", self.databricks_host),
                ("CHARACTER_SERVICE_URL", self.character_service_url),
                ("DATABRICKS_WAREHOUSE_ID", self.warehouse_id),
                ("VIDEO_JOBS_TABLE", self.jobs_table),
                ("VIDEO_EVENTS_TABLE", self.events_table),
            )
            if value in {None, ""}
        ]
        if missing:
            raise RuntimeError(f"Missing App configuration: {', '.join(missing)}")
