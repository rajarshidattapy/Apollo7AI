from __future__ import annotations

import mimetypes
import subprocess
from pathlib import Path
from urllib.parse import urlparse

import httpx

from app.config import settings
from app.services.elevenlabs_flows import (
    ElevenLabsFlows,
    Reference,
    image_request,
    video_request,
)
from app.services.llm import LLMClient
from app.services.scene_pipeline import build_planning_prompt
from app.video_models import (
    CompiledShot,
    MediaAsset,
    PlanningPromptRequest,
    SceneSpec,
)


def plan_scene(request: PlanningPromptRequest, *, model: str | None = None) -> SceneSpec:
    """Run the director prompt on the configured LLM."""
    prompt = build_planning_prompt(request)
    client = LLMClient(
        settings.openai_api_key or "", base_url=settings.openai_base_url
    )
    return client.complete_json(
        model=model or settings.openai_model,
        messages=[
            {"role": "system", "content": prompt.system_prompt},
            {"role": "user", "content": prompt.user_prompt},
        ],
        schema=prompt.response_schema,
        schema_name="scene_spec",
        validate=SceneSpec.model_validate,
    ).value


class ElevenLabsMediaClient:
    """Thin execution layer for prompts compiled by scene_pipeline."""

    def __init__(self, flows: ElevenLabsFlows | None = None) -> None:
        self._flows = flows or ElevenLabsFlows(
            settings.elevenlabs_api_key or "", base_url=settings.elevenlabs_base_url
        )

    def generate_keyframe(
        self,
        *,
        prompt: str,
        references: list[MediaAsset],
        output_path: Path,
        aspect_ratio: str = "16:9",
    ) -> Path:
        """Generate one keyframe while conditioning on canonical references.

        The returned path has the suffix of the image type the model produced.
        """
        image = self._flows.generate(
            "image",
            image_request(
                model=settings.elevenlabs_image_model,
                prompt=prompt,
                aspect_ratio=aspect_ratio,
                references=[_reference(asset) for asset in references],
            ),
            timeout_seconds=600,
        )
        suffix = mimetypes.guess_extension(image.mime_type) or output_path.suffix
        output_path = output_path.with_suffix(suffix)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(image.content)
        return output_path

    def generate_video(
        self,
        compiled: CompiledShot,
        output_path: Path,
        *,
        timeout_seconds: int = 1200,
    ) -> Path:
        request = dict(compiled.provider_request)
        for frame in ("start_frame", "end_frame"):
            if request.get(frame):
                request[frame] = _reference(MediaAsset.model_validate(request[frame]))
        request["references"] = [
            _reference(MediaAsset.model_validate(item))
            for item in request.get("references", [])
        ]
        video = self._flows.generate(
            "video", video_request(**request), timeout_seconds=timeout_seconds
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(video.content)
        return output_path


def mux_audio(
    *,
    video_path: Path,
    audio_path: Path,
    output_path: Path,
    strategy: str = "replace",
    audio_start_seconds: float = 0,
    audio_duration_seconds: float | None = None,
) -> Path:
    """Apply final dialogue audio without re-encoding the generated video stream."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    audio_input = []
    if audio_start_seconds > 0:
        audio_input.extend(["-ss", f"{audio_start_seconds:.3f}"])
    if audio_duration_seconds is not None:
        audio_input.extend(["-t", f"{audio_duration_seconds:.3f}"])
    audio_input.extend(["-i", str(audio_path)])
    if strategy == "replace":
        command = [
            "ffmpeg",
            "-y",
            "-i",
            str(video_path),
            *audio_input,
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-shortest",
            str(output_path),
        ]
    elif strategy == "mix":
        command = [
            "ffmpeg",
            "-y",
            "-i",
            str(video_path),
            *audio_input,
            "-filter_complex",
            (
                "[0:a]volume=0.25[generated];"
                "[generated][1:a]amix=inputs=2:duration=first:normalize=0[mixed]"
            ),
            "-map",
            "0:v:0",
            "-map",
            "[mixed]",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-shortest",
            str(output_path),
        ]
    else:
        raise ValueError("strategy must be 'replace' or 'mix'")
    subprocess.run(command, check=True, capture_output=True)
    return output_path


def _reference(asset: MediaAsset) -> Reference:
    return _read_asset_bytes(asset), asset.mime_type


def _read_asset_bytes(asset: MediaAsset) -> bytes:
    parsed = urlparse(asset.uri)
    if parsed.scheme in {"http", "https"}:
        response = httpx.get(asset.uri, follow_redirects=True, timeout=60)
        response.raise_for_status()
        return response.content
    if parsed.scheme == "gs":
        raise ValueError(
            f"{asset.asset_id}: download GCS assets first; use a local path or an "
            "HTTPS URL."
        )
    return _local_path(asset.uri).read_bytes()


def _local_path(uri: str) -> Path:
    parsed = urlparse(uri)
    return Path(parsed.path if parsed.scheme == "file" else uri).expanduser().resolve()
