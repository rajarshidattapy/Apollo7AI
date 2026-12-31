"""Reviews a generated clip with TRIBE v2 (engagement) and the LLM (visuals)."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import openai
from pydantic import BaseModel, Field

from app.config import Settings
from app.core.errors import AppError
from app.integrations.llm.structured_output import complete_structured
from app.integrations.media_service.modal_services import (
    ModalServiceError,
    TribeClient,
    engagement,
)

logger = logging.getLogger("orpheus.clip_critic")

FRAME_COUNT = 6
MINIMUM_SCORES = {
    "identity_score": 0.85,
    "continuity_score": 0.80,
    "action_score": 0.75,
    "camera_score": 0.75,
    "overall_score": 0.80,
}
# Models that rejected image input, so later reviews skip straight past it.
_text_only_models: set[str] = set()


class VisualReview(BaseModel):
    identity_score: float = Field(ge=0, le=1)
    continuity_score: float = Field(ge=0, le=1)
    action_score: float = Field(ge=0, le=1)
    camera_score: float = Field(ge=0, le=1)
    overall_score: float = Field(ge=0, le=1)
    issues: list[str]
    retry_prompt: str


class PacingReview(BaseModel):
    retry_prompt: str


def can_review(settings: Settings) -> bool:
    return bool(
        settings.openai_api_key or (settings.tribe_url and settings.tribe_token)
    )


async def review_clip(
    video: bytes, *, prompt: str, keyframe: bytes | None, settings: Settings
) -> dict[str, Any]:
    """Return a report. A critic that is unavailable is left out, never faked."""
    predicted = await _predict_engagement(video, settings)
    weak_moments = predicted["weak_moments"] if predicted else []
    report: dict[str, Any] = {
        "passed": not weak_moments,
        "visuals_reviewed": False,
        "engagement": predicted,
        "issues": list(weak_moments),
        "retry_prompt": " ".join(weak_moments),
    }
    if not settings.openai_api_key:
        return report
    try:
        visual = await _review_visuals(video, prompt, keyframe, predicted, settings)
        if visual:
            scores = visual.model_dump(include=set(MINIMUM_SCORES))
            report.update(scores)
            report["visuals_reviewed"] = True
            report["passed"] = report["passed"] and all(
                scores[name] >= minimum for name, minimum in MINIMUM_SCORES.items()
            )
            report["issues"] += visual.issues
            report["retry_prompt"] = visual.retry_prompt or report["retry_prompt"]
        elif weak_moments:
            pacing, _ = await complete_structured(
                system_prompt=(
                    "You direct AI-generated film clips. You cannot see this clip. "
                    "Write a short retry_prompt that fixes the weak moments by making "
                    "the action clearer or stronger. Do not change the characters, "
                    "location, dialogue, or camera, and do not claim visual flaws."
                ),
                user_prompt=json.dumps(
                    {"shot": prompt, "weak_moments": weak_moments}, ensure_ascii=False
                ),
                output_model=PacingReview,
                model=settings.reasoning_model,
            )
            report["retry_prompt"] = pacing.retry_prompt or report["retry_prompt"]
    except (openai.OpenAIError, AppError, RuntimeError, ValueError) as error:
        logger.warning("LLM clip review skipped: %s", error)
    return report


async def _predict_engagement(
    video: bytes, settings: Settings
) -> dict[str, Any] | None:
    if not (settings.tribe_url and settings.tribe_token):
        return None
    client = TribeClient(settings.tribe_url, settings.tribe_token)
    try:
        return engagement(await asyncio.to_thread(client.predict, video))
    except (ModalServiceError, KeyError, TypeError, ValueError) as error:
        logger.warning("TRIBE review skipped: %s", error)
        return None


async def _review_visuals(
    video: bytes,
    prompt: str,
    keyframe: bytes | None,
    predicted: dict[str, Any] | None,
    settings: Settings,
) -> VisualReview | None:
    """Review sampled frames, or return None if the model cannot read images."""
    model = settings.reasoning_model
    if model in _text_only_models:
        return None
    images = await asyncio.to_thread(sample_frames, video)
    if keyframe:
        images.insert(0, _data_url(keyframe, "image/png"))
    try:
        review, _ = await complete_structured(
            system_prompt=(
                "You are the visual critic for AI-generated film clips. Score how "
                "well the clip follows its shot, from 0 to 1, and list concrete "
                "issues. "
                + (
                    "The first image is the approved keyframe: judge identity and "
                    "continuity against it. The rest are frames from the clip, in "
                    "order. "
                    if keyframe
                    else "The images are frames from the clip, in order. "
                )
                + "engagement is an uncalibrated prediction: use it only to find weak "
                "moments. retry_prompt is a short correction for one more attempt."
            ),
            user_prompt=json.dumps(
                {"shot": prompt, "engagement": predicted}, ensure_ascii=False
            ),
            output_model=VisualReview,
            model=model,
            images=images,
        )
    except (openai.BadRequestError, openai.UnprocessableEntityError) as error:
        logger.warning("%s cannot review images: %s", model, error)
        _text_only_models.add(model)
        return None
    return review


def _data_url(content: bytes, mime_type: str) -> str:
    return f"data:{mime_type};base64,{base64.b64encode(content).decode('ascii')}"


def sample_frames(video: bytes) -> list[str]:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg is required to review clips.")
    with tempfile.TemporaryDirectory(prefix="orpheus-critic-") as directory:
        source = Path(directory) / "clip.mp4"
        source.write_bytes(video)
        # One frame per second, then an even pick across the whole clip.
        completed = subprocess.run(
            [
                ffmpeg,
                "-y",
                "-i",
                source.as_posix(),
                "-vf",
                "fps=1,scale=768:-2",
                "-q:v",
                "4",
                (Path(directory) / "frame-%03d.jpg").as_posix(),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        frames = sorted(Path(directory).glob("frame-*.jpg"))
        if completed.returncode != 0 or not frames:
            raise RuntimeError(f"Frame sampling failed: {completed.stderr[-300:]}")
        step = max(1, len(frames) / FRAME_COUNT)
        picked = [
            frames[int(index * step)]
            for index in range(FRAME_COUNT)
            if int(index * step) < len(frames)
        ]
        return [_data_url(path.read_bytes(), "image/jpeg") for path in picked]
