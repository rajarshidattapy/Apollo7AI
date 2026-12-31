from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import httpx

from .elevenlabs_flows import (
    DEFAULT_BASE_URL,
    ElevenLabsError,
    ElevenLabsFlows,
    image_request,
    video_request,
)
from .llm import LLMClient, LLMError
from .media import MediaValidationError, sanitize_reference_image
from .models import CriticReport, NormalizedProjectPlan
from .ports import GeneratedImage, GeneratedVideo, StructuredResult

LOGGER = logging.getLogger("orpheus_video.providers")


class ProviderServiceError(RuntimeError):
    def __init__(
        self,
        code: str,
        message: str,
        *,
        status_code: int,
        retryable: bool,
    ):
        super().__init__(message)
        self.code = code
        self.status_code = status_code
        self.retryable = retryable


def _service_error(
    name: str, status_code: int | None, retryable: bool, error: Exception
) -> ProviderServiceError:
    """Map a provider failure to a stable code that callers can act on."""
    if status_code in {401, 403}:
        return ProviderServiceError(
            f"{name}_access_denied",
            f"The {name} API key was rejected or lacks access. {error}",
            status_code=403,
            retryable=False,
        )
    if retryable:
        return ProviderServiceError(
            f"{name}_temporarily_unavailable",
            f"{name} is temporarily unavailable. {error}",
            status_code=503,
            retryable=True,
        )
    return ProviderServiceError(
        f"{name}_request_failed",
        str(error),
        status_code=status_code if status_code in {402, 503} else 422,
        retryable=False,
    )


VISUAL_SCORES = (
    "identity_score",
    "anchor_score",
    "continuity_score",
    "action_score",
    "camera_score",
    "overall_score",
)


class LLMPlanner:
    """Planner and critic for any OpenAI-compatible LLM.

    The critic sends frames. If the model rejects images, it reviews only the
    dialogue and pacing, and leaves the visual scores empty.
    """

    def __init__(self, *, llm: LLMClient, planner_model: str):
        self.llm = llm
        self.planner_model = planner_model

    def _structured(
        self, *, content: Any, schema_name: str, schema: dict[str, Any], validate: Any
    ) -> StructuredResult:
        try:
            reply = self.llm.complete_json(
                model=self.planner_model,
                messages=[{"role": "user", "content": content}],
                schema=schema,
                schema_name=schema_name,
                validate=validate,
            )
        except LLMError as error:
            raise _service_error(
                "llm", error.status_code, error.retryable, error
            ) from error
        return StructuredResult(
            value=reply.value,
            request_id=reply.request_id,
            usage=reply.usage,
            model=reply.model,
        )

    def normalize(self, prompt: str) -> StructuredResult:
        def validate(value: dict[str, Any]) -> dict[str, Any]:
            NormalizedProjectPlan.model_validate(value)
            return value

        return self._structured(
            content=prompt,
            schema_name="normalized_project_plan",
            schema=NormalizedProjectPlan.model_json_schema(),
            validate=validate,
        )

    def critique(self, bundle: dict[str, Any]) -> StructuredResult:
        evidence = dict(bundle)
        frame_urls = list(evidence.pop("frame_data_urls", []))
        anchor_urls = list(evidence.pop("anchor_data_urls", []))
        engagement_rules = (
            "EVIDENCE.engagement, when present, is TRIBE's predicted brain response "
            "per second. It is uncalibrated: use it only to find weak moments within "
            "this clip, and never report it as a critical issue."
        )
        evidence_text = f"EVIDENCE:\n{json.dumps(evidence, ensure_ascii=False)}"
        images = [
            {"type": "image_url", "image_url": {"url": url, "detail": "high"}}
            for url in [*anchor_urls, *frame_urls]
        ]
        if images:
            prompt = (
                "Review this generated scene against its approved anchors and shot "
                "specification. Return a strict critic report. Scores run from 0 to "
                "1. A pass requires no critical issue and high identity, anchor, "
                "continuity, action, camera, and dialogue fidelity. Timestamp every "
                "issue and provide an additive retry prompt. "
                f"{engagement_rules}\n\n{evidence_text}"
            )
            try:
                return self._critic_report(
                    content=[{"type": "text", "text": prompt}, *images], visual=True
                )
            except ProviderServiceError as error:
                # complete_json wraps the last provider error in its own.
                rejection = getattr(error.__cause__, "__cause__", None)
                if getattr(rejection, "status_code", None) not in {400, 422}:
                    raise
                LOGGER.warning("The LLM rejected the critic's images: %s", rejection)
        return self._critic_report(
            content=(
                "You cannot see this generated scene. Review only its dialogue "
                "(transcript against expected_dialogue; null score when no dialogue "
                "is expected or no transcript is given) and its pacing. Do not "
                "report or guess any visual issue. Scores run from 0 to 1. Timestamp "
                "every issue and provide an additive retry prompt. "
                f"{engagement_rules}\n\n{evidence_text}"
            ),
            visual=False,
        )

    def _critic_report(self, *, content: Any, visual: bool) -> StructuredResult:
        schema = CriticReport.model_json_schema()
        # The workflow sets these fields, so the model must not.
        owned: dict[str, Any] = {
            "attempt": 1,
            "model": self.planner_model,
            "created_at": "pending",
            "engagement": None,
        }
        if not visual:
            owned.update(dict.fromkeys(VISUAL_SCORES))
        for field in owned:
            schema["properties"].pop(field, None)
            if field in schema.get("required", []):
                schema["required"].remove(field)

        def validate(value: dict[str, Any]) -> dict[str, Any]:
            value = {key: item for key, item in value.items() if key not in owned}
            if visual and any(value.get(field) is None for field in VISUAL_SCORES):
                raise ValueError("The critic left out a visual score.")
            CriticReport.model_validate({**value, **owned})
            if not visual:
                value.update(dict.fromkeys(VISUAL_SCORES))
            return value

        return self._structured(
            content=content,
            schema_name="video_critic_report",
            schema=schema,
            validate=validate,
        )


class ElevenLabsProvider:
    """Boundary images and transcription."""

    def __init__(
        self,
        *,
        api_key: str,
        image_model: str,
        transcription_model: str,
        flows: ElevenLabsFlows | None = None,
        transport: httpx.BaseTransport | None = None,
    ):
        self.api_key = api_key
        self.image_model = image_model
        self.transcription_model = transcription_model
        self.flows = flows or ElevenLabsFlows(api_key, transport=transport)
        self.transport = transport

    def generate(self, *, prompt: str, references: list[bytes]) -> GeneratedImage:
        try:
            image = self.flows.generate(
                "image",
                image_request(
                    model=self.image_model,
                    prompt=prompt,
                    references=[(value, "image/png") for value in references],
                ),
                timeout_seconds=280,
            )
            # Assets are stored as PNG whatever type the model returns.
            value, _ = sanitize_reference_image(
                image.content, max_bytes=100 * 1024 * 1024
            )
        except ElevenLabsError as error:
            raise _service_error(
                "elevenlabs", error.status_code, error.retryable, error
            ) from error
        except MediaValidationError as error:
            raise _service_error("elevenlabs", None, False, error) from error
        return GeneratedImage(
            value=value,
            request_id=image.generation_id,
            usage=None,
            model=image.model,
        )

    def transcribe(self, audio_path: str) -> str:
        try:
            with (
                open(audio_path, "rb") as handle,
                httpx.Client(timeout=300, transport=self.transport) as client,
            ):
                response = client.post(
                    f"{DEFAULT_BASE_URL}/v1/speech-to-text",
                    headers={"xi-api-key": self.api_key},
                    data={"model_id": self.transcription_model},
                    files={"file": (Path(audio_path).name, handle, "audio/wav")},
                )
            response.raise_for_status()
        except httpx.HTTPStatusError as error:
            status = error.response.status_code
            raise _service_error(
                "elevenlabs", status, status == 429 or status >= 500, error
            ) from error
        except httpx.TransportError as error:
            raise _service_error("elevenlabs", None, True, error) from error
        return str(response.json().get("text") or "")


class ElevenLabsVideoProvider:
    """Anchor-controlled video generation."""

    provider_name = "elevenlabs"

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        resolution: str = "1080p",
        timeout_seconds: int = 1800,
        flows: ElevenLabsFlows | None = None,
    ):
        self.model = model
        self.resolution = resolution
        self.timeout_seconds = timeout_seconds
        self.flows = flows or ElevenLabsFlows(api_key)

    def generate(
        self,
        *,
        prompt: str,
        negative_prompt: str,
        start_image: bytes,
        end_image: bytes | None,
        character_images: list[bytes],
        duration_seconds: int,
        seed: int,
    ) -> GeneratedVideo:
        try:
            body = video_request(
                model=self.model,
                prompt=prompt,
                duration_seconds=duration_seconds,
                negative_prompt=negative_prompt,
                resolution=self.resolution,
                start_frame=(start_image, "image/png"),
                end_frame=(end_image, "image/png") if end_image else None,
                seed=seed,
            )
            video = self.flows.generate(
                "video", body, timeout_seconds=self.timeout_seconds
            )
        except ElevenLabsError as error:
            raise _service_error(
                "elevenlabs", error.status_code, error.retryable, error
            ) from error
        except ValueError as error:
            raise _service_error("elevenlabs", None, False, error) from error
        return GeneratedVideo(
            value=video.content,
            request_id=video.generation_id,
            model=video.model,
            metadata={
                "duration_seconds": duration_seconds,
                "requested_resolution": body["resolution"],
                "requested_seed": seed,
                "seed_applied": "seed" in body,
                "end_frame_applied": end_image is not None,
                # Frames and reference images cannot be combined; the approved
                # frames already carry each character's identity.
                "ignored_character_reference_count": len(character_images),
            },
        )


class DeterministicPlanner:
    """Test/local planner that returns supplied plans and configurable reports."""

    def __init__(
        self,
        *,
        normalized: dict[str, Any] | None = None,
        reports: list[dict[str, Any]] | None = None,
    ):
        self.normalized = normalized
        self.reports = reports or []
        self.critique_calls = 0

    def normalize(self, prompt: str) -> dict[str, Any]:
        if self.normalized is None:
            raise RuntimeError("No deterministic normalized plan configured")
        return self.normalized

    def critique(self, bundle: dict[str, Any]) -> dict[str, Any]:
        if not self.reports:
            raise RuntimeError("No deterministic critic report configured")
        index = min(self.critique_calls, len(self.reports) - 1)
        self.critique_calls += 1
        return self.reports[index]


class StaticImageGenerator:
    def __init__(self, value: bytes):
        self.value = value
        self.calls: list[dict[str, Any]] = []

    def generate(
        self, *, prompt: str, references: list[bytes]
    ) -> GeneratedImage:
        self.calls.append({"prompt": prompt, "references": len(references)})
        return GeneratedImage(
            value=self.value,
            request_id="local-image",
            usage=None,
            model="static-image",
        )


class StaticVideoGenerator:
    provider_name = "elevenlabs"

    def __init__(self, value: bytes):
        self.value = value
        self.calls: list[dict[str, Any]] = []

    def generate(self, **kwargs: Any) -> GeneratedVideo:
        self.calls.append(kwargs)
        return GeneratedVideo(
            value=self.value,
            request_id="local-video",
            model="static-video",
        )
