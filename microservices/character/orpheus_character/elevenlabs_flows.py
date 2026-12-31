"""ElevenLabs image and video generation (the /v1/flows API).

Generation is asynchronous: create a job, poll it, then download a signed URL.
This file is copied verbatim into every service that generates media, because the
services are deployed separately. Change all copies together
(microservices/tests/test_shared_copies.py checks that they match).
"""

from __future__ import annotations

import base64
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import httpx

DEFAULT_BASE_URL = "https://api.elevenlabs.io"
DEFAULT_IMAGE_MODEL = "gemini-3-pro-image"
DEFAULT_VIDEO_MODEL = "veo-3.1-fast-generate-001"
# ElevenLabs asks clients not to poll faster than this.
IMAGE_POLL_SECONDS = 2.0
VIDEO_POLL_SECONDS = 10.0

Reference = tuple[bytes, str]  # (content, mime type)


class ElevenLabsError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        code: str = "elevenlabs_error",
        status_code: int | None = None,
        retryable: bool = False,
    ):
        super().__init__(message)
        self.code = code
        self.status_code = status_code
        self.retryable = retryable


@dataclass(frozen=True)
class GeneratedMedia:
    content: bytes
    mime_type: str
    generation_id: str
    model: str


def _inline(reference: Reference) -> dict[str, str]:
    content, mime_type = reference
    return {
        "type": "inline_base64",
        "content_base64": base64.b64encode(content).decode("ascii"),
        "mime_type": mime_type.split(";")[0].strip() or "image/png",
    }


def video_durations(model: str) -> tuple[int, ...]:
    """Clip lengths (seconds, longest first) the model can generate."""
    if model.startswith("veo-"):
        return (8, 6, 4)
    if model.startswith("bytedance-seedance-v2.5"):
        return tuple(range(30, 3, -1))
    if model.startswith("bytedance-seedance-"):
        return tuple(range(15, 3, -1))
    raise ValueError(
        f"Unsupported ElevenLabs video model {model!r}. Use a veo-* or "
        "bytedance-seedance-* model."
    )


def image_request(
    *,
    model: str,
    prompt: str,
    aspect_ratio: str = "16:9",
    resolution: str = "2K",
    references: Sequence[Reference] = (),
) -> dict[str, Any]:
    """Build a request body. ElevenLabs rejects fields a model does not know."""
    body: dict[str, Any] = {"model_id": model, "prompt": prompt}
    max_references = 10
    if model.startswith("bytedance-seedream-"):
        aspect_ratio = {"3:2": "4:3", "2:3": "3:4"}.get(aspect_ratio, aspect_ratio)
        allowed = ("2K", "3K") if model.endswith("-lite") else ("1K", "2K")
        body["resolution"] = resolution if resolution in allowed else "2K"
    elif model in {"gpt-image-1", "gpt-image-1.5"}:
        max_references = 5
        aspect_ratio = {"16:9": "3:2", "9:16": "2:3"}.get(aspect_ratio, aspect_ratio)
    elif model == "gemini-2.5-flash-image":
        max_references = 5
    elif model != "gemini-3.1-flash-lite-image":
        body["resolution"] = resolution
    if len(references) > max_references:
        raise ValueError(f"{model} accepts at most {max_references} reference images.")
    body["aspect_ratio"] = aspect_ratio
    if references:
        body["images"] = [_inline(item) for item in references]
    return body


def video_request(
    *,
    model: str,
    prompt: str,
    duration_seconds: int,
    negative_prompt: str = "",
    aspect_ratio: str = "16:9",
    resolution: str = "1080p",
    start_frame: Reference | None = None,
    end_frame: Reference | None = None,
    references: Sequence[Reference] = (),
    seed: int | None = None,
    generate_audio: bool = True,
) -> dict[str, Any]:
    """Build a request body, honouring each model family's constraints."""
    if duration_seconds not in video_durations(model):
        raise ValueError(f"{model} cannot generate a {duration_seconds}-second clip.")
    body: dict[str, Any] = {
        "model_id": model,
        "prompt": prompt,
        "duration_secs": duration_seconds,
        "aspect_ratio": aspect_ratio,
        "resolution": resolution,
        "generate_audio": generate_audio,
    }
    negative_prompt = negative_prompt.strip()
    if model.startswith("veo-"):
        body["resolution"] = {"4k": "4K", "480p": "720p"}.get(
            resolution.lower(), resolution
        )
        if negative_prompt:
            body["negative_prompt"] = negative_prompt
        if seed is not None:
            body["seed"] = seed
    else:
        if negative_prompt:
            body["prompt"] = f"{prompt}\n\nAvoid: {negative_prompt}"
        if model.endswith(("-fast", "-mini")) and resolution != "480p":
            body["resolution"] = "720p"
        else:
            body["resolution"] = resolution.lower()
        if seed is not None and not model.startswith("bytedance-seedance-v2.5"):
            body["seed"] = seed

    # Frames and reference images are mutually exclusive on every model.
    if start_frame or end_frame:
        if start_frame:
            body["start_frame"] = _inline(start_frame)
        if end_frame:
            body["end_frame"] = _inline(end_frame)
        if model.startswith("bytedance-seedance-v2.5"):
            body["aspect_ratio"] = "auto"
    elif references and model.startswith("veo-"):
        if duration_seconds == 8:  # Veo only takes references at 8 seconds.
            body["images"] = [
                {"image": _inline(item), "role": "subject"} for item in references[:3]
            ]
    elif references:
        body["images"] = [_inline(item) for item in references[:9]]
    return body


class ElevenLabsFlows:
    def __init__(
        self,
        api_key: str,
        *,
        base_url: str = DEFAULT_BASE_URL,
        transport: httpx.BaseTransport | None = None,
        sleeper: Callable[[float], None] = time.sleep,
    ):
        if not api_key.strip():
            raise ElevenLabsError(
                "ELEVENLABS_API_KEY is not configured.",
                code="elevenlabs_not_configured",
                status_code=503,
            )
        self._headers = {"xi-api-key": api_key.strip(), "Accept": "application/json"}
        self._base_url = base_url.rstrip("/")
        self._transport = transport
        self._sleep = sleeper

    def _call(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        try:
            with httpx.Client(
                base_url=self._base_url, timeout=120, transport=self._transport
            ) as client:
                response = client.request(method, path, headers=self._headers, **kwargs)
        except httpx.TransportError as error:
            raise ElevenLabsError(
                "ElevenLabs could not be reached.",
                code="elevenlabs_unreachable",
                retryable=True,
            ) from error
        if response.status_code >= 400:
            raise _response_error(response)
        return response.json()

    def create(self, kind: str, body: dict[str, Any]) -> str:
        """Start a generation. Never retried here: a repeat could be billed twice."""
        generation_id = str(
            self._call("POST", f"/v1/flows/{kind}", json=body).get("id") or ""
        )
        if not generation_id:
            raise ElevenLabsError("ElevenLabs returned no generation ID.")
        return generation_id

    def get(self, kind: str, generation_id: str) -> dict[str, Any]:
        return self._call("GET", f"/v1/flows/{kind}/{generation_id}")

    def wait(
        self, kind: str, generation_id: str, *, timeout_seconds: float
    ) -> dict[str, Any]:
        interval = IMAGE_POLL_SECONDS if kind == "image" else VIDEO_POLL_SECONDS
        deadline = time.monotonic() + timeout_seconds
        while True:
            try:
                state = self.get(kind, generation_id)
            except ElevenLabsError as error:
                # The generation is still running; a failed poll must not lose it.
                if not error.retryable:
                    raise
                state = {}
            if state.get("status") == "completed":
                return state
            if state.get("status") == "failed":
                raise generation_error(state)
            if time.monotonic() >= deadline:
                raise ElevenLabsError(
                    f"ElevenLabs {kind} generation {generation_id} timed out.",
                    code="elevenlabs_timeout",
                    status_code=504,
                    retryable=True,
                )
            self._sleep(interval)

    def download(self, state: dict[str, Any]) -> tuple[bytes, str]:
        # The signed URL is on another host, so the API key is not sent.
        try:
            with httpx.Client(
                timeout=300, follow_redirects=True, transport=self._transport
            ) as client:
                response = client.get(str(state["content_url"]))
                response.raise_for_status()
        except httpx.HTTPError as error:
            raise ElevenLabsError(
                "The generated media could not be downloaded.",
                code="elevenlabs_download_failed",
                retryable=True,
            ) from error
        if not response.content:
            raise ElevenLabsError("ElevenLabs returned an empty file.")
        return response.content, str(
            state.get("content_mime_type")
            or response.headers.get("content-type")
            or "application/octet-stream"
        )

    def generate(
        self, kind: str, body: dict[str, Any], *, timeout_seconds: float
    ) -> GeneratedMedia:
        generation_id = self.create(kind, body)
        state = self.wait(kind, generation_id, timeout_seconds=timeout_seconds)
        content, mime_type = self.download(state)
        return GeneratedMedia(
            content=content,
            mime_type=mime_type,
            generation_id=generation_id,
            model=str(body["model_id"]),
        )


def generation_error(state: dict[str, Any]) -> ElevenLabsError:
    reason = str(state.get("failure_reason") or "unknown")
    return ElevenLabsError(
        str(state.get("error_message") or "ElevenLabs generation failed."),
        code=f"elevenlabs_{reason}",
        status_code=422,
        retryable=reason in {"timeout", "model_error", "internal_error"},
    )


def _response_error(response: httpx.Response) -> ElevenLabsError:
    try:
        detail = response.json().get("detail")
    except (ValueError, AttributeError):
        detail = None
    code = "elevenlabs_error"
    message = f"ElevenLabs returned HTTP {response.status_code}."
    if isinstance(detail, dict):
        code = f"elevenlabs_{detail.get('status') or detail.get('code') or 'error'}"
        message = str(detail.get("message") or message)
    elif detail:
        message = f"{message} {str(detail)[:500]}"
    return ElevenLabsError(
        message,
        code=code,
        status_code=response.status_code,
        retryable=response.status_code == 429 or response.status_code >= 500,
    )
