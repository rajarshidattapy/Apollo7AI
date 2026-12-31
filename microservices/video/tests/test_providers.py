from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from PIL import Image

from orpheus_video.elevenlabs_flows import ElevenLabsFlows
from orpheus_video.llm import LLMClient, strict_schema
from orpheus_video.providers import (
    ElevenLabsProvider,
    ElevenLabsVideoProvider,
    LLMPlanner,
    ProviderServiceError,
)

REPORT = {
    "passed": True,
    "identity_score": 0.9,
    "anchor_score": 0.9,
    "continuity_score": 0.9,
    "action_score": 0.9,
    "camera_score": 0.9,
    "dialogue_score": None,
    "overall_score": 0.9,
    "issues": [],
    "retry_prompt": None,
}


def assert_strict_objects(value: Any) -> None:
    if isinstance(value, dict):
        properties = value.get("properties")
        if isinstance(properties, dict):
            assert value["additionalProperties"] is False
            assert set(value["required"]) == set(properties)
        assert "default" not in value
        for child in value.values():
            assert_strict_objects(child)
    elif isinstance(value, list):
        for child in value:
            assert_strict_objects(child)


def test_strict_schema_requires_every_object_field() -> None:
    schema = {
        "type": "object",
        "properties": {
            "value": {"type": "string", "default": ""},
            "nested": {
                "type": "object",
                "properties": {"enabled": {"type": "boolean"}},
            },
        },
    }
    assert_strict_objects(strict_schema(schema))


def planner(handler) -> LLMPlanner:
    return LLMPlanner(
        llm=LLMClient(
            "any-key",
            base_url="https://llm.example/v1",
            transport=httpx.MockTransport(handler),
            sleeper=lambda _: None,
        ),
        planner_model="critic-model",
    )


def test_critic_schema_excludes_workflow_audit_fields_and_keeps_input() -> None:
    requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url == "https://llm.example/v1/chat/completions"
        requests.append(json.loads(request.content))
        return httpx.Response(
            200, json={"choices": [{"message": {"content": json.dumps(REPORT)}}]}
        )

    bundle = {
        "scene": {"scene_id": "scene_1"},
        "anchor_data_urls": ["data:image/png;base64,AA=="],
        "frame_data_urls": ["data:image/jpeg;base64,AA=="],
    }
    result = planner(handler).critique(bundle)
    assert result.value["passed"] is True
    assert "anchor_data_urls" in bundle
    assert "frame_data_urls" in bundle
    content = requests[0]["messages"][0]["content"]
    assert [item["type"] for item in content] == ["text", "image_url", "image_url"]
    schema = requests[0]["response_format"]["json_schema"]["schema"]
    assert "attempt" not in schema["properties"]
    assert "model" not in schema["properties"]
    assert "created_at" not in schema["properties"]
    assert_strict_objects(schema)


def test_critic_rejects_a_report_that_does_not_match_the_schema() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json={"choices": [{"message": {"content": '{"passed": true}'}}]}
        )

    with pytest.raises(ProviderServiceError) as error:
        planner(handler).critique({"frame_data_urls": ["data:image/jpeg;base64,AA=="]})
    assert error.value.code == "llm_request_failed"
    assert error.value.retryable is False


class FakeElevenLabs:
    def __init__(self, *, content: bytes = b"video", create_status: int = 200):
        self.content = content
        self.create_status = create_status
        self.body: dict[str, Any] = {}

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.host == "signed.example":
            return httpx.Response(200, content=self.content)
        if request.url.path == "/v1/speech-to-text":
            assert b"scribe_v2" in request.read()
            return httpx.Response(200, json={"text": "We made it."})
        if request.method == "POST":
            self.body = json.loads(request.content)
            return httpx.Response(
                self.create_status,
                json={"id": "gen-1", "detail": {"message": "provider detail"}},
            )
        return httpx.Response(
            200,
            json={
                "status": "completed",
                "content_url": "https://signed.example/gen-1",
                "content_mime_type": "video/mp4",
            },
        )

    def flows(self) -> ElevenLabsFlows:
        return ElevenLabsFlows(
            "key", transport=httpx.MockTransport(self), sleeper=lambda _: None
        )


def generate(api: FakeElevenLabs, **overrides: Any):
    return ElevenLabsVideoProvider(
        api_key="key", model="veo-3.1-fast-generate-001", flows=api.flows()
    ).generate(
        **{
            "prompt": "prompt",
            "negative_prompt": "negative",
            "start_image": b"start",
            "end_image": b"end",
            "character_images": [b"grid"],
            "duration_seconds": 6,
            "seed": 1234,
            **overrides,
        }
    )


def test_video_is_anchored_on_the_approved_frames() -> None:
    api = FakeElevenLabs()
    result = generate(api)

    assert result.value == b"video"
    assert result.request_id == "gen-1"
    assert {"start_frame", "end_frame", "seed"} <= set(api.body)
    assert "images" not in api.body
    assert result.metadata["ignored_character_reference_count"] == 1


@pytest.mark.parametrize(
    ("status", "code", "mapped", "retryable"),
    [
        (401, "elevenlabs_access_denied", 403, False),
        (402, "elevenlabs_request_failed", 402, False),
        (429, "elevenlabs_temporarily_unavailable", 503, True),
    ],
)
def test_video_failures_are_stable_provider_errors(
    status: int, code: str, mapped: int, retryable: bool
) -> None:
    with pytest.raises(ProviderServiceError, match="provider detail") as error:
        generate(FakeElevenLabs(create_status=status))
    assert error.value.code == code
    assert error.value.status_code == mapped
    assert error.value.retryable is retryable


def test_unsupported_duration_is_not_sent() -> None:
    api = FakeElevenLabs()
    with pytest.raises(ProviderServiceError, match="12-second"):
        generate(api, duration_seconds=12)
    assert api.body == {}


def test_images_are_returned_as_png_and_audio_is_transcribed(tmp_path: Path) -> None:
    jpeg = io.BytesIO()
    Image.new("RGB", (16, 9), "red").save(jpeg, format="JPEG")
    api = FakeElevenLabs(content=jpeg.getvalue())
    provider = ElevenLabsProvider(
        api_key="key",
        image_model="gemini-3-pro-image",
        transcription_model="scribe_v2",
        flows=api.flows(),
        transport=httpx.MockTransport(api),
    )

    image = provider.generate(prompt="A lighthouse", references=[b"grid"])
    assert image.value.startswith(b"\x89PNG")
    assert len(api.body["images"]) == 1

    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"RIFF")
    assert provider.transcribe(str(audio)) == "We made it."


def test_critic_reviews_without_images_when_the_model_rejects_them() -> None:
    requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        requests.append(body)
        if any(isinstance(item["content"], list) for item in body["messages"]):
            return httpx.Response(400, json={"error": "Image input not supported"})
        report = {
            "passed": True,
            "dialogue_score": 0.9,
            "issues": [],
            "retry_prompt": None,
        }
        return httpx.Response(
            200, json={"choices": [{"message": {"content": json.dumps(report)}}]}
        )

    result = planner(handler).critique(
        {"frame_data_urls": ["data:image/jpeg;base64,AA=="]}
    )
    assert result.value["dialogue_score"] == 0.9
    assert result.value["identity_score"] is None
    schema = requests[-1]["response_format"]["json_schema"]["schema"]
    assert "identity_score" not in schema["properties"]
    assert "engagement" not in schema["properties"]


def test_critic_must_score_visuals_when_it_can_see_them() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        report = {**REPORT, "identity_score": None}
        return httpx.Response(
            200, json={"choices": [{"message": {"content": json.dumps(report)}}]}
        )

    with pytest.raises(ProviderServiceError):
        planner(handler).critique({"frame_data_urls": ["data:image/jpeg;base64,AA=="]})
