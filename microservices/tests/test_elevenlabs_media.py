import json
from pathlib import Path

import httpx
import pytest

from app.services.elevenlabs_flows import (
    ElevenLabsError,
    ElevenLabsFlows,
    image_request,
    video_request,
)
from app.services.elevenlabs_media import ElevenLabsMediaClient
from app.services.scene_pipeline import compile_scene
from app.video_models import CompileSceneRequest
from tests.test_scene_pipeline import sample_request


class FakeElevenLabs:
    def __init__(self, *states: dict, mime_type: str = "video/mp4"):
        self.states = list(states)
        self.mime_type = mime_type
        self.bodies: list[dict] = []
        self.sleeps: list[float] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.host == "signed.example":
            assert "xi-api-key" not in request.headers
            return httpx.Response(200, content=b"media")
        assert request.headers["xi-api-key"] == "key"
        if request.method == "POST":
            self.bodies.append(json.loads(request.content))
            return httpx.Response(200, json={"id": "gen-1", "status": "pending"})
        if self.states:
            state = self.states.pop(0)
            return httpx.Response(state.pop("http", 200), json=state)
        return httpx.Response(
            200,
            json={
                "status": "completed",
                "content_url": "https://signed.example/file",
                "content_mime_type": self.mime_type,
            },
        )

    def flows(self) -> ElevenLabsFlows:
        return ElevenLabsFlows(
            "key", transport=httpx.MockTransport(self), sleeper=self.sleeps.append
        )


def test_compiled_shot_is_generated_with_its_frames(tmp_path: Path) -> None:
    payload = sample_request()
    shot = payload["scene"]["shots"][0]
    for name in ("start_frame", "end_frame"):
        path = tmp_path / f"{name}.png"
        path.write_bytes(name.encode())
        shot[name]["uri"] = str(path)
    compiled = compile_scene(CompileSceneRequest.model_validate(payload)).shots[0]
    api = FakeElevenLabs({"status": "generating"}, {"http": 503})

    output = ElevenLabsMediaClient(api.flows()).generate_video(
        compiled, tmp_path / "out" / "shot.mp4"
    )

    assert output.read_bytes() == b"media"
    body = api.bodies[0]
    assert body["model_id"] == "veo-3.1-fast-generate-001"
    assert body["duration_secs"] == 6
    assert body["start_frame"]["type"] == "inline_base64"
    assert "end_frame" in body and "images" not in body
    assert api.sleeps == [10.0, 10.0]  # A failed poll does not lose the video.
    assert len(api.bodies) == 1


def test_keyframe_path_matches_the_returned_image_type(tmp_path: Path) -> None:
    api = FakeElevenLabs(mime_type="image/jpeg")
    path = ElevenLabsMediaClient(api.flows()).generate_keyframe(
        prompt="p", references=[], output_path=tmp_path / "start.png"
    )
    assert path.name == "start.jpg"
    assert api.bodies[0]["aspect_ratio"] == "16:9"


def test_provider_failure_is_reported() -> None:
    api = FakeElevenLabs(
        {"status": "failed", "failure_reason": "moderation", "error_message": "Blocked"}
    )
    with pytest.raises(ElevenLabsError, match="Blocked") as error:
        api.flows().generate("video", {"model_id": "m"}, timeout_seconds=60)
    assert error.value.retryable is False


def test_requests_only_contain_fields_the_model_accepts() -> None:
    seedance = video_request(
        model="bytedance-seedance-v2.5",
        prompt="p",
        duration_seconds=12,
        negative_prompt="text",
        seed=1,
    )
    assert "negative_prompt" not in seedance and "seed" not in seedance
    assert seedance["prompt"].endswith("Avoid: text")
    veo = video_request(
        model="veo-3.1-generate-001",
        prompt="p",
        duration_seconds=8,
        references=[(b"a", "image/png")] * 5,
    )
    assert len(veo["images"]) == 3
    with pytest.raises(ValueError, match="5-second"):
        video_request(model="veo-3.1-generate-001", prompt="p", duration_seconds=5)
    with pytest.raises(ValueError, match="at most"):
        image_request(
            model="gemini-3-pro-image",
            prompt="p",
            references=[(b"a", "image/png")] * 11,
        )
