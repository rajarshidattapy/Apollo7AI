import asyncio
import json
from typing import Any

import httpx
import openai
import pytest

from app.config import Settings
from app.integrations.media_service import cinematic_video_service, clip_critic
from app.integrations.media_service.cinematic_video_service import (
    CinematicVideoServiceClient,
)

WEAK = {
    "timeline": [
        {"second": index, "activation": value}
        for index, value in enumerate((0.1, 0.01, 0.1, 0.1))
    ]
}
STEADY = {"timeline": [{"second": index, "activation": 0.1} for index in range(4)]}
SCORES = {
    "identity_score": 0.9,
    "continuity_score": 0.9,
    "action_score": 0.9,
    "camera_score": 0.9,
    "overall_score": 0.9,
}


def settings(**values: Any) -> Settings:
    return Settings(
        _env_file=None,
        database_url="postgresql+asyncpg://unused",
        elevenlabs_api_key="eleven-key",
        openai_api_key="llm-key",
        openai_model="test-model",
        tribe_url="https://tribe.example",
        tribe_token="tribe-token",
        **values,
    )


@pytest.fixture(autouse=True)
def critics(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    state: dict[str, Any] = {"prediction": STEADY, "reviews": [], "images": []}

    async def structured(*, output_model: Any, images: Any = (), **_: Any) -> Any:
        state["images"].append(list(images))
        if images and state.get("text_only"):
            raise openai.BadRequestError(
                "Image input is not supported",
                response=httpx.Response(400, request=httpx.Request("POST", "http://x")),
                body=None,
            )
        if output_model is clip_critic.PacingReview:
            return output_model(retry_prompt="Make her turn sooner."), None
        return output_model(**state["reviews"].pop(0)), None

    monkeypatch.setattr(clip_critic, "complete_structured", structured)
    monkeypatch.setattr(clip_critic, "sample_frames", lambda _: ["data:frame"])
    monkeypatch.setattr(clip_critic, "_text_only_models", set())
    monkeypatch.setattr(
        clip_critic.TribeClient, "predict", lambda *_: state["prediction"]
    )
    return state


async def review(**values: Any) -> dict[str, Any]:
    return await clip_critic.review_clip(
        b"clip", prompt="A shot.", keyframe=b"png", settings=settings(**values)
    )


@pytest.mark.asyncio
async def test_both_critics_must_accept_the_clip(critics: dict[str, Any]) -> None:
    critics["reviews"] = [{**SCORES, "issues": [], "retry_prompt": ""}]
    report = await review()
    assert report["passed"] is True
    assert report["visuals_reviewed"] is True
    assert len(critics["images"][0]) == 2  # The keyframe, then the sampled frame.

    critics["reviews"] = [
        {**SCORES, "identity_score": 0.5, "issues": ["Face"], "retry_prompt": "Fix"}
    ]
    report = await review()
    assert report["passed"] is False
    assert report["retry_prompt"] == "Fix"

    critics["prediction"] = WEAK
    critics["reviews"] = [{**SCORES, "issues": [], "retry_prompt": ""}]
    report = await review()
    assert report["passed"] is False
    assert "dips" in report["retry_prompt"]


@pytest.mark.asyncio
async def test_a_text_only_model_reports_no_visual_scores(
    critics: dict[str, Any],
) -> None:
    critics["text_only"] = True
    critics["prediction"] = WEAK
    report = await review()
    assert report["visuals_reviewed"] is False
    assert "identity_score" not in report
    assert report["retry_prompt"] == "Make her turn sooner."
    await review()
    # The second review does not send images that the model has already rejected.
    assert [bool(images) for images in critics["images"]] == [True, False, False]


class FakeFlows:
    def __init__(self) -> None:
        self.bodies: list[dict[str, Any]] = []
        self.failed: set[str] = set()

    def handler(self, request: httpx.Request) -> httpx.Response:
        if request.url.host == "signed.example":
            return httpx.Response(200, content=b"clip")
        if request.method == "POST":
            self.bodies.append(json.loads(request.content))
            return httpx.Response(200, json={"id": f"video_{len(self.bodies)}"})
        video_id = request.url.path.rsplit("/", 1)[-1]
        return httpx.Response(
            200,
            json={
                "id": video_id,
                "status": "failed" if video_id in self.failed else "completed",
                "content_url": f"https://signed.example/{video_id}",
                "content_mime_type": "video/mp4",
            },
        )


async def run_job(
    flows: FakeFlows, monkeypatch: pytest.MonkeyPatch, reports: list[dict[str, Any]]
) -> tuple[dict[str, Any], list[str]]:
    remaining = list(reports)

    async def fake_review(*_: Any, **__: Any) -> dict[str, Any]:
        return remaining.pop(0)

    monkeypatch.setattr(cinematic_video_service, "review_clip", fake_review)
    client = CinematicVideoServiceClient(
        settings(), flows_transport=httpx.MockTransport(flows.handler)
    )
    videos = [
        await client._start_clip(
            client._flows(),
            {
                "scene_id": "shot_001",
                "sequence_number": 1,
                "segment_index": 1,
                "seconds": 4,
                "prompt": "A shot.",
                "negative_prompt": "",
                "keyframe": None,
            },
        )
    ]
    statuses: list[str] = []
    for _ in range(200):
        for item in videos:
            item["polled_at"] = 0
        state = await client.status("job", provider_videos=videos)
        # The state is stored as JSON between polls.
        videos = json.loads(json.dumps(state["provider_videos"]))
        if not statuses or statuses[-1] != state["status"]:
            statuses.append(state["status"])
        if state["status"] in {"completed", "failed"}:
            return state, statuses
        await asyncio.sleep(0.005)
    raise AssertionError(f"The job never finished: {statuses}")


@pytest.mark.asyncio
async def test_a_rejected_clip_is_regenerated_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    flows = FakeFlows()
    rejected = {"passed": False, "retry_prompt": "Hold the face.", "issues": ["Face"]}
    state, statuses = await run_job(flows, monkeypatch, [rejected, rejected])

    assert "critic_evaluating" in statuses
    assert len(flows.bodies) == 2  # A second rejection does not pay for a third.
    assert "Hold the face." in flows.bodies[1]["prompt"]
    scene = state["scenes"][0]
    assert [item["attempt"] for item in scene["video_attempts"]] == [1, 2]
    assert scene["completed_video_asset_id"] == "video_2"


@pytest.mark.asyncio
async def test_a_failed_retry_falls_back_to_the_first_clip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    flows = FakeFlows()
    flows.failed.add("video_2")
    state, _ = await run_job(
        flows, monkeypatch, [{"passed": False, "retry_prompt": "Again."}]
    )
    assert state["status"] == "completed"
    assert state["scenes"][0]["completed_video_asset_id"] == "video_1"
