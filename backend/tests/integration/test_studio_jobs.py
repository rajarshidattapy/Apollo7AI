"""The studio's character lock and video job on ElevenLabs. Needs Postgres, ffmpeg."""

import json
import os
import subprocess
import time
from base64 import b64decode
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any
from uuid import uuid4

import app.services.studio_video_service as video_module
import httpx
import pytest
from app.config import settings
from app.core.security import get_current_user_id
from app.main import app
from app.services.studio_character_service import studio_character_service
from app.services.studio_video_service import studio_video_service
from fastapi.testclient import TestClient

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.getenv("RUN_DATABASE_INTEGRATION") != "1",
        reason="Set RUN_DATABASE_INTEGRATION=1 to run against Postgres.",
    ),
]

PNG = b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk"
    "+A8AAQUBAScY42YAAAAASUVORK5CYII="
)


class FakeElevenLabs:
    def __init__(self, video: bytes) -> None:
        self.video = video
        self.bodies: dict[str, dict[str, Any]] = {}
        self.kinds: dict[str, str] = {}
        self.hold = False
        self.busy = 0
        self.fails: Callable[[str, dict[str, Any]], bool] = lambda kind, body: False

    def created(self, kind: str) -> list[dict[str, Any]]:
        return [self.bodies[key] for key, value in self.kinds.items() if value == kind]

    def __call__(self, request: httpx.Request) -> httpx.Response:
        parts = request.url.path.strip("/").split("/")
        if request.url.host == "files.test":
            kind = self.kinds[parts[0]]
            return httpx.Response(200, content=PNG if kind == "image" else self.video)
        kind = parts[2]
        if request.method == "POST":
            if self.busy:
                self.busy -= 1
                return httpx.Response(429, json={"detail": "busy"})
            key = f"{kind}-{len(self.kinds) + 1}"
            self.kinds[key] = kind
            self.bodies[key] = json.loads(request.content)
            return httpx.Response(200, json={"id": key})
        if self.hold:
            return httpx.Response(200, json={"status": "processing"})
        if self.fails(kind, self.bodies[parts[3]]):
            return httpx.Response(
                200,
                json={
                    "status": "failed",
                    "failure_reason": "content_policy",
                    "error_message": "Blocked by the content policy.",
                },
            )
        return httpx.Response(
            200,
            json={
                "status": "completed",
                "content_url": f"https://files.test/{parts[3]}",
                "content_mime_type": "image/png" if kind == "image" else "video/mp4",
            },
        )


@pytest.fixture(scope="module")
def clip(tmp_path_factory: pytest.TempPathFactory) -> bytes:
    path = tmp_path_factory.mktemp("clip") / "clip.mp4"
    subprocess.run(
        ["ffmpeg", "-f", "lavfi", "-i", "color=c=red:s=64x64:d=1", "-pix_fmt"]
        + ["yuv420p", path.as_posix()],
        check=True,
        capture_output=True,
    )
    return path.read_bytes()


@pytest.fixture
def provider(
    clip: bytes, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> FakeElevenLabs:
    fake = FakeElevenLabs(clip)
    monkeypatch.setattr(settings, "cinematic_media_mode", "elevenlabs")
    monkeypatch.setattr(settings, "elevenlabs_api_key", "key")
    monkeypatch.setattr(settings, "object_storage_local_path", str(tmp_path))
    monkeypatch.setattr(settings, "facefusion_url", None)
    monkeypatch.setattr(video_module, "can_review", lambda _: False)
    for service in (studio_character_service, studio_video_service):
        monkeypatch.setattr(service, "flows_transport", httpx.MockTransport(fake))
        monkeypatch.setattr(service, "poll_seconds", {"image": 0.01, "video": 0.01})
        monkeypatch.setattr(service, "busy_seconds", 0.01)
    return fake


@pytest.fixture
def client(provider: FakeElevenLabs) -> Iterator[TestClient]:
    owner = f"user_{uuid4().hex}"
    app.dependency_overrides[get_current_user_id] = lambda: owner
    try:
        with TestClient(app) as test_client:
            yield test_client
            from app.core.database import engine

            assert test_client.portal is not None
            test_client.portal.call(engine.dispose)
    finally:
        app.dependency_overrides.clear()


def ok(response: httpx.Response) -> Any:
    assert response.status_code < 300, response.text
    return response.json()


def wait(client: TestClient, url: str, *statuses: str) -> Any:
    deadline = time.monotonic() + 20
    while True:
        payload = ok(client.get(url))
        if payload["status"] in statuses:
            return payload
        assert time.monotonic() < deadline, payload
        time.sleep(0.05)


def start_character(client: TestClient, project_id: str, key: str = "k") -> Any:
    return client.post(
        "/v1/character-jobs",
        data={"project_id": project_id},
        files={"image": ("face.png", PNG, "image/png")},
        headers={"Idempotency-Key": key},
    )


def new_project(client: TestClient) -> str:
    body = {"title": "Beacon", "content_type": "short_film"}
    return str(ok(client.post("/v1/projects", json=body))["id"])


def locked_character(client: TestClient) -> tuple[str, str]:
    project_id = new_project(client)
    job_id = ok(start_character(client, project_id))["job_id"]
    wait(client, f"/v1/character-jobs/{job_id}", "completed")
    ok(
        client.post(
            f"/v1/projects/{project_id}/characters/lock",
            json={"job_id": job_id, "name": "Mara", "role": "lead"},
        )
    )
    return project_id, job_id


def plan(project_id: str, job_id: str, scenes: int = 2) -> dict[str, Any]:
    return {
        "project": {
            "project_id": project_id,
            "title": "Beacon",
            "scene_prompts": [
                {
                    "scene_id": "../bad" if index == 1 else f"scene_{index}",
                    "title": f"Scene {index}",
                    "duration_seconds": 6,
                    "characters_present": ["mara"],
                    "video_prompt": f"Mara climbs flight {index}.",
                }
                for index in range(1, scenes + 1)
            ],
        },
        "character_bindings": [
            {"character_id": "char_1", "name": "Mara", "character_job_id": job_id}
        ],
    }


def test_character_lock_and_film(client: TestClient, provider: FakeElevenLabs) -> None:
    provider.busy = 2
    project_id, character = locked_character(client)
    status = ok(client.get(f"/v1/character-jobs/{character}"))
    assert status["ingested"] is True
    assert set(status["assets"]) == {"source", "normalized", "angle_grid"}
    for asset in status["assets"].values():
        assert client.get(asset["files_api_url"]).content == PNG
    plate, sheet = provider.created("image")
    assert (plate["aspect_ratio"], len(plate["images"])) == ("2:3", 1)
    assert (sheet["aspect_ratio"], len(sheet["images"])) == ("16:9", 2)

    # The same key is the same job, so nothing is billed again.
    assert ok(start_character(client, project_id))["job_id"] == character
    assert len(provider.created("image")) == 2

    accepted = ok(client.post("/v1/video-jobs", json=plan(project_id, character)))
    url = accepted["status_url"]
    job = wait(client, url, "completed")
    assert job["progress"]["percent"] == 100
    assert [scene["scene_id"] for scene in job["scenes"]] == ["shot-1", "scene_2"]
    assert len(provider.created("image")) == 4
    clips = provider.created("video")
    assert len(clips) == 2 and all("start_frame" in clip for clip in clips)
    film = job["assets"][job["final_video_asset_id"]]["versions"][0]
    assert "storage_key" not in film
    assert len(client.get(film["content_url"]).content) > len(provider.video)

    response = client.get(url)
    etag = response.headers["ETag"]
    assert client.get(url, headers={"If-None-Match": etag}).status_code == 304

    # A retake keeps the keyframe and the other scene, and joins a new film.
    ok(client.post(f"{url}/scenes/scene_2/video/retry", json={"instruction": "Slower"}))
    job = wait(client, url, "completed")
    assert job["assets"]["scene_video_scene_2"]["current_version"] == 2
    assert job["assets"]["project_video"]["current_version"] == 2
    assert len(provider.created("image")) == 4
    assert len(provider.created("video")) == 3
    assert "Slower" in provider.created("video")[-1]["prompt"]


def test_failed_scene_resumes_without_paying_twice(
    client: TestClient, provider: FakeElevenLabs
) -> None:
    project_id, character = locked_character(client)
    provider.fails = lambda kind, body: kind == "video" and "flight 2" in body["prompt"]
    url = ok(client.post("/v1/video-jobs", json=plan(project_id, character)))[
        "status_url"
    ]
    job = wait(client, url, "needs_attention")
    assert "content policy" in job["error"]["message"]
    assert [scene["status"] for scene in job["scenes"]] == ["completed", "failed"]
    provider.fails = lambda kind, body: False
    ok(client.post(f"{url}/resume"))
    wait(client, url, "completed")
    # Both keyframes and the first clip are reused; only the failed clip is new.
    assert len(provider.created("image")) == 4
    assert len(provider.created("video")) == 3


def test_interrupted_job_continues_the_same_generation(
    client: TestClient, provider: FakeElevenLabs
) -> None:
    project_id = new_project(client)
    provider.hold = True
    job_id = ok(start_character(client, project_id))["job_id"]
    deadline = time.monotonic() + 10
    while not provider.kinds and time.monotonic() < deadline:
        time.sleep(0.02)
    time.sleep(0.2)
    assert client.portal is not None
    task = studio_character_service._tasks[job_id]
    client.portal.call(task.cancel)
    provider.hold = False
    wait(client, f"/v1/character-jobs/{job_id}", "completed")
    assert len(provider.created("image")) == 2


def test_cancel_then_resume(client: TestClient, provider: FakeElevenLabs) -> None:
    project_id, character = locked_character(client)
    provider.hold = True
    url = ok(client.post("/v1/video-jobs", json=plan(project_id, character)))[
        "status_url"
    ]
    deadline = time.monotonic() + 10
    while len(provider.kinds) < 4 and time.monotonic() < deadline:
        time.sleep(0.02)
    assert ok(client.post(f"{url}/cancel"))["status"] == "cancelled"
    time.sleep(0.3)
    provider.hold = False
    assert ok(client.get(url))["status"] == "cancelled"
    ok(client.post(f"{url}/resume"))
    wait(client, url, "completed")
    assert len(provider.created("image")) == 4


def test_rejected_take_is_generated_once_more(
    client: TestClient, provider: FakeElevenLabs, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def reject(*_: Any, **__: Any) -> dict[str, Any]:
        return {"passed": False, "retry_prompt": "Hold the lamp higher."}

    monkeypatch.setattr(video_module, "can_review", lambda _: True)
    monkeypatch.setattr(video_module, "review_clip", reject)
    project_id, character = locked_character(client)
    url = ok(client.post("/v1/video-jobs", json=plan(project_id, character, 1)))[
        "status_url"
    ]
    wait(client, url, "completed")
    first, second = provider.created("video")
    assert "Hold the lamp higher." in second["prompt"]
    assert "Hold the lamp higher." not in first["prompt"]


def test_refusals(
    client: TestClient, provider: FakeElevenLabs, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_id, character = locked_character(client)
    provider.fails = lambda *_: True
    failed = ok(start_character(client, project_id, "other"))["job_id"]
    status = wait(client, f"/v1/character-jobs/{failed}", "failed")
    assert status["error"]["message"] == "Blocked by the content policy."
    lock = {"job_id": failed, "name": "Ada", "role": "lead"}
    url = f"/v1/projects/{project_id}/characters/lock"
    assert client.post(url, json=lock).status_code == 409
    assert client.post("/v1/video-jobs", json=plan(project_id, failed)).json()["error"][
        "code"
    ] == ("CHARACTER_NOT_READY")

    # Another user can neither see the job nor use its character.
    owner = app.dependency_overrides[get_current_user_id]
    app.dependency_overrides[get_current_user_id] = lambda: "someone-else"
    other_project = new_project(client)
    assert client.get(f"/v1/character-jobs/{character}").status_code == 404
    stolen = client.post("/v1/video-jobs", json=plan(other_project, character))
    assert stolen.status_code == 409
    app.dependency_overrides[get_current_user_id] = owner

    monkeypatch.setattr(settings, "elevenlabs_api_key", None)
    response = start_character(client, project_id, "no-key")
    assert response.status_code == 503
    assert "ELEVENLABS_API_KEY" in response.json()["error"]["message"]
