from __future__ import annotations

import base64
import io
import json
import shutil
import subprocess
import wave
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from orpheus_audio.api import AudioRenderer, Settings, create_app

pytestmark = pytest.mark.skipif(
    not (shutil.which("ffmpeg") and shutil.which("ffprobe")),
    reason="ffmpeg and ffprobe are required",
)

SCRIPT = "[SCENE 1]\nThe light returned.\nMara: We made it."


@pytest.fixture
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("AUDIO_VOLUME_PATH", str(tmp_path))
    monkeypatch.setenv("SARVAM_SPEAKER_MAP_JSON", '{"Mara": "priya"}')
    monkeypatch.delenv("AUDIO_SERVICE_TOKEN", raising=False)

    def build(elevenlabs: str, sarvam: str) -> Settings:
        monkeypatch.setenv("ELEVENLABS_API_KEY", elevenlabs)
        monkeypatch.setenv("SARVAM_API_KEY", sarvam)
        return Settings.from_env()

    return build


def wav() -> bytes:
    output = io.BytesIO()
    with wave.open(output, "wb") as target:
        target.setnchannels(1)
        target.setsampwidth(2)
        target.setframerate(24000)
        target.writeframes(b"\0\1" * 12000)
    return output.getvalue()


class Providers:
    def __init__(self, tmp_path: Path, elevenlabs_status: int = 200):
        self.status = elevenlabs_status
        self.sarvam: list[dict] = []
        self.paths: list[str] = []
        target = tmp_path / "tone.mp3"
        subprocess.run(
            ["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "sine=duration=1"]
            + [str(target)],
            check=True,
        )
        self.mp3 = target.read_bytes()

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.paths.append(request.url.path)
        if request.url.host == "api.sarvam.ai":
            self.sarvam.append(json.loads(request.content))
            audio = base64.b64encode(wav()).decode()
            return httpx.Response(200, json={"audios": [audio]})
        return httpx.Response(self.status, content=self.mp3)


def render(settings: Settings, providers: Providers) -> httpx.Response:
    renderer = AudioRenderer(settings, transport=httpx.MockTransport(providers))
    with TestClient(create_app(settings, renderer=renderer)) as client:
        response = client.post("/api/audio/render", json={"script": SCRIPT})
        if response.is_success:
            asset = client.get(response.json()["audio_url"])
            assert asset.status_code == 200 and asset.content
    return response


def test_elevenlabs_is_used_when_it_works(settings, tmp_path: Path) -> None:
    providers = Providers(tmp_path)
    body = render(settings("eleven", "sarvam"), providers).json()
    assert body["provider"] == "elevenlabs"
    assert body["has_music"] is True
    assert providers.sarvam == []


@pytest.mark.parametrize("key", ["eleven", ""])
def test_sarvam_speaks_when_elevenlabs_cannot(settings, tmp_path: Path, key) -> None:
    providers = Providers(tmp_path, elevenlabs_status=402)
    body = render(settings(key, "sarvam"), providers).json()
    assert body["provider"] == "sarvam"
    assert body["has_music"] is False
    assert body["duration_seconds"] == pytest.approx(1.0, abs=0.1)
    assert body["voices"] == {"Narrator": "shubh", "Mara": "priya"}
    assert [item["speaker"] for item in providers.sarvam] == ["shubh", "priya"]
    assert "/v1/music" not in providers.paths


def test_failure_is_reported_without_a_fallback(settings, tmp_path: Path) -> None:
    response = render(settings("eleven", ""), Providers(tmp_path, 401))
    assert response.status_code == 422
