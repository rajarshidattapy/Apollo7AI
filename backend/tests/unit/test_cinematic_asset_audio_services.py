import base64
import io
import json
import wave

import httpx
import pytest

from app.config import Settings
from app.integrations.media_service.cinematic_asset_service import (
    CinematicAssetServiceClient,
)
from app.integrations.media_service.cinematic_audio_service import (
    CinematicAudioServiceClient,
)


@pytest.mark.asyncio
async def test_asset_client_generates_image_and_completes_character_reference() -> None:
    png = b"\x89PNG\r\n\x1a\nreference"

    async def media_handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/internal/providers/openai/image"
        assert request.headers["Authorization"] == "Bearer media-token"
        assert request.headers["X-Orpheus-Worker-Token"] == "worker-token"
        assert request.content == b"prompt=A+grounded+fictional+performer."
        return httpx.Response(
            200,
            json={
                "b64_json": base64.b64encode(png).decode(),
                "model": "gpt-image-2",
                "request_id": "image-request-1",
                "usage": {"images": 1},
            },
        )

    async def character_handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer character-token"
        if request.method == "POST":
            assert request.headers["Idempotency-Key"] == "character:v1"
            return httpx.Response(
                202,
                json={"job_id": "character-job-1", "status": "queued"},
            )
        if request.url.path.endswith("/assets/angle_grid"):
            return httpx.Response(
                200, content=png, headers={"content-type": "image/png"}
            )
        return httpx.Response(
            200,
            json={
                "status": "completed_with_warnings",
                "stage": "completed",
                "assets": {"angle_grid": {"available": True}},
                "missing_angles": ["back"],
                "costs": {"total_observed_usd": 0.12},
            },
        )

    runtime = Settings(
        database_url="postgresql+asyncpg://unused",
        cinematic_media_mode="services",
        media_service_base_url="https://media.example",
        media_service_token="media-token",
        cinematic_worker_proxy_token="worker-token",
        character_service_base_url="https://character.example",
        character_service_token="character-token",
    )
    client = CinematicAssetServiceClient(
        runtime,
        media_transport=httpx.MockTransport(media_handler),
        character_transport=httpx.MockTransport(character_handler),
    )

    image = await client.generate_image(prompt="A grounded fictional performer.")
    accepted = await client.create_character_job(
        image=image.content,
        mime_type=image.mime_type,
        idempotency_key="character:v1",
    )
    state = await client.character_status(accepted.job_id)
    angle_grid, mime_type = await client.character_asset(
        job_id=accepted.job_id,
        asset_name="angle_grid",
    )

    assert image.content == png
    assert image.model == "gpt-image-2"
    assert accepted.status == "queued"
    assert state.status == "completed_with_warnings"
    assert state.missing_angles == ["back"]
    assert state.costs["total_observed_usd"] == 0.12
    assert angle_grid == png
    assert mime_type == "image/png"


@pytest.mark.asyncio
async def test_audio_client_renders_and_only_downloads_scoped_assets() -> None:
    wav = b"RIFFaudio"
    captions = b"1\n00:00:00,000 --> 00:00:01,000\nSignal.\n"

    async def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer audio-token"
        if request.method == "POST":
            assert request.url.path == "/api/audio/render"
            assert json.loads(request.content)["music"] is True
            return httpx.Response(
                200,
                json={
                    "job": "audio-job-1",
                    "duration": 30,
                    "audio_url": "/out/audio-job-1/final.wav",
                    "srt_url": "/out/audio-job-1/captions.srt",
                    "has_music": True,
                    "voices": {"Narrator": "voice-1"},
                    "captions": [{"text": "Signal."}],
                    "cue_sheet": [{"at_seconds": 0}],
                },
            )
        if request.url.path.endswith("captions.srt"):
            return httpx.Response(
                200,
                content=captions,
                headers={"content-type": "application/x-subrip"},
            )
        return httpx.Response(
            200,
            content=wav,
            headers={"content-type": "audio/wav"},
        )

    client = CinematicAudioServiceClient(
        Settings(
            database_url="postgresql+asyncpg://unused",
            cinematic_media_mode="services",
            audio_service_base_url="https://audio.example",
            audio_service_token="audio-token",
        ),
        transport=httpx.MockTransport(handler),
    )
    render = await client.render(script="[SCENE 1]\nSignal.", music=True)
    audio, audio_mime = await client.asset(render.audio_url)
    srt, srt_mime = await client.asset(render.captions_url or "")

    assert render.job_id == "audio-job-1"
    assert render.duration_seconds == 30
    assert render.has_music is True
    assert audio == wav
    assert audio_mime == "audio/wav"
    assert srt == captions
    assert srt_mime == "application/x-subrip"

    with pytest.raises(ValueError, match="outside /out"):
        await client.asset("https://attacker.example/secret")
    with pytest.raises(ValueError, match="traversal"):
        await client.asset("/out/../secret")


def runtime(**overrides) -> Settings:
    return Settings(
        _env_file=None,
        database_url="postgresql+asyncpg://unused",
        cinematic_media_mode="elevenlabs",
        **overrides,
    )


@pytest.mark.asyncio
async def test_image_client_generates_through_elevenlabs() -> None:
    png = b"\x89PNG\r\n\x1a\nelevenlabs"

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "signed.example":
            assert "xi-api-key" not in request.headers
            return httpx.Response(200, content=png)
        assert request.headers["xi-api-key"] == "eleven-key"
        if request.method == "POST":
            assert request.url.path == "/v1/flows/image"
            body = json.loads(request.content)
            assert body["model_id"] == "gemini-3-pro-image"
            assert body["images"][0]["type"] == "inline_base64"
            return httpx.Response(200, json={"id": "gen-1", "status": "pending"})
        assert request.url.path == "/v1/flows/image/gen-1"
        return httpx.Response(
            200,
            json={
                "id": "gen-1",
                "status": "completed",
                "content_url": "https://signed.example/gen-1",
                "content_mime_type": "image/png",
            },
        )

    client = CinematicAssetServiceClient(
        runtime(elevenlabs_api_key="eleven-key"),
        flows_transport=httpx.MockTransport(handler),
    )
    image = await client.generate_image(
        prompt="A cinematic lighthouse.",
        references=[(b"face", "image/png")],
    )

    assert image.content == png
    assert image.request_id == "gen-1"


SCRIPT = """[VOICE — Mara: warm; slow]

[SCENE 1 — Threshold]
The light returned.
Mara: We made it."""


@pytest.mark.asyncio
async def test_speech_uses_elevenlabs_and_never_reads_directions_aloud() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.host == "api.elevenlabs.io"
        assert json.loads(request.content)["inputs"] == [
            {"text": "The light returned.", "voice_id": "JBFqnCBsd6RMkjVDRZzb"},
            {"text": "We made it.", "voice_id": "mara-voice"},
        ]
        return httpx.Response(200, content=b"mp3", headers={"request-id": "tts-1"})

    client = CinematicAudioServiceClient(
        runtime(
            elevenlabs_api_key="eleven-key",
            elevenlabs_voice_map_json={"Mara": "mara-voice"},
            sarvam_api_key="sarvam-key",
        ),
        transport=httpx.MockTransport(handler),
    )
    speech = await client.render(script=SCRIPT)

    assert speech.provider == "elevenlabs"
    assert speech.content == b"mp3"
    assert speech.job_id == "tts-1"


def wav(frames: int) -> bytes:
    output = io.BytesIO()
    with wave.open(output, "wb") as target:
        target.setnchannels(1)
        target.setsampwidth(2)
        target.setframerate(24000)
        target.writeframes(b"\0\0" * frames)
    return output.getvalue()


@pytest.mark.asyncio
@pytest.mark.parametrize("elevenlabs_key", ["eleven-key", None])
async def test_speech_falls_back_to_sarvam(elevenlabs_key: str | None) -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.elevenlabs.io":
            return httpx.Response(402, json={"detail": "quota"})
        assert request.url.path == "/text-to-speech"
        assert request.headers["api-subscription-key"] == "sarvam-key"
        return httpx.Response(
            200,
            json={
                "request_id": "sarvam-1",
                "audios": [base64.b64encode(wav(12000)).decode()],
            },
        )

    client = CinematicAudioServiceClient(
        runtime(elevenlabs_api_key=elevenlabs_key, sarvam_api_key="sarvam-key"),
        transport=httpx.MockTransport(handler),
    )
    speech = await client.render(script=SCRIPT)

    assert speech.provider == "sarvam"
    assert speech.mime_type == "audio/wav"
    assert speech.duration_seconds == 1.0


@pytest.mark.asyncio
async def test_speech_error_is_not_hidden_without_a_fallback_key() -> None:
    client = CinematicAudioServiceClient(
        runtime(elevenlabs_api_key="eleven-key"),
        transport=httpx.MockTransport(lambda _: httpx.Response(401)),
    )
    with pytest.raises(httpx.HTTPStatusError):
        await client.render(script=SCRIPT)
