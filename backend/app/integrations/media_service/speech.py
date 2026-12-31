"""Text to speech: ElevenLabs first, Sarvam when ElevenLabs is unavailable."""

from __future__ import annotations

import base64
import io
import logging
import re
import wave
from dataclasses import dataclass
from uuid import uuid4

import httpx

from app.config import Settings

logger = logging.getLogger("orpheus.speech")

# Per-request character limits, kept a little under the documented ones.
_ELEVENLABS_MAX_CHARS = 1_900
_SARVAM_MAX_CHARS = 2_400

_DIRECTION = re.compile(r"^\[(VOICE|SCENE)\b.*\]$", re.IGNORECASE)
_SPEAKER_LINE = re.compile(r"^([^:\[\]]{1,80}):\s*(.+)$")


@dataclass(frozen=True)
class SpokenLine:
    speaker: str
    text: str


@dataclass(frozen=True)
class Speech:
    provider: str
    job_id: str
    content: bytes
    mime_type: str
    voices: dict[str, str]
    duration_seconds: float = 0


def parse_script(script: str, *, max_chars: int) -> list[SpokenLine]:
    """Drop [VOICE]/[SCENE] directions and split "Speaker: text" lines."""
    lines: list[SpokenLine] = []
    for raw in script.splitlines():
        value = raw.strip()
        if not value or _DIRECTION.match(value):
            continue
        match = _SPEAKER_LINE.match(value)
        speaker, text = match.groups() if match else ("Narrator", value)
        lines.extend(
            SpokenLine(speaker.strip(), part) for part in _split(text, max_chars)
        )
    if not lines:
        raise ValueError("The audio script contains no spoken lines.")
    return lines


def _split(text: str, limit: int) -> list[str]:
    parts: list[str] = []
    while len(text) > limit:
        cut = max(text.rfind(mark, 0, limit) for mark in (". ", "? ", "! ", "। "))
        if cut <= 0:
            cut = text.rfind(" ", 0, limit)
        cut = cut + 1 if cut > 0 else limit
        parts.append(text[:cut].strip())
        text = text[cut:].strip()
    return [*parts, text] if text else parts


async def synthesize(
    script: str,
    settings: Settings,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
) -> Speech:
    if settings.elevenlabs_api_key:
        try:
            return await _elevenlabs(script, settings, transport)
        except httpx.HTTPError as error:
            if not settings.sarvam_api_key:
                raise
            logger.warning(
                "ElevenLabs speech failed (%s); falling back to Sarvam.", error
            )
    if settings.sarvam_api_key:
        return await _sarvam(script, settings, transport)
    raise RuntimeError(
        "ELEVENLABS_API_KEY or SARVAM_API_KEY is required for speech generation."
    )


async def _elevenlabs(
    script: str,
    settings: Settings,
    transport: httpx.AsyncBaseTransport | None,
) -> Speech:
    voice_map = settings.elevenlabs_voice_map_json
    lines = parse_script(script, max_chars=_ELEVENLABS_MAX_CHARS)
    voices = {
        line.speaker: voice_map.get(line.speaker)
        or voice_map.get("Narrator")
        or settings.elevenlabs_default_voice_id
        for line in lines
    }
    batches: list[list[SpokenLine]] = [[]]
    for line in lines:
        used = sum(len(item.text) for item in batches[-1])
        if batches[-1] and used + len(line.text) > _ELEVENLABS_MAX_CHARS:
            batches.append([])
        batches[-1].append(line)

    audio: list[bytes] = []
    request_id = ""
    async with httpx.AsyncClient(
        base_url=settings.elevenlabs_base_url,
        timeout=settings.media_job_timeout_seconds,
        transport=transport,
    ) as client:
        for batch in batches:
            response = await client.post(
                "/v1/text-to-dialogue",
                params={"output_format": "mp3_44100_128"},
                headers={"xi-api-key": settings.elevenlabs_api_key or ""},
                json={
                    "model_id": settings.elevenlabs_dialogue_model,
                    "inputs": [
                        {"text": line.text, "voice_id": voices[line.speaker]}
                        for line in batch
                    ],
                },
            )
            response.raise_for_status()
            if not response.content:
                raise httpx.DecodingError("ElevenLabs returned empty audio.")
            audio.append(response.content)
            request_id = request_id or response.headers.get("request-id", "")
    return Speech(
        provider="elevenlabs",
        job_id=request_id or str(uuid4()),
        # MP3 frames are self-contained, so equal-format parts can be joined.
        content=b"".join(audio),
        mime_type="audio/mpeg",
        voices=voices,
    )


async def _sarvam(
    script: str,
    settings: Settings,
    transport: httpx.AsyncBaseTransport | None,
) -> Speech:
    speaker_map = settings.sarvam_speaker_map_json
    lines = parse_script(script, max_chars=_SARVAM_MAX_CHARS)
    voices = {
        line.speaker: speaker_map.get(line.speaker)
        or speaker_map.get("Narrator")
        or settings.sarvam_speaker
        for line in lines
    }
    clips: list[bytes] = []
    request_id = ""
    async with httpx.AsyncClient(
        base_url=settings.sarvam_base_url,
        timeout=settings.media_job_timeout_seconds,
        transport=transport,
    ) as client:
        for line in lines:
            response = await client.post(
                "/text-to-speech",
                headers={"api-subscription-key": settings.sarvam_api_key or ""},
                json={
                    "text": line.text,
                    "language_code": settings.sarvam_language_code,
                    "speaker": voices[line.speaker],
                    "model": settings.sarvam_tts_model,
                    "speech_sample_rate": 24000,
                    "output_audio_codec": "wav",
                },
            )
            response.raise_for_status()
            payload = response.json()
            if not payload.get("audios"):
                raise ValueError("Sarvam returned no audio.")
            clips.extend(base64.b64decode(item) for item in payload["audios"])
            request_id = request_id or str(payload.get("request_id") or "")
    content, duration = _join_wav(clips)
    return Speech(
        provider="sarvam",
        job_id=request_id or str(uuid4()),
        content=content,
        mime_type="audio/wav",
        voices=voices,
        duration_seconds=duration,
    )


def _join_wav(clips: list[bytes]) -> tuple[bytes, float]:
    output = io.BytesIO()
    frames = 0
    with wave.open(output, "wb") as target:
        for index, clip in enumerate(clips):
            with wave.open(io.BytesIO(clip), "rb") as source:
                if index == 0:
                    target.setparams(source.getparams())
                data = source.readframes(source.getnframes())
                frames += len(data) // (source.getsampwidth() * source.getnchannels())
                target.writeframes(data)
        rate = target.getframerate()
    return output.getvalue(), round(frames / rate, 3)
