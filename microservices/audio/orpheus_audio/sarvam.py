"""Sarvam text to speech, used when ElevenLabs is unavailable."""

from __future__ import annotations

import base64
import io
import wave

import httpx

BASE_URL = "https://api.sarvam.ai"
MAX_CHARS = 2_400  # The documented limit is 2,500 per request.
SAMPLE_RATE = 24_000


def synthesize_pcm(
    text: str,
    *,
    api_key: str,
    speaker: str,
    model: str,
    language_code: str,
    pace: float = 1.0,
    transport: httpx.BaseTransport | None = None,
) -> bytes:
    """Return mono 16-bit PCM at SAMPLE_RATE."""
    pcm = b""
    with httpx.Client(base_url=BASE_URL, timeout=180, transport=transport) as client:
        while text:
            cut = len(text)
            if cut > MAX_CHARS:
                cut = text.rfind(" ", 0, MAX_CHARS)
                cut = cut if cut > 0 else MAX_CHARS
            part, text = text[:cut].strip(), text[cut:].strip()
            response = client.post(
                "/text-to-speech",
                headers={"api-subscription-key": api_key},
                json={
                    "text": part,
                    "language_code": language_code,
                    "speaker": speaker,
                    "model": model,
                    "pace": pace,
                    "speech_sample_rate": SAMPLE_RATE,
                    "output_audio_codec": "wav",
                },
            )
            response.raise_for_status()
            audios = response.json().get("audios")
            if not audios:
                raise ValueError("Sarvam returned no audio.")
            for audio in audios:
                with wave.open(io.BytesIO(base64.b64decode(audio)), "rb") as source:
                    shape = (
                        source.getnchannels(),
                        source.getsampwidth(),
                        source.getframerate(),
                    )
                    if shape != (1, 2, SAMPLE_RATE):
                        raise ValueError(f"Sarvam returned unexpected audio {shape}.")
                    pcm += source.readframes(source.getnframes())
    return pcm
