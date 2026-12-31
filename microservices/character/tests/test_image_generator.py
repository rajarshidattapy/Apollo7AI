from __future__ import annotations

import io
from pathlib import Path

import pytest
from PIL import Image

from orpheus_character.elevenlabs_flows import ElevenLabsError, GeneratedMedia
from orpheus_character.image_generator import GenerationFailed, ImageGenerator


def png_bytes() -> bytes:
    output = io.BytesIO()
    Image.new("RGB", (128, 192), "red").save(output, format="PNG")
    return output.getvalue()


class FakeImages:
    def __init__(self, values):
        self.values = list(values)
        self.calls = 0
        self.kwargs = []

    async def generate(self, **kwargs):
        self.calls += 1
        self.kwargs.append(kwargs)
        value = self.values.pop(0)
        if isinstance(value, Exception):
            raise value
        return value


def response(content: bytes | None = None) -> GeneratedMedia:
    return GeneratedMedia(
        content=png_bytes() if content is None else content,
        mime_type="image/png",
        generation_id="gen_success",
        model="gemini-3-pro-image",
    )


@pytest.mark.asyncio
async def test_retries_transient_errors_but_records_every_attempt(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.png"
    source.write_bytes(png_bytes())
    images = FakeImages([ElevenLabsError("slow down", status_code=429, retryable=True), response()])
    events = []

    async def record(event):
        events.append(event)

    async def no_sleep(_):
        return None

    generator = ImageGenerator(
        model="gemini-3-pro-image",
        client=images,
        sleeper=no_sleep,
    )
    value = await generator.edit(
        job_id="1596aaaf-a851-40f0-8e9c-20da7317333a",
        run_id=12,
        operation="normalize",
        angle="front",
        references=[source],
        prompt="test",
        record=record,
    )
    assert value
    assert images.calls == 2
    assert [event["status"] for event in events] == ["retrying", "succeeded"]
    assert events[-1]["provider"] == "elevenlabs"
    assert events[-1]["request_id"] == "gen_success"
    assert images.kwargs[-1]["references"] == [source.read_bytes()]


@pytest.mark.asyncio
async def test_does_not_retry_user_or_moderation_errors(tmp_path: Path) -> None:
    source = tmp_path / "source.png"
    source.write_bytes(png_bytes())
    images = FakeImages([ElevenLabsError("blocked", status_code=422)])
    events = []

    async def record(event):
        events.append(event)

    generator = ImageGenerator(
        model="gemini-3-pro-image",
        client=images,
    )
    with pytest.raises(GenerationFailed):
        await generator.edit(
            job_id="1596aaaf-a851-40f0-8e9c-20da7317333a",
            run_id=12,
            operation="normalize",
            angle="front",
            references=[source],
            prompt="test",
            record=record,
        )
    assert images.calls == 1
    assert events[0]["status"] == "failed"


@pytest.mark.asyncio
async def test_retries_timeouts_three_times_and_marks_cost_unknown(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.png"
    source.write_bytes(png_bytes())
    images = FakeImages(
        [
            ElevenLabsError("timeout", retryable=True),
            ElevenLabsError("timeout", retryable=True),
            ElevenLabsError("timeout", retryable=True),
        ]
    )
    events = []

    async def record(event):
        events.append(event)

    async def no_sleep(_):
        return None

    generator = ImageGenerator(
        model="gemini-3-pro-image",
        client=images,
        sleeper=no_sleep,
    )
    with pytest.raises(GenerationFailed):
        await generator.edit(
            job_id="1596aaaf-a851-40f0-8e9c-20da7317333a",
            run_id=12,
            operation="normalize",
            angle="front",
            references=[source],
            prompt="test",
            record=record,
        )
    assert images.calls == 3
    assert [event["status"] for event in events] == [
        "retrying",
        "retrying",
        "failed",
    ]
    assert all(event["cost_status"] == "unknown" for event in events)


@pytest.mark.asyncio
async def test_unreadable_image_is_not_retried(tmp_path: Path) -> None:
    source = tmp_path / "source.png"
    source.write_bytes(png_bytes())
    images = FakeImages([response(b"not an image")])
    events = []

    async def record(event):
        events.append(event)

    generator = ImageGenerator(
        model="gemini-3-pro-image",
        client=images,
    )
    with pytest.raises(GenerationFailed):
        await generator.edit(
            job_id="1596aaaf-a851-40f0-8e9c-20da7317333a",
            run_id=12,
            operation="normalize",
            angle="front",
            references=[source],
            prompt="test",
            record=record,
        )
    assert images.calls == 1
    assert events[0]["cost_status"] == "unknown"
