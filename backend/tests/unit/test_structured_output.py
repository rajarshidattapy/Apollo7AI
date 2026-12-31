import json

import httpx
import openai
import pytest
from pydantic import BaseModel

from app.integrations.llm import structured_output
from app.integrations.llm.structured_output import (
    _sampling_parameters,
    complete_structured,
    parse_json_object,
)


class Beat(BaseModel):
    title: str


def test_reasoning_models_use_default_sampling() -> None:
    assert _sampling_parameters("gpt-5.5") == {}
    assert _sampling_parameters("openai/gpt-5.5-pro") == {}
    assert _sampling_parameters("o4-mini") == {}


def test_other_models_keep_director_temperature() -> None:
    assert _sampling_parameters("gpt-4o") == {"temperature": 0.4}
    assert _sampling_parameters("llama-3.3-70b") == {"temperature": 0.4}


def test_json_is_found_inside_fences_and_prose() -> None:
    text = 'Sure!\n```json\n{"title": "Dawn"}\n```\nHope that helps.'
    assert parse_json_object(text) == {"title": "Dawn"}


@pytest.mark.asyncio
@pytest.mark.parametrize("supports_json_mode", [True, False])
async def test_falls_back_when_the_provider_rejects_strict_schemas(
    monkeypatch: pytest.MonkeyPatch, supports_json_mode: bool
) -> None:
    formats: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        kind = (body.get("response_format") or {}).get("type", "text")
        formats.append(kind)
        if kind == "json_schema" or (kind == "json_object" and not supports_json_mode):
            return httpx.Response(400, json={"error": {"message": "unsupported"}})
        assert "JSON schema" in body["messages"][0]["content"]
        return httpx.Response(
            200,
            json={
                "id": "1",
                "object": "chat.completion",
                "created": 0,
                "model": body["model"],
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": '```json\n{"title": "Dawn"}\n```',
                        },
                    }
                ],
            },
        )

    client = openai.AsyncOpenAI(
        api_key="any",
        base_url="https://llm.example/v1",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    monkeypatch.setattr(structured_output, "get_llm_client", lambda: client)
    monkeypatch.setattr(structured_output, "_no_strict_schema", set())

    async def ask() -> str:
        value, _ = await complete_structured(
            system_prompt="s", user_prompt="u", output_model=Beat, model="local-model"
        )
        return value.title

    assert await ask() == "Dawn"
    expected = ["json_schema", "json_object"] + ([] if supports_json_mode else ["text"])
    assert formats == expected
    formats.clear()
    assert await ask() == "Dawn"
    assert "json_schema" not in formats  # Remembered, so not tried again.
