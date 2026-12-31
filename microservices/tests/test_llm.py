import json

import httpx
import pytest

from app.config import settings
from app.services.llm import LLMClient, LLMError
from app.services.story_generator import generate_story

SCHEMA = {"type": "object", "properties": {"title": {"type": "string"}}}


def client(handler, base_url: str = "https://llm.example/v1/") -> LLMClient:
    return LLMClient(
        "any-key",
        base_url=base_url,
        transport=httpx.MockTransport(handler),
        sleeper=lambda _: None,
    )


def reply(content: str) -> httpx.Response:
    return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})


def ask(llm: LLMClient):
    return llm.complete_json(
        model="local-model",
        messages=[{"role": "user", "content": "hi"}],
        schema=SCHEMA,
        schema_name="beat",
        validate=lambda value: value["title"].upper(),
    ).value


def test_uses_the_configured_base_url_and_key() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://llm.example/v1/chat/completions"
        assert request.headers["authorization"] == "Bearer any-key"
        body = json.loads(request.content)
        schema = body["response_format"]["json_schema"]["schema"]
        assert schema["required"] == ["title"]
        return reply('{"title": "Dawn"}')

    assert ask(client(handler)) == "DAWN"


def test_falls_back_when_json_schemas_are_not_supported() -> None:
    formats = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        formats.append(body.get("response_format", {}).get("type"))
        if formats[-1]:
            return httpx.Response(400, json={"error": "unsupported"})
        assert "JSON schema" in body["messages"][0]["content"]
        return reply('Here you go:\n```json\n{"title": "Dawn"}\n```')

    assert ask(client(handler)) == "DAWN"
    assert formats == ["json_schema", "json_object", None]


def test_retries_rate_limits_but_not_bad_keys() -> None:
    statuses = [429, 503]

    def flaky(_: httpx.Request) -> httpx.Response:
        return httpx.Response(statuses.pop(0)) if statuses else reply('{"title": "a"}')

    assert ask(client(flaky)) == "A"

    calls = []

    def denied(_: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(401)

    with pytest.raises(LLMError, match="401"):
        ask(client(denied))
    assert len(calls) == 1


@pytest.mark.anyio
async def test_story_needs_a_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "openai_api_key", None)
    with pytest.raises(LLMError, match="OPENAI_API_KEY"):
        await generate_story("A lighthouse.")
