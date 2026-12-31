"""Chat completions for any OpenAI-compatible provider.

Set OPENAI_BASE_URL, OPENAI_API_KEY and OPENAI_MODEL to use OpenAI, OpenRouter,
Groq, Together, Gemini's compatibility endpoint, Ollama, vLLM and so on.
This file is copied verbatim into every service that calls an LLM, because the
services are deployed separately. Change all copies together
(microservices/tests/test_shared_copies.py checks that they match).
"""

from __future__ import annotations

import copy
import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import httpx

DEFAULT_BASE_URL = "https://api.openai.com/v1"
MAX_RETRIES = 2


class LLMError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        retryable: bool = False,
    ):
        super().__init__(message)
        self.status_code = status_code
        self.retryable = retryable


@dataclass(frozen=True)
class LLMReply:
    text: str
    model: str
    request_id: str | None = None
    usage: dict[str, Any] | None = None
    value: Any = None  # Set by complete_json.


def strict_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Return a copy that strict structured outputs accept."""

    def visit(value: Any) -> None:
        if isinstance(value, dict):
            value.pop("default", None)
            properties = value.get("properties")
            if isinstance(properties, dict):
                value["additionalProperties"] = False
                value["required"] = list(properties)
            for child in value.values():
                visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)

    result = copy.deepcopy(schema)
    visit(result)
    return result


def parse_json_object(text: str) -> dict[str, Any]:
    """Read the JSON object from a reply that may add code fences or prose."""
    start = text.find("{")
    if start < 0:
        raise ValueError("The model returned no JSON object.")
    value, _ = json.JSONDecoder().raw_decode(text[start:])
    return value


class LLMClient:
    def __init__(
        self,
        api_key: str,
        *,
        base_url: str = DEFAULT_BASE_URL,
        timeout_seconds: float = 180,
        transport: httpx.BaseTransport | None = None,
        sleeper: Callable[[float], None] = time.sleep,
    ):
        if not api_key.strip():
            raise LLMError("OPENAI_API_KEY is not configured.", status_code=503)
        self._headers = {"Authorization": f"Bearer {api_key.strip()}"}
        self._url = f"{base_url.rstrip('/')}/chat/completions"
        self._timeout = timeout_seconds
        self._transport = transport
        self._sleep = sleeper

    def _post(self, body: dict[str, Any]) -> httpx.Response:
        for attempt in range(MAX_RETRIES + 1):
            try:
                with httpx.Client(
                    timeout=self._timeout, transport=self._transport
                ) as client:
                    response = client.post(self._url, headers=self._headers, json=body)
            except httpx.TransportError as error:
                failure = LLMError("The LLM could not be reached.", retryable=True)
                failure.__cause__ = error
            else:
                if response.status_code < 400:
                    return response
                status = response.status_code
                failure = LLMError(
                    f"The LLM returned HTTP {status}: {response.text[:500]}",
                    status_code=status,
                    retryable=status == 429 or status >= 500,
                )
            if not failure.retryable or attempt == MAX_RETRIES:
                raise failure
            self._sleep(2**attempt)
        raise AssertionError("unreachable")

    def complete(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        temperature: float | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> LLMReply:
        body: dict[str, Any] = {"model": model, "messages": messages}
        # Reasoning models only accept their default temperature. Routers prefix
        # the vendor: "openai/gpt-5.5".
        reasoning = model.rsplit("/", 1)[-1].startswith(("gpt-5", "o1", "o3", "o4"))
        if temperature is not None and not reasoning:
            body["temperature"] = temperature
        if response_format:
            body["response_format"] = response_format
        response = self._post(body)
        payload = response.json()
        choices = payload.get("choices") or [{}]
        message = choices[0].get("message") or {}
        if message.get("refusal"):
            raise LLMError(f"The model refused the request: {message['refusal']}")
        return LLMReply(
            text=str(message.get("content") or "").strip(),
            model=str(payload.get("model") or model),
            request_id=response.headers.get("x-request-id") or payload.get("id"),
            usage=payload.get("usage"),
        )

    def complete_json(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        schema: dict[str, Any],
        schema_name: str,
        temperature: float | None = None,
        validate: Callable[[dict[str, Any]], Any] = lambda value: value,
    ) -> LLMReply:
        """Return a reply whose ``value`` is ``validate(<the JSON object>)``.

        Many providers reject strict JSON schemas, and some accept but ignore
        them, so this moves on to JSON mode and then to plain text, with the
        schema written into the prompt.
        """
        strict = {
            "type": "json_schema",
            "json_schema": {
                "name": schema_name,
                "strict": True,
                "schema": strict_schema(schema),
            },
        }
        instruction = {
            "role": "system",
            "content": (
                "Reply with one JSON object only, matching this JSON schema:\n"
                f"{json.dumps(schema)}"
            ),
        }
        failure: Exception | None = None
        for response_format in (strict, {"type": "json_object"}, None):
            try:
                reply = self.complete(
                    model=model,
                    messages=(
                        messages
                        if response_format is strict
                        else [instruction, *messages]
                    ),
                    # Some models reject any temperature, so the last try omits it.
                    temperature=temperature if response_format else None,
                    response_format=response_format,
                )
                value = validate(parse_json_object(reply.text))
            except LLMError as error:
                if error.status_code not in {400, 422}:
                    raise
                failure = error
            except ValueError as error:  # Invalid JSON or a pydantic error.
                failure = error
            else:
                return LLMReply(
                    text=reply.text,
                    model=reply.model,
                    request_id=reply.request_id,
                    usage=reply.usage,
                    value=value,
                )
        raise LLMError(
            f"{model} did not return valid {schema_name} JSON: {failure}"
        ) from failure
