import json
import time
from collections.abc import Sequence
from typing import Any, TypeVar

import openai
from pydantic import BaseModel, ValidationError

from app.config import settings
from app.integrations.llm.client import get_llm_client

T = TypeVar("T", bound=BaseModel)

# Errors that mean "this provider or model does not support that request format".
_UNSUPPORTED_REQUEST = (openai.BadRequestError, openai.UnprocessableEntityError)
# Models that rejected strict JSON schemas but worked without them.
_no_strict_schema: set[str] = set()


class LLMUsage(BaseModel):
    model: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    latency_ms: int = 0


class LLMResult(BaseModel):
    data: dict
    usage: LLMUsage


def _usage(response: Any, model: str, start: float) -> LLMUsage:
    return LLMUsage(
        model=model,
        input_tokens=response.usage.prompt_tokens if response.usage else None,
        output_tokens=response.usage.completion_tokens if response.usage else None,
        latency_ms=int((time.monotonic() - start) * 1000),
    )


def _sampling_parameters(model: str) -> dict[str, float]:
    """Reasoning models only accept their default sampling temperature."""
    # Routers such as OpenRouter prefix the vendor: "openai/gpt-5.5".
    if model.rsplit("/", 1)[-1].startswith(("gpt-5", "o1", "o3", "o4")):
        return {}
    return {"temperature": 0.4}


def parse_json_object(text: str) -> dict[str, Any]:
    """Read the JSON object from a reply that may add code fences or prose."""
    start = text.find("{")
    if start < 0:
        raise ValueError("The model returned no JSON object.")
    value, _ = json.JSONDecoder().raw_decode(text[start:])
    return value


async def complete_json(
    *,
    system_prompt: str,
    user_prompt: str,
    model: str | None = None,
) -> LLMResult:
    """Return a free-form JSON object."""
    client = get_llm_client()
    model_name = model or settings.screenplay_model
    messages: list[dict[str, str]] = [
        {
            "role": "system",
            "content": f"{system_prompt}\n\nReply with one JSON object only.",
        },
        {"role": "user", "content": user_prompt},
    ]
    start = time.monotonic()
    try:
        response = await client.chat.completions.create(
            model=model_name,
            messages=messages,
            response_format={"type": "json_object"},
            **_sampling_parameters(model_name),
        )
    except _UNSUPPORTED_REQUEST:
        response = await client.chat.completions.create(
            model=model_name, messages=messages
        )
    return LLMResult(
        data=parse_json_object(response.choices[0].message.content or ""),
        usage=_usage(response, model_name, start),
    )


async def complete_structured(
    *,
    system_prompt: str,
    user_prompt: str,
    output_model: type[T],
    model: str | None = None,
    images: Sequence[str] = (),
) -> tuple[T, LLMUsage]:
    """Return a validated ``output_model``.

    Strict JSON schemas are tried first. Many OpenAI-compatible providers do not
    support them, so this falls back to JSON mode, then to plain text, with the
    schema written into the prompt. ``images`` are data URLs or public URLs.
    """
    client = get_llm_client()
    model_name = model or settings.screenplay_model
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": (
                [
                    {"type": "text", "text": user_prompt},
                    *(
                        {"type": "image_url", "image_url": {"url": url}}
                        for url in images
                    ),
                ]
                if images
                else user_prompt
            ),
        },
    ]
    sampling = _sampling_parameters(model_name)
    start = time.monotonic()

    if model_name not in _no_strict_schema:
        try:
            response = await client.beta.chat.completions.parse(
                model=model_name,
                messages=messages,
                response_format=output_model,
                **sampling,
            )
            message = response.choices[0].message
            if message.parsed is not None:
                return message.parsed, _usage(response, model_name, start)
            if message.refusal:
                raise ValueError(f"The model refused the request: {message.refusal}")
        except (*_UNSUPPORTED_REQUEST, ValidationError):
            pass  # Schema unsupported, or accepted but ignored.

    messages[0] = {
        "role": "system",
        "content": (
            f"{system_prompt}\n\nReply with one JSON object only, matching this "
            f"JSON schema:\n{json.dumps(output_model.model_json_schema())}"
        ),
    }
    try:
        response = await client.chat.completions.create(
            model=model_name,
            messages=messages,
            response_format={"type": "json_object"},
            **sampling,
        )
    except _UNSUPPORTED_REQUEST:
        response = await client.chat.completions.create(
            model=model_name, messages=messages
        )
    parsed = output_model.model_validate(
        parse_json_object(response.choices[0].message.content or "")
    )
    _no_strict_schema.add(model_name)
    return parsed, _usage(response, model_name, start)
