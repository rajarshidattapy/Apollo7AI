"""Story generation with any OpenAI-compatible LLM."""

from fastapi.concurrency import run_in_threadpool

from app.config import settings
from app.models import GenerateResponse, new_id
from app.services.llm import LLMClient

INSTRUCTIONS = (
    "Write a polished short-form audio drama screenplay with a strong "
    "hook, escalating conflict, climax, and satisfying resolution. "
    "Use clear scene headings plus speaker-labelled dialogue and "
    "narration. Return only the screenplay."
)


async def generate_story(prompt: str) -> GenerateResponse:
    client = LLMClient(
        settings.openai_api_key or "", base_url=settings.openai_base_url
    )
    reply = await run_in_threadpool(
        client.complete,
        model=settings.openai_model,
        messages=[
            {"role": "system", "content": INSTRUCTIONS},
            {"role": "user", "content": prompt},
        ],
    )
    if not reply.text:
        raise ValueError("The LLM returned no screenplay text.")
    return GenerateResponse(story=reply.text, id=new_id())
