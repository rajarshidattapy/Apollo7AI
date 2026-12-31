"""A second episode reuses what the first one established. Needs Postgres."""

import asyncio
import json
import os
from base64 import b64decode
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import app.agents.cinematic_director as director_module
import pytest
from app.agents.base import AgentContext
from app.agents.cinematic_director import EpisodeWorldDraft, WorldDraft
from app.agents.director_agent import director_agent
from app.config import Settings
from app.core.database import AsyncSessionLocal, engine
from app.core.errors import AppError
from app.core.security import get_current_user_id
from app.domain.production import (
    ApprovalDecision,
    ApprovalGate,
    CinematicProjectCreate,
    CinematicScript,
    CreativeBrief,
)
from app.integrations.llm.structured_output import LLMUsage
from app.integrations.media_service.cinematic_asset_service import GeneratedImage
from app.integrations.media_service.cinematic_render import local_cinematic_renderer
from app.main import app
from app.models.orm import ProjectORM, ScreenplayVersionORM
from app.services.cinematic_service import CinematicProductionService
from app.services.knowledge_graph_service import knowledge_graph_service
from fastapi.testclient import TestClient
from sqlalchemy.ext.asyncio import AsyncSession

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.getenv("RUN_DATABASE_INTEGRATION") != "1",
        reason="Set RUN_DATABASE_INTEGRATION=1 to run against Postgres.",
    ),
]

PNG = b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk"
    "+A8AAQUBAScY42YAAAAASUVORK5CYII="
)
STORY = "The signal keeper turns the ignition key and the beacon lights again. "


def run(test: Any) -> None:
    async def main() -> None:
        try:
            async with AsyncSessionLocal() as session:
                await test(session)
                await session.rollback()
        finally:
            await engine.dispose()

    asyncio.run(main())


class CountingAssets:
    def __init__(self) -> None:
        self.images = 0

    async def generate_image(self, **_: Any) -> GeneratedImage:
        self.images += 1
        return GeneratedImage(content=PNG, model="fake")


def test_second_film_reuses_world_and_images(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(local_cinematic_renderer, "root", tmp_path)
    world = CinematicProductionService._draft_world()
    prompts: list[tuple[type, dict[str, Any]]] = []

    async def fake_llm(*, user_prompt: str, output_model: type, **_: Any) -> Any:
        prompt = json.loads(user_prompt)
        prompts.append((output_model, prompt))
        if output_model is CreativeBrief:
            value = CinematicProductionService._draft_brief(
                CinematicProjectCreate(title=prompt["title"], story=prompt["story"])
            )
        elif output_model is CinematicScript:
            value = CinematicProductionService._draft_script(
                prompt["approved_brief"], prompt["source_story"]
            )
            for beat in value.beats:
                beat.character_names = [world.character.name]
                beat.location_name = world.location.name
                beat.prop_names = [world.prop.name]
        elif output_model is WorldDraft:
            value = world.model_copy(deep=True)
        else:
            value = EpisodeWorldDraft()
        return value, LLMUsage(model="fake", input_tokens=1, output_tokens=1)

    monkeypatch.setattr(director_module, "is_llm_configured", lambda: True)
    monkeypatch.setattr(director_module, "complete_structured", fake_llm)
    assets = CountingAssets()
    service = CinematicProductionService(
        runtime=Settings(
            _env_file=None,
            database_url="postgresql+asyncpg://unused",
            elevenlabs_api_key="key",
        ),
        asset_client=assets,
    )

    async def film(
        session: AsyncSession, owner: str, previous: UUID | None = None
    ) -> Any:
        project = await service.create(
            session,
            owner,
            CinematicProjectCreate(
                title="Beacon", story=STORY * 2, continues_project_id=previous
            ),
        )
        for gate in (ApprovalGate.BRIEF, ApprovalGate.SCRIPT):
            project = await service.decide_gate(
                session, project.id, owner, gate, ApprovalDecision.APPROVED
            )
        return project

    async def scenario(session: AsyncSession) -> None:
        owner = str(uuid4())
        first = await film(session, owner)
        assert (first.episode_number, assets.images > 0) == (1, True)
        assert all("series_canon" not in prompt for _, prompt in prompts)

        prompts.clear()
        assets.images = 0
        second = await film(session, owner, first.id)
        assert second.series_id == first.series_id
        assert second.episode_number == 2
        assert [model for model, _ in prompts] == [
            CreativeBrief,
            CinematicScript,
            EpisodeWorldDraft,
        ]
        assert all(world.character.name in p["series_canon"] for _, p in prompts)
        assert assets.images == 0
        cast = [a for a in second.artifacts if a.kind == "character"]
        assert [a.entity_id for a in cast] == [world.character.entity_id]
        assert str(second.id) in cast[0].payload["preview_url"]
        path, _ = await service.asset_path(
            session, second.id, owner, "character_portrait", world.character.entity_id
        )
        assert path.read_bytes() == PNG

        project = await session.get(ProjectORM, second.id)
        graph = await knowledge_graph_service.snapshot(session, project)
        assert [item["number"] for item in graph["episodes"]] == [1, 2]
        assert graph["conflicts"] == []

        with pytest.raises(AppError):  # Another user's project.
            await film(session, str(uuid4()), first.id)

    run(scenario)


def test_changed_looks_raise_a_conflict_to_resolve() -> None:
    async def episode(
        session: AsyncSession, owner: str, look: str, previous: ProjectORM | None = None
    ) -> ProjectORM:
        project = ProjectORM(
            owner_id=owner,
            title="Episode",
            creative_preferences={
                "video_gen_prompt": {
                    "new_characters": ["mira"],
                    "character_prompts": [
                        {"character_id": "mira", "name": "Mira", "appearance": look}
                    ],
                }
            },
        )
        session.add(project)
        await session.flush()
        if previous:
            await knowledge_graph_service.continue_series(session, project, previous.id)
        session.add(
            ScreenplayVersionORM(
                project_id=project.id,
                version=1,
                approved=True,
                payload={
                    "title": "Episode",
                    "scenes": [
                        {
                            "location": "Harbour",
                            "narrative_purpose": "Mira waits",
                            "dialogue": [{"character_name": "Mira"}],
                        }
                    ],
                },
            )
        )
        await session.flush()
        await knowledge_graph_service.ingest(session, project)
        return project

    async def scenario(session: AsyncSession) -> None:
        owner = str(uuid4())
        first = await episode(session, owner, "grey eyes")
        second = await episode(session, owner, "green eyes", first)
        third = await episode(session, owner, "green eyes", second)

        graph = await knowledge_graph_service.snapshot(session, third)
        [conflict] = graph["conflicts"]
        assert (conflict["previous_value"], conflict["value"], conflict["episode"]) == (
            "grey eyes",
            "green eyes",
            2,
        )
        # Episode 1 only knows itself.
        assert not (await knowledge_graph_service.snapshot(session, first))["conflicts"]
        canon = await knowledge_graph_service.canon(session, third, "Mira returns")
        assert "UNRESOLVED identity_description" in canon.text

        await knowledge_graph_service.resolve_conflict(
            session, third, conflict["id"], "rejected"
        )
        await knowledge_graph_service.ingest(session, second)  # Decision is kept.
        canon = await knowledge_graph_service.canon(session, third, "Mira returns")
        assert "grey eyes" in canon.text
        assert "UNRESOLVED" not in canon.text

        with pytest.raises(AppError):
            await knowledge_graph_service.resolve_conflict(
                session, third, uuid4(), "accepted"
            )

    run(scenario)


def test_screenplay_pipeline_carries_canon_to_the_director(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    contexts: list[dict[str, Any]] = []
    review = director_agent.review_scene

    async def recorded(context: AgentContext) -> Any:
        contexts.append(context.inputs["continuity_context"])
        return await review(context)

    monkeypatch.setattr(director_agent, "review_scene", recorded)
    app.dependency_overrides[get_current_user_id] = lambda: owner
    owner = str(uuid4())
    asyncio.run(engine.dispose(close=False))
    try:
        with TestClient(app) as client:

            def call(method: str, path: str, **body: Any) -> Any:
                response = client.request(method, f"/v1/projects{path}", json=body)
                assert response.status_code < 300, response.text
                return response.json()

            def episode(previous: str | None = None) -> str:
                project = call(
                    "POST", "", title="Pilot", continues_project_id=previous
                )["id"]
                call("POST", f"/{project}/sources", text=STORY * 5)
                for step in ("analyze", "generate", "approve"):
                    call("POST", f"/{project}/screenplay/{step}")
                call("POST", f"/{project}/video-gen-prompt")
                scenes = call("POST", f"/{project}/scenes/plan")
                scenes = scenes["scenes"] if isinstance(scenes, dict) else scenes
                call("POST", f"/{project}/scenes/{scenes[0]['id']}/review")
                return project

            first = episode()
            second = episode(first)
            graph = call("GET", f"/{second}/continuity")
            assert graph["episode_number"] == 2
            assert "Protagonist" in {item["name"] for item in graph["entities"]}
            missing = client.post(
                f"/v1/projects/{second}/continuity/conflicts/{uuid4()}",
                json={"decision": "accepted"},
            )
            assert missing.status_code == 404
    finally:
        app.dependency_overrides.pop(get_current_user_id)
    assert contexts[0]["series_canon"] == ""
    assert "Protagonist" in contexts[1]["series_canon"]
    # Only the neighbouring scene is sent in full.
    siblings = contexts[1]["sibling_scenes"]
    assert ["visual_package" in item for item in siblings] == [True, False]
