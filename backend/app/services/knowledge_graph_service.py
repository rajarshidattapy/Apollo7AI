"""Stores the continuity knowledge graph and reads it back for the agents."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, Literal
from uuid import UUID

from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.core.errors import AppError
from app.core.knowledge_graph import (
    HARD_PREDICATES,
    SPEC_MODELS,
    VISUAL_BIBLE_KEY,
    Canon,
    EntityState,
    Observations,
    compile_canon,
    normalize_name,
    observe_cinematic,
    observe_screenplay,
    observe_video_characters,
)
from app.domain.production import (
    ArtifactKind,
    ArtifactState,
    CinematicScript,
    VisualBible,
)
from app.models.orm import (
    KnowledgeEntityORM,
    KnowledgeFactORM,
    KnowledgeLinkORM,
    MediaAssetORM,
    ProductionArtifactORM,
    ProjectORM,
    ScreenplayVersionORM,
    StorySeriesORM,
)

_KIND_TYPES = {
    ArtifactKind.CHARACTER: "character",
    ArtifactKind.LOCATION: "location",
    ArtifactKind.PROP: "prop",
}


class KnowledgeGraphService:
    # --- Series ------------------------------------------------------------

    async def continue_series(
        self, session: AsyncSession, project: ProjectORM, previous_id: UUID
    ) -> None:
        """Make ``project`` the next episode of the series ``previous_id`` is in."""
        previous = (
            await session.execute(
                select(ProjectORM)
                .where(
                    ProjectORM.id == previous_id,
                    ProjectORM.owner_id == project.owner_id,
                    ProjectORM.deleted_at.is_(None),
                )
                .with_for_update()
            )
        ).scalar_one_or_none()
        if not previous:
            raise AppError(
                code="PREVIOUS_EPISODE_NOT_FOUND",
                message="The project to continue from was not found.",
                status_code=404,
            )
        # Also covers projects approved before the graph existed.
        await self.ingest(session, previous)
        await self._lock_series(session, previous.series_id)
        latest = await session.execute(
            select(func.max(ProjectORM.episode_number)).where(
                ProjectORM.series_id == previous.series_id
            )
        )
        project.series_id = previous.series_id
        project.episode_number = latest.scalar_one() + 1
        await session.flush()
        # Reload updated_at now, so that building a response needs no async I/O.
        await session.refresh(project)

    @staticmethod
    async def _lock_series(session: AsyncSession, series_id: UUID | None) -> None:
        await session.execute(
            select(StorySeriesORM.id)
            .where(StorySeriesORM.id == series_id)
            .with_for_update()
        )

    # --- Writing -----------------------------------------------------------

    async def ingest(self, session: AsyncSession, project: ProjectORM) -> None:
        """Record everything approved in ``project``. Safe to repeat."""
        if project.series_id is None:
            series = StorySeriesORM(owner_id=project.owner_id)
            session.add(series)
            await session.flush()
            project.series_id = series.id
            project.episode_number = 1
        await self._lock_series(session, project.series_id)

        cinematic = await self._cinematic_observations(session, project.id)
        if cinematic:
            await self._record(session, project, "cinematic", cinematic)
        screenplay = await session.scalar(
            select(ScreenplayVersionORM.payload)
            .where(
                ScreenplayVersionORM.project_id == project.id,
                ScreenplayVersionORM.approved.is_(True),
            )
            .order_by(ScreenplayVersionORM.version.desc())
            .limit(1)
        )
        if screenplay:
            await self._record(
                session, project, "screenplay", observe_screenplay(screenplay)
            )
            package = (project.creative_preferences or {}).get("video_gen_prompt") or {}
            new = package.get("new_characters") or []
            await self._record(
                session,
                project,
                "video_prompt",
                observe_video_characters(
                    [
                        item
                        for item in package.get("character_prompts") or []
                        if item["character_id"] in new
                    ]
                ),
            )
        await session.flush()

    @staticmethod
    async def _cinematic_observations(
        session: AsyncSession, project_id: UUID
    ) -> Observations | None:
        rows = await session.execute(
            select(ProductionArtifactORM)
            .where(
                ProductionArtifactORM.project_id == project_id,
                ProductionArtifactORM.kind.in_(
                    [ArtifactKind.SCRIPT, ArtifactKind.VISUAL_BIBLE, *_KIND_TYPES]
                ),
                ProductionArtifactORM.state.in_(
                    [ArtifactState.APPROVED, ArtifactState.LOCKED]
                ),
            )
            .order_by(ProductionArtifactORM.revision)
        )
        script = bible = None
        specs = {}
        for row in rows.scalars():  # Later revisions replace earlier ones.
            kind = ArtifactKind(row.kind)
            if kind == ArtifactKind.SCRIPT:
                script = CinematicScript.model_validate(row.payload)
            elif kind == ArtifactKind.VISUAL_BIBLE:
                bible = VisualBible.model_validate(row.payload)
            else:
                specs[row.entity_id] = SPEC_MODELS[_KIND_TYPES[kind]].model_validate(
                    row.payload
                )
        if script is None or not specs:
            return None
        return observe_cinematic(script, specs.values(), bible)

    async def _record(
        self,
        session: AsyncSession,
        project: ProjectORM,
        stage: str,
        seen: Observations,
    ) -> None:
        episode = project.episode_number
        rows = await session.execute(
            select(KnowledgeEntityORM).where(
                KnowledgeEntityORM.series_id == project.series_id
            )
        )
        by_key: dict[str, KnowledgeEntityORM] = {}
        by_name: dict[tuple[str, str], KnowledgeEntityORM] = {}
        for row in rows.scalars():
            by_key[row.key] = row
            by_name[(row.type, normalize_name(row.name))] = row

        entities: dict[str, KnowledgeEntityORM] = {}
        for item in seen.entities:
            key = f"ep_{episode:04d}" if item.type == "episode" else item.key
            entity = by_key.get(key) or by_name.get(
                (item.type, normalize_name(item.name))
            )
            if entity is None:
                entity = KnowledgeEntityORM(
                    series_id=project.series_id,
                    type=item.type,
                    key=key,
                    name=item.name[:512],
                )
                session.add(entity)
                by_key[key] = entity
            elif item.type == "episode":
                entity.name = item.name[:512]
            entities[item.key] = entity
        await session.flush()

        ids = [entity.id for entity in by_key.values()]
        prior = await self._facts_before(session, ids, episode)
        rows = await session.execute(
            select(KnowledgeFactORM).where(
                KnowledgeFactORM.entity_id.in_(ids),
                KnowledgeFactORM.episode == episode,
                KnowledgeFactORM.stage == stage,
            )
        )
        stale = {(row.entity_id, row.predicate): row for row in rows.scalars()}
        for item in seen.entities:
            entity = entities[item.key]
            for predicate, value in item.facts.items():
                fact_key = (entity.id, predicate)
                before = prior.get(fact_key)
                if before is not None and before.value == value:
                    continue  # Already known: storing it again adds nothing.
                current = stale.pop(fact_key, None)
                if current is not None and current.value == value:
                    continue  # Keeps an earlier decision about a conflict.
                if current is None:
                    current = KnowledgeFactORM(
                        entity_id=entity.id,
                        predicate=predicate,
                        episode=episode,
                        stage=stage,
                    )
                    session.add(current)
                current.value = value
                current.conflict = (
                    "open"
                    if before is not None and predicate in HARD_PREDICATES
                    else None
                )
        for row in stale.values():
            await session.delete(row)

        await session.execute(
            delete(KnowledgeLinkORM).where(
                KnowledgeLinkORM.source_id.in_(ids),
                KnowledgeLinkORM.episode == episode,
                KnowledgeLinkORM.stage == stage,
            )
        )
        links = {
            (entities[a].id, entities[b].id)
            for a, b in seen.links
            if entities[a].id != entities[b].id
        }
        session.add_all(
            KnowledgeLinkORM(source_id=a, target_id=b, episode=episode, stage=stage)
            for a, b in links
        )
        await session.flush()

    # --- Reading -----------------------------------------------------------

    @staticmethod
    async def _facts_before(
        session: AsyncSession, entity_ids: Iterable[UUID], episode: int
    ) -> dict[tuple[UUID, str], KnowledgeFactORM]:
        """The latest value of each fact before ``episode``."""
        rows = await session.execute(
            select(KnowledgeFactORM)
            .where(
                KnowledgeFactORM.entity_id.in_(list(entity_ids)),
                KnowledgeFactORM.episode < episode,
                func.coalesce(KnowledgeFactORM.conflict, "") != "rejected",
            )
            .distinct(KnowledgeFactORM.entity_id, KnowledgeFactORM.predicate)
            .order_by(
                KnowledgeFactORM.entity_id,
                KnowledgeFactORM.predicate,
                KnowledgeFactORM.episode.desc(),
            )
        )
        return {(row.entity_id, row.predicate): row for row in rows.scalars()}

    async def _state(
        self, session: AsyncSession, series_id: UUID, episode: int
    ) -> tuple[list[EntityState], dict[tuple[str, str], list[int]]]:
        """Every entity as it stood before ``episode``, and which ones shared scenes."""
        rows = await session.execute(
            select(KnowledgeEntityORM).where(KnowledgeEntityORM.series_id == series_id)
        )
        entities = {row.id: row for row in rows.scalars()}
        facts = await self._facts_before(session, entities, episode)
        states: dict[UUID, EntityState] = {}
        for (entity_id, predicate), fact in facts.items():
            entity = entities[entity_id]
            state = states.setdefault(
                entity_id, EntityState(entity.type, entity.key, entity.name, {}, 0)
            )
            state.facts[predicate] = fact.value
            state.last_episode = max(state.last_episode, fact.episode)
            if fact.conflict == "open":
                state.conflicts[predicate] = f"changed in ep {fact.episode}"

        rows = await session.execute(
            select(
                KnowledgeLinkORM.source_id,
                KnowledgeLinkORM.target_id,
                func.array_agg(KnowledgeLinkORM.episode.distinct()),
            )
            .where(
                KnowledgeLinkORM.source_id.in_(list(states)),
                KnowledgeLinkORM.episode < episode,
            )
            .group_by(KnowledgeLinkORM.source_id, KnowledgeLinkORM.target_id)
        )
        links = {}
        for source_id, target_id, episodes in rows:
            if target_id not in states:
                continue
            links[(states[source_id].key, states[target_id].key)] = episodes
            for entity_id in (source_id, target_id):
                state = states[entity_id]
                state.last_episode = max(state.last_episode, *episodes)
        return list(states.values()), links

    async def canon(
        self, session: AsyncSession, project: ProjectORM, text: str
    ) -> Canon:
        """What earlier episodes established that matters to ``text``."""
        if project.series_id is None or (project.episode_number or 1) <= 1:
            return Canon()
        entities, links = await self._state(
            session, project.series_id, project.episode_number
        )
        return compile_canon(entities, links, text, settings.kg_context_token_budget)

    async def reference_assets(
        self, session: AsyncSession, project: ProjectORM, key: str
    ) -> dict[str, MediaAssetORM]:
        """The latest approved images of an entity in earlier episodes, by type."""
        rows = await session.execute(
            select(MediaAssetORM)
            .join(ProjectORM, ProjectORM.id == MediaAssetORM.project_id)
            .where(
                ProjectORM.series_id == project.series_id,
                ProjectORM.episode_number < project.episode_number,
                MediaAssetORM.metadata_["source_entity_id"].astext == key,
            )
            .order_by(ProjectORM.episode_number, MediaAssetORM.created_at)
        )
        return {row.asset_type: row for row in rows.scalars()}

    async def snapshot(
        self, session: AsyncSession, project: ProjectORM
    ) -> dict[str, Any]:
        """The graph up to and including this episode, for the API."""
        if project.series_id is None:
            return {
                "series_id": None,
                "episode_number": None,
                "episodes": [],
                "entities": [],
                "conflicts": [],
            }
        until = project.episode_number + 1
        entities, _ = await self._state(session, project.series_id, until)
        rows = await session.execute(
            select(ProjectORM.episode_number, ProjectORM.id, ProjectORM.title)
            .where(
                ProjectORM.series_id == project.series_id,
                ProjectORM.episode_number < until,
            )
            .order_by(ProjectORM.episode_number)
        )
        return {
            "series_id": project.series_id,
            "episode_number": project.episode_number,
            "episodes": [
                {"number": number, "project_id": project_id, "title": title}
                for number, project_id, title in rows
            ],
            "entities": [
                {
                    "key": item.key,
                    "type": item.type,
                    "name": item.name,
                    "last_episode": item.last_episode,
                    "facts": item.facts,
                }
                for item in sorted(entities, key=lambda item: (item.type, item.key))
                if item.type != "episode" and item.key != VISUAL_BIBLE_KEY
            ],
            "conflicts": await self._open_conflicts(session, project.series_id, until),
        }

    async def _open_conflicts(
        self, session: AsyncSession, series_id: UUID, until: int
    ) -> list[dict[str, Any]]:
        rows = await session.execute(
            select(KnowledgeFactORM, KnowledgeEntityORM.name)
            .join(
                KnowledgeEntityORM,
                KnowledgeEntityORM.id == KnowledgeFactORM.entity_id,
            )
            .where(
                KnowledgeEntityORM.series_id == series_id,
                KnowledgeFactORM.conflict == "open",
                KnowledgeFactORM.episode < until,
            )
            .order_by(KnowledgeFactORM.episode, KnowledgeEntityORM.name)
        )
        conflicts = []
        for fact, name in rows.all():
            prior = await self._facts_before(session, [fact.entity_id], fact.episode)
            before = prior.get((fact.entity_id, fact.predicate))
            conflicts.append(
                {
                    "id": fact.id,
                    "entity": name,
                    "predicate": fact.predicate,
                    "episode": fact.episode,
                    "value": fact.value,
                    "previous_episode": before.episode if before else None,
                    "previous_value": before.value if before else None,
                }
            )
        return conflicts

    async def resolve_conflict(
        self,
        session: AsyncSession,
        project: ProjectORM,
        fact_id: UUID,
        decision: Literal["accepted", "rejected"],
    ) -> None:
        """Accept a change to an established fact, or keep the earlier value."""
        fact = (
            await session.execute(
                select(KnowledgeFactORM)
                .join(
                    KnowledgeEntityORM,
                    KnowledgeEntityORM.id == KnowledgeFactORM.entity_id,
                )
                .where(
                    KnowledgeFactORM.id == fact_id,
                    KnowledgeFactORM.conflict.is_not(None),
                    KnowledgeEntityORM.series_id == project.series_id,
                )
            )
        ).scalar_one_or_none()
        if not fact:
            raise AppError(
                code="CONTINUITY_CONFLICT_NOT_FOUND",
                message="Continuity conflict not found.",
                status_code=404,
            )
        fact.conflict = decision
        await session.flush()


knowledge_graph_service = KnowledgeGraphService()
