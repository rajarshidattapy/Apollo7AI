"""Series continuity: what the knowledge graph knows, and changes to resolve."""

from typing import Any, Literal
from uuid import UUID

from fastapi import APIRouter, Depends
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.database import get_db
from app.dependencies import get_project_for_user
from app.models.orm import ProjectORM
from app.services.knowledge_graph_service import knowledge_graph_service

router = APIRouter(prefix="/v1/projects/{project_id}/continuity", tags=["continuity"])


class EpisodeResponse(BaseModel):
    number: int
    project_id: UUID
    title: str


class EntityResponse(BaseModel):
    key: str
    type: str
    name: str
    last_episode: int
    facts: dict[str, Any]


class ConflictResponse(BaseModel):
    id: UUID
    entity: str
    predicate: str
    episode: int
    value: Any
    previous_episode: int | None
    previous_value: Any


class ContinuityResponse(BaseModel):
    series_id: UUID | None
    episode_number: int | None
    episodes: list[EpisodeResponse]
    entities: list[EntityResponse]
    conflicts: list[ConflictResponse]


class ConflictDecision(BaseModel):
    # accepted: the change is intended. rejected: keep the earlier value.
    decision: Literal["accepted", "rejected"]


@router.get("", response_model=ContinuityResponse)
async def get_continuity(
    project: ProjectORM = Depends(get_project_for_user),
    session: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    return await knowledge_graph_service.snapshot(session, project)


@router.post("/conflicts/{conflict_id}", response_model=ContinuityResponse)
async def resolve_conflict(
    conflict_id: UUID,
    data: ConflictDecision,
    project: ProjectORM = Depends(get_project_for_user),
    session: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    await knowledge_graph_service.resolve_conflict(
        session, project, conflict_id, data.decision
    )
    return await knowledge_graph_service.snapshot(session, project)
