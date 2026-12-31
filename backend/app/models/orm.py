from datetime import datetime
from typing import Any
from uuid import UUID, uuid4

from sqlalchemy import (
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.dialects.postgresql import UUID as PGUUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.database import Base
from app.domain.enums import ProjectStatus, WorkflowRunStatus
from app.domain.production import ArtifactState, ProductionStage


class TimestampMixin:
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )


class ProjectORM(TimestampMixin, Base):
    __tablename__ = "projects"
    __table_args__ = (
        UniqueConstraint(
            "series_id", "episode_number", name="uq_projects_series_episode"
        ),
    )

    id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True), primary_key=True, default=uuid4
    )
    owner_id: Mapped[str] = mapped_column(String(255), index=True)
    title: Mapped[str] = mapped_column(String(255))
    status: Mapped[str] = mapped_column(String(64), default=ProjectStatus.DRAFT)
    source_language: Mapped[str] = mapped_column(String(16), default="en")
    target_languages: Mapped[list] = mapped_column(JSONB, default=list)
    genre: Mapped[str | None] = mapped_column(String(128), nullable=True)
    target_audience: Mapped[str | None] = mapped_column(String(255), nullable=True)
    target_duration_seconds: Mapped[int | None] = mapped_column(Integer, nullable=True)
    output_formats: Mapped[list] = mapped_column(JSONB, default=list)
    creative_preferences: Mapped[dict] = mapped_column(JSONB, default=dict)
    current_workflow_run_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True), nullable=True
    )
    production_stage: Mapped[str] = mapped_column(
        String(64), default=ProductionStage.IDEA
    )
    production_profile: Mapped[dict] = mapped_column(JSONB, default=dict)
    budget_limit_usd: Mapped[float | None] = mapped_column(Float, nullable=True)
    estimated_cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    actual_cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    deleted_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    series_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True), ForeignKey("story_series.id"), nullable=True
    )
    episode_number: Mapped[int | None] = mapped_column(Integer, nullable=True)

    sources: Mapped[list["SourceAssetORM"]] = relationship(back_populates="project")
    workflow_runs: Mapped[list["WorkflowRunORM"]] = relationship(
        back_populates="project"
    )


class SourceAssetORM(TimestampMixin, Base):
    __tablename__ = "source_assets"

    id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True), primary_key=True, default=uuid4
    )
    project_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True), ForeignKey("projects.id"), index=True
    )
    source_type: Mapped[str] = mapped_column(String(32))
    original_filename: Mapped[str | None] = mapped_column(String(512), nullable=True)
    mime_type: Mapped[str | None] = mapped_column(String(128), nullable=True)
    storage_key: Mapped[str | None] = mapped_column(String(1024), nullable=True)
    normalized_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    metadata_: Mapped[dict] = mapped_column("metadata", JSONB, default=dict)

    project: Mapped["ProjectORM"] = relationship(back_populates="sources")


class NarrativeBlueprintORM(TimestampMixin, Base):
    __tablename__ = "narrative_blueprints"

    id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True), primary_key=True, default=uuid4
    )
    project_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True), ForeignKey("projects.id"), index=True
    )
    version: Mapped[int] = mapped_column(Integer, default=1)
    payload: Mapped[dict] = mapped_column(JSONB)


class ScreenplayVersionORM(TimestampMixin, Base):
    __tablename__ = "screenplay_versions"

    id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True), primary_key=True, default=uuid4
    )
    project_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True), ForeignKey("projects.id"), index=True
    )
    version: Mapped[int] = mapped_column(Integer)
    payload: Mapped[dict] = mapped_column(JSONB)
    approved: Mapped[bool] = mapped_column(default=False)


class ScriptAnalysisORM(TimestampMixin, Base):
    __tablename__ = "script_analyses"

    id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True), primary_key=True, default=uuid4
    )
    project_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True), ForeignKey("projects.id"), index=True
    )
    version: Mapped[int] = mapped_column(Integer, default=1)
    analysis: Mapped[dict] = mapped_column(JSONB)
    parameters: Mapped[dict] = mapped_column(JSONB)
    source_hash: Mapped[str | None] = mapped_column(String(128), nullable=True)


class CharacterORM(TimestampMixin, Base):
    __tablename__ = "characters"

    id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True), primary_key=True, default=uuid4
    )
    project_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True), ForeignKey("projects.id"), index=True
    )
    version: Mapped[int] = mapped_column(Integer, default=1)
    payload: Mapped[dict] = mapped_column(JSONB)
    approved: Mapped[bool] = mapped_column(default=False)
    deleted_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )


class CharacterNormalizationJobORM(TimestampMixin, Base):
    """Tracks Character microservice jobs and Backend-ingested assets."""

    __tablename__ = "character_normalization_jobs"

    job_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    project_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True), ForeignKey("projects.id"), index=True
    )
    owner_id: Mapped[str] = mapped_column(String(255), index=True)
    status: Mapped[str] = mapped_column(String(64), default="queued")
    asset_ids: Mapped[dict] = mapped_column(JSONB, default=dict)
    # Progress of a job the backend runs itself (see services/studio_jobs.py).
    state: Mapped[dict] = mapped_column(JSONB, default=dict)
    character_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True), ForeignKey("characters.id"), nullable=True
    )
    ingested_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )


class VideoJobORM(TimestampMixin, Base):
    """Tracks Video microservice jobs owned by a Backend user/project."""

    __tablename__ = "video_jobs"

    job_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    project_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True), ForeignKey("projects.id"), index=True
    )
    owner_id: Mapped[str] = mapped_column(String(255), index=True)
    status: Mapped[str] = mapped_column(String(64), default="accepted")
    stage: Mapped[str | None] = mapped_column(String(128), nullable=True)
    snapshot: Mapped[dict] = mapped_column(JSONB, default=dict)


class SceneORM(TimestampMixin, Base):
    __tablename__ = "scenes"

    id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True), primary_key=True, default=uuid4
    )
    project_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True), ForeignKey("projects.id"), index=True
    )
    version: Mapped[int] = mapped_column(Integer, default=1)
    status: Mapped[str] = mapped_column(String(64), default="DRAFT")
    payload: Mapped[dict] = mapped_column(JSONB)
    deleted_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )


class GenerationJobORM(TimestampMixin, Base):
    __tablename__ = "generation_jobs"

    id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True), primary_key=True, default=uuid4
    )
    project_id: Mapped[UUID] = mapped_column(PGUUID(as_uuid=True), index=True)
    scene_id: Mapped[UUID] = mapped_column(PGUUID(as_uuid=True), index=True)
    job_type: Mapped[str] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(String(32))
    request_payload: Mapped[dict] = mapped_column(JSONB, default=dict)
    provider_job_id: Mapped[str | None] = mapped_column(String(255), nullable=True)
    attempt: Mapped[int] = mapped_column(Integer, default=1)
    idempotency_key: Mapped[str] = mapped_column(String(255), unique=True, index=True)
    output_asset_ids: Mapped[list] = mapped_column(JSONB, default=list)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)


class MediaAssetORM(TimestampMixin, Base):
    __tablename__ = "media_assets"

    id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True), primary_key=True, default=uuid4
    )
    project_id: Mapped[UUID] = mapped_column(PGUUID(as_uuid=True), index=True)
    scene_id: Mapped[UUID | None] = mapped_column(PGUUID(as_uuid=True), nullable=True)
    asset_type: Mapped[str] = mapped_column(String(64))
    storage_key: Mapped[str] = mapped_column(String(1024))
    mime_type: Mapped[str] = mapped_column(String(128))
    checksum: Mapped[str | None] = mapped_column(String(128), nullable=True)
    metadata_: Mapped[dict] = mapped_column("metadata", JSONB, default=dict)


class DirectorReviewORM(TimestampMixin, Base):
    __tablename__ = "director_reviews"

    id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True), primary_key=True, default=uuid4
    )
    project_id: Mapped[UUID] = mapped_column(PGUUID(as_uuid=True), index=True)
    scene_id: Mapped[UUID] = mapped_column(PGUUID(as_uuid=True), index=True)
    generation_version: Mapped[int] = mapped_column(Integer)
    payload: Mapped[dict] = mapped_column(JSONB)


class CriticReviewORM(TimestampMixin, Base):
    __tablename__ = "critic_reviews"

    id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True), primary_key=True, default=uuid4
    )
    project_id: Mapped[UUID] = mapped_column(PGUUID(as_uuid=True), index=True)
    scene_id: Mapped[UUID | None] = mapped_column(PGUUID(as_uuid=True), nullable=True)
    payload: Mapped[dict] = mapped_column(JSONB)


class RevisionJobORM(TimestampMixin, Base):
    __tablename__ = "revision_jobs"

    id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True), primary_key=True, default=uuid4
    )
    project_id: Mapped[UUID] = mapped_column(PGUUID(as_uuid=True), index=True)
    scene_id: Mapped[UUID | None] = mapped_column(PGUUID(as_uuid=True), nullable=True)
    target: Mapped[str] = mapped_column(String(64))
    instruction: Mapped[str] = mapped_column(Text)
    preserve: Mapped[list] = mapped_column(JSONB, default=list)
    status: Mapped[str] = mapped_column(String(32), default="pending")


class WorkflowRunORM(TimestampMixin, Base):
    __tablename__ = "workflow_runs"

    id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True), primary_key=True, default=uuid4
    )
    project_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True), ForeignKey("projects.id"), index=True
    )
    status: Mapped[str] = mapped_column(String(32), default=WorkflowRunStatus.PENDING)
    current_stage: Mapped[str | None] = mapped_column(String(64), nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)

    project: Mapped["ProjectORM"] = relationship(back_populates="workflow_runs")
    events: Mapped[list["WorkflowEventORM"]] = relationship(
        back_populates="workflow_run"
    )


class WorkflowEventORM(Base):
    __tablename__ = "workflow_events"

    id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True), primary_key=True, default=uuid4
    )
    workflow_run_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True), ForeignKey("workflow_runs.id"), nullable=True, index=True
    )
    project_id: Mapped[UUID] = mapped_column(PGUUID(as_uuid=True), index=True)
    event_type: Mapped[str] = mapped_column(String(64))
    from_state: Mapped[str | None] = mapped_column(String(64), nullable=True)
    to_state: Mapped[str | None] = mapped_column(String(64), nullable=True)
    payload: Mapped[dict] = mapped_column(JSONB, default=dict)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    workflow_run: Mapped["WorkflowRunORM"] = relationship(back_populates="events")


class AgentRunORM(TimestampMixin, Base):
    __tablename__ = "agent_runs"

    id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True), primary_key=True, default=uuid4
    )
    project_id: Mapped[UUID] = mapped_column(PGUUID(as_uuid=True), index=True)
    agent_name: Mapped[str] = mapped_column(String(64))
    model: Mapped[str | None] = mapped_column(String(128), nullable=True)
    prompt_version: Mapped[str | None] = mapped_column(String(64), nullable=True)
    input_hash: Mapped[str | None] = mapped_column(String(128), nullable=True)
    output: Mapped[dict] = mapped_column(JSONB, default=dict)
    latency_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    input_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    output_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    estimated_cost: Mapped[float | None] = mapped_column(Float, nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)


class ProductionArtifactORM(TimestampMixin, Base):
    __tablename__ = "production_artifacts"
    __table_args__ = (
        UniqueConstraint(
            "project_id",
            "kind",
            "entity_id",
            "revision",
            name="uq_production_artifact_revision",
        ),
    )

    id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True), primary_key=True, default=uuid4
    )
    project_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True), ForeignKey("projects.id"), index=True
    )
    kind: Mapped[str] = mapped_column(String(64), index=True)
    entity_id: Mapped[str] = mapped_column(String(255), default="project")
    revision: Mapped[int] = mapped_column(Integer, default=1)
    state: Mapped[str] = mapped_column(
        String(32), default=ArtifactState.CANDIDATE, index=True
    )
    payload: Mapped[dict] = mapped_column(JSONB, default=dict)
    content_hash: Mapped[str] = mapped_column(String(64), index=True)
    parent_revision_id: Mapped[UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("production_artifacts.id"),
        nullable=True,
    )
    created_by: Mapped[str] = mapped_column(String(128), default="orpheus")


class ProductionApprovalORM(TimestampMixin, Base):
    __tablename__ = "production_approvals"

    id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True), primary_key=True, default=uuid4
    )
    project_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True), ForeignKey("projects.id"), index=True
    )
    gate: Mapped[str] = mapped_column(String(64), index=True)
    artifact_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True), ForeignKey("production_artifacts.id"), index=True
    )
    artifact_hash: Mapped[str] = mapped_column(String(64))
    decision: Mapped[str] = mapped_column(String(32))
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    decided_by: Mapped[str] = mapped_column(String(255), index=True)


class ProductionTaskORM(TimestampMixin, Base):
    __tablename__ = "production_tasks"

    id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True), primary_key=True, default=uuid4
    )
    project_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True), ForeignKey("projects.id"), index=True
    )
    stage: Mapped[str] = mapped_column(String(64), index=True)
    operation: Mapped[str] = mapped_column(String(128))
    status: Mapped[str] = mapped_column(String(32), default="queued", index=True)
    provider: Mapped[str | None] = mapped_column(String(128), nullable=True)
    purpose: Mapped[str | None] = mapped_column(String(64), nullable=True)
    idempotency_key: Mapped[str] = mapped_column(String(255), unique=True, index=True)
    input_payload: Mapped[dict] = mapped_column(JSONB, default=dict)
    output_payload: Mapped[dict] = mapped_column(JSONB, default=dict)
    estimated_cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    actual_cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)


class StorySeriesORM(TimestampMixin, Base):
    """Episodes that share one continuity knowledge graph."""

    __tablename__ = "story_series"

    id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True), primary_key=True, default=uuid4
    )
    owner_id: Mapped[str] = mapped_column(String(255), index=True)


class KnowledgeEntityORM(TimestampMixin, Base):
    __tablename__ = "kg_entities"
    __table_args__ = (
        UniqueConstraint("series_id", "key", name="uq_kg_entities_series_key"),
    )

    id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True), primary_key=True, default=uuid4
    )
    series_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True), ForeignKey("story_series.id", ondelete="CASCADE")
    )
    type: Mapped[str] = mapped_column(String(32))
    key: Mapped[str] = mapped_column(String(128))
    name: Mapped[str] = mapped_column(String(512))


class KnowledgeFactORM(TimestampMixin, Base):
    """The value of one predicate as an episode established it."""

    __tablename__ = "kg_facts"
    __table_args__ = (
        UniqueConstraint(
            "entity_id", "predicate", "episode", name="uq_kg_facts_observation"
        ),
    )

    id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True), primary_key=True, default=uuid4
    )
    entity_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True), ForeignKey("kg_entities.id", ondelete="CASCADE")
    )
    predicate: Mapped[str] = mapped_column(String(64))
    value: Mapped[Any] = mapped_column(JSONB)
    episode: Mapped[int] = mapped_column(Integer)
    stage: Mapped[str] = mapped_column(String(32))
    # None, or open | accepted | rejected when it contradicts an earlier episode.
    conflict: Mapped[str | None] = mapped_column(String(16), nullable=True)


class KnowledgeLinkORM(TimestampMixin, Base):
    """Two entities that share a scene in an episode."""

    __tablename__ = "kg_links"
    __table_args__ = (
        UniqueConstraint(
            "source_id", "target_id", "episode", "stage", name="uq_kg_links_scene"
        ),
    )

    id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True), primary_key=True, default=uuid4
    )
    source_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True), ForeignKey("kg_entities.id", ondelete="CASCADE")
    )
    target_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("kg_entities.id", ondelete="CASCADE"),
        index=True,
    )
    episode: Mapped[int] = mapped_column(Integer)
    stage: Mapped[str] = mapped_column(String(32))
