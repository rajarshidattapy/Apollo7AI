"""Continuity knowledge graph shared by the episodes of a series.

Revision ID: 007
Revises: 006
Create Date: 2026-12-31
"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "007"
down_revision: Union[str, None] = "006"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

UUID = postgresql.UUID(as_uuid=True)


def _timestamps() -> list[sa.Column]:
    return [
        sa.Column(
            name,
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        )
        for name in ("created_at", "updated_at")
    ]


def _references(name: str, target: str) -> sa.Column:
    return sa.Column(
        name, UUID, sa.ForeignKey(target, ondelete="CASCADE"), nullable=False
    )


def upgrade() -> None:
    op.create_table(
        "story_series",
        sa.Column("id", UUID, primary_key=True),
        sa.Column("owner_id", sa.String(255), nullable=False),
        *_timestamps(),
    )
    op.create_index("ix_story_series_owner_id", "story_series", ["owner_id"])

    op.add_column(
        "projects",
        sa.Column("series_id", UUID, sa.ForeignKey("story_series.id"), nullable=True),
    )
    op.add_column("projects", sa.Column("episode_number", sa.Integer(), nullable=True))
    op.create_unique_constraint(
        "uq_projects_series_episode", "projects", ["series_id", "episode_number"]
    )

    op.create_table(
        "kg_entities",
        sa.Column("id", UUID, primary_key=True),
        _references("series_id", "story_series.id"),
        sa.Column("type", sa.String(32), nullable=False),
        sa.Column("key", sa.String(128), nullable=False),
        sa.Column("name", sa.String(512), nullable=False),
        *_timestamps(),
        sa.UniqueConstraint("series_id", "key", name="uq_kg_entities_series_key"),
    )
    op.create_table(
        "kg_facts",
        sa.Column("id", UUID, primary_key=True),
        _references("entity_id", "kg_entities.id"),
        sa.Column("predicate", sa.String(64), nullable=False),
        sa.Column("value", postgresql.JSONB(), nullable=False),
        sa.Column("episode", sa.Integer(), nullable=False),
        sa.Column("stage", sa.String(32), nullable=False),
        sa.Column("conflict", sa.String(16), nullable=True),
        *_timestamps(),
        sa.UniqueConstraint(
            "entity_id", "predicate", "episode", name="uq_kg_facts_observation"
        ),
    )
    op.create_table(
        "kg_links",
        sa.Column("id", UUID, primary_key=True),
        _references("source_id", "kg_entities.id"),
        _references("target_id", "kg_entities.id"),
        sa.Column("episode", sa.Integer(), nullable=False),
        sa.Column("stage", sa.String(32), nullable=False),
        *_timestamps(),
        sa.UniqueConstraint(
            "source_id", "target_id", "episode", "stage", name="uq_kg_links_scene"
        ),
    )
    op.create_index("ix_kg_links_target_id", "kg_links", ["target_id"])


def downgrade() -> None:
    op.drop_table("kg_links")
    op.drop_table("kg_facts")
    op.drop_table("kg_entities")
    op.drop_constraint("uq_projects_series_episode", "projects", type_="unique")
    op.drop_column("projects", "episode_number")
    op.drop_column("projects", "series_id")
    op.drop_table("story_series")
