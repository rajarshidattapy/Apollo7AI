"""Character lock: uploaded still -> identity plate -> eight-view reference sheet."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
from uuid import UUID, uuid4

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.errors import AppError
from app.core.storage import build_storage_key, checksum, get_storage
from app.integrations.media_service.elevenlabs_flows import image_request
from app.models.orm import CharacterNormalizationJobORM, MediaAssetORM
from app.services.character_persist_service import ASSET_TYPES
from app.services.studio_jobs import StudioJobRunner, studio_job_id

ACTIVE_STATUSES = frozenset({"queued", "running"})
SUFFIXES = {"image/png": "png", "image/jpeg": "jpg", "image/webp": "webp"}

# The same wording as microservices/character/orpheus_character/prompts.py.
PLATE_PROMPT = """
Use the uploaded image as the sole character-design reference.

Create exactly one centered, full-body character in a neutral standing pose,
visible head-to-toe, facing directly toward the camera. Use an eye-level,
orthographic-like character-sheet view on a uniform opaque light-gray
background with soft neutral lighting.

Preserve the subject's identity and design: facial features, expression,
hair or fur, skin tone, body proportions, clothing, footwear, accessories,
materials, color palette, asymmetries, and the visual style of the reference.
Infer only details that are not visible and do so conservatively.

Do not redesign the character. Do not add props, text, borders, scenery,
dramatic lighting, extra people, duplicated body parts, or cropping.
""".strip()

SHEET_PROMPT = """
Create one character turnaround sheet: a clean grid of 4 columns and 2 rows with
the same single character in all eight cells. Input image 1 is the approved
identity plate. Input image 2 is the original reference.

Top row, left to right: front, front-right three-quarter, right profile,
back-right three-quarter. Bottom row, left to right: back, back-left
three-quarter, left profile, front-left three-quarter.

Keep exactly the same identity, facial structure, hair or fur, skin tone, body
proportions, neutral standing pose, clothing, footwear, accessories, materials,
color palette, asymmetries, visual style, scale, and eye-level camera in every
cell. Keep left- and right-specific details on the physically correct side. Show
the full body, head-to-toe, on an opaque light-gray background.

Do not redesign the character or add props, text, labels, scenery, or other people.
""".strip()


def image_type(content: bytes) -> str | None:
    if content.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if content.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if content[:4] == b"RIFF" and content[8:12] == b"WEBP":
        return "image/webp"
    return None


class StudioCharacterService(StudioJobRunner):
    model = CharacterNormalizationJobORM
    state_field = "state"
    active_statuses = ACTIVE_STATUSES

    async def create(
        self,
        session: AsyncSession,
        *,
        project_id: UUID,
        user_id: str,
        content: bytes,
        idempotency_key: str,
    ) -> CharacterNormalizationJobORM:
        mime_type = image_type(content)
        if mime_type is None:
            raise AppError(
                code="INVALID_IMAGE",
                message="Upload must be a PNG, JPEG, or WebP image.",
                status_code=400,
            )
        self.require_provider()
        job_id = studio_job_id("character", user_id, idempotency_key)
        job = await session.get(CharacterNormalizationJobORM, job_id)
        if job is None:
            source = await self._store(project_id, job_id, "source", content, mime_type)
            job = CharacterNormalizationJobORM(
                job_id=job_id,
                project_id=project_id,
                owner_id=user_id,
                status="queued",
                asset_ids={"source": str(source.id)},
                state={"stage": "queued"},
            )
            session.add_all([source, job])
            # The background task uses its own session, so it must see the row.
            await session.commit()
        if job.status in ACTIVE_STATUSES:
            self.ensure_running(job_id)
        return job

    def status(self, job: CharacterNormalizationJobORM) -> dict[str, Any]:
        if job.status in ACTIVE_STATUSES:
            self.ensure_running(job.job_id)
        state = job.state or {}
        return {
            "job_id": job.job_id,
            "run_id": None,
            "status": job.status,
            "stage": state.get("stage") or job.status,
            "created_at": job.created_at.isoformat(),
            "updated_at": job.updated_at.isoformat(),
            "completed_at": job.ingested_at.isoformat() if job.ingested_at else None,
            "missing_angles": [],
            "error": state.get("error"),
            "assets": {name: {} for name in job.asset_ids or {}},
        }

    async def run(self, job_id: str) -> None:
        source = await self._asset(job_id, "source")
        plate = await self._image(
            job_id, "normalized", "normalizing", PLATE_PROMPT, [source], "2:3"
        )
        await self._image(
            job_id,
            "angle_grid",
            "generating_angles",
            SHEET_PROMPT,
            [plate, source],
            "16:9",
        )
        async with self.locked(job_id, active=True) as (_, job, state):
            job.status = "completed"
            job.ingested_at = datetime.now(timezone.utc)
            state["stage"] = "completed"

    async def _image(
        self,
        job_id: str,
        name: str,
        stage: str,
        prompt: str,
        references: list[tuple[bytes, str]],
        aspect_ratio: str,
    ) -> tuple[bytes, str]:
        async with self.locked(job_id, active=True) as (_, job, state):
            job.status = "running"
            state["stage"] = stage
            done = bool((job.asset_ids or {}).get(name))
            project_id = job.project_id
        if done:
            return await self._asset(job_id, name)
        content, mime_type = await self.generate(
            job_id,
            name,
            "image",
            image_request(
                model=self.settings.elevenlabs_image_model,
                prompt=prompt,
                aspect_ratio=aspect_ratio,
                resolution=self.settings.elevenlabs_image_resolution,
                references=references,
            ),
        )
        mime_type = image_type(content) or mime_type
        media = await self._store(project_id, job_id, name, content, mime_type)
        async with self.locked(job_id) as (session, job, _):
            session.add(media)
            job.asset_ids = {**(job.asset_ids or {}), name: str(media.id)}
        return content, mime_type

    async def _asset(self, job_id: str, name: str) -> tuple[bytes, str]:
        async with self.locked(job_id) as (session, job, _):
            media = await session.get(MediaAssetORM, UUID(job.asset_ids[name]))
        assert media is not None
        return await get_storage().get(media.storage_key), media.mime_type

    @staticmethod
    async def _store(
        project_id: UUID, job_id: str, name: str, content: bytes, mime_type: str
    ) -> MediaAssetORM:
        key = build_storage_key(
            project_id, "characters", f"{name}.{SUFFIXES.get(mime_type, 'png')}"
        )
        await get_storage().put(key, content, mime_type)
        return MediaAssetORM(
            id=uuid4(),
            project_id=project_id,
            scene_id=None,
            asset_type=ASSET_TYPES[name],
            storage_key=key,
            mime_type=mime_type,
            checksum=checksum(content),
            metadata_={
                "job_id": job_id,
                "role": name,
                "bytes": len(content),
                "provider": "upload" if name == "source" else "elevenlabs_image",
            },
        )


studio_character_service = StudioCharacterService()
