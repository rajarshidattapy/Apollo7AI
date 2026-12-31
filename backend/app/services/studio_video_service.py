"""Studio video job: keyframe -> clip -> critic for each scene, then one film."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import shutil
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any
from uuid import UUID

from pydantic import BaseModel, Field, ValidationError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.errors import AppError
from app.core.storage import build_storage_key, get_storage
from app.integrations.media_service.cinematic_render import to_png
from app.integrations.media_service.cinematic_video_service import (
    CinematicVideoServiceClient,
    partition_provider_duration,
    provider_duration,
)
from app.integrations.media_service.clip_critic import can_review, review_clip
from app.integrations.media_service.elevenlabs_flows import (
    image_request,
    video_durations,
    video_request,
)
from app.integrations.media_service.modal_services import (
    FaceFusionClient,
    ModalServiceError,
)
from app.models.orm import CharacterNormalizationJobORM, MediaAssetORM, VideoJobORM
from app.services.studio_jobs import (
    JobStopped,
    StudioJobRunner,
    public_error,
    studio_job_id,
)

logger = logging.getLogger("orpheus.studio_video")

ACTIVE_STATUSES = frozenset(
    {"accepted", "generating_scene_images", "generating_videos", "assembling"}
)
FINISHED_SCENES = frozenset({"completed", "failed"})
SCENE_PROGRESS = {
    "images_generating": 0.1,
    "video_queued": 0.3,
    "video_generating": 0.3,
    "critic_evaluating": 0.7,
    "video_retrying": 0.8,
    "completed": 1.0,
}
MAX_SCENES = 40
# Scenes generated at the same time.
PARALLEL_SCENES = 3
# Some image models accept only five references.
MAX_REFERENCES = 5
FILM_ID = "project_video"

Asset = dict[str, Any]
Scene = dict[str, Any]


class CameraInput(BaseModel):
    shot_size: str | None = None
    camera_angle: str | None = None
    movement: str | None = None
    lens_mm: float | None = None


class SceneInput(BaseModel):
    scene_id: str | None = None
    title: str | None = None
    duration_seconds: float = Field(default=6, gt=0, le=60)
    location: str | None = None
    characters_present: list[str] = Field(default_factory=list)
    dialogue_excerpt: str | None = None
    narration_excerpt: str | None = None
    emotional_beat: str | None = None
    video_prompt: str = Field(min_length=1)
    negative_prompt: str | None = None
    camera_angles: list[CameraInput] = Field(default_factory=list)
    start_frame_description: str | None = None
    end_frame_description: str | None = None


class ProjectInput(BaseModel):
    title: str | None = None
    scene_prompts: list[SceneInput] = Field(min_length=1, max_length=MAX_SCENES)


class BindingInput(BaseModel):
    name: str = Field(min_length=1)
    character_job_id: str = Field(min_length=1)


class VideoJobInput(BaseModel):
    project: ProjectInput
    character_bindings: list[BindingInput] = Field(min_length=1)


def _lines(*items: tuple[str, str | None]) -> str:
    return "\n".join(f"{label}: {text}" for label, text in items if text)


def _camera(scene: SceneInput) -> str:
    if not scene.camera_angles:
        return ""
    camera = scene.camera_angles[0]
    parts = [camera.shot_size, camera.camera_angle, camera.movement]
    if camera.lens_mm:
        parts.append(f"{camera.lens_mm:g}mm lens")
    return ", ".join(part.replace("_", " ") for part in parts if part)


def _keyframe_prompt(scene: SceneInput, names: list[str]) -> str:
    identity = (
        f"The first {len(names)} input image(s) are the approved identity plates of, "
        f"in order: {', '.join(names)}. Any further images are their turnaround "
        "sheets. Keep every face, hair, body, wardrobe, and the visual style exactly. "
        "Show each character once and do not copy the layout or background of a "
        "reference. "
        if names
        else "There are no main characters in this shot. "
    )
    details = _lines(
        ("Location", scene.location),
        ("Opening frame", scene.start_frame_description),
        ("Mood", scene.emotional_beat),
        ("Camera", _camera(scene)),
        ("Avoid", scene.negative_prompt),
    )
    return (
        "Create the first frame of a film shot as one 16:9 still. "
        f"{identity}No split panels, text, or watermark.\n\n"
        f"{scene.video_prompt}\n{details}"
    )


def _clip_prompt(scene: SceneInput) -> str:
    details = _lines(
        ("Location", scene.location),
        ("Mood", scene.emotional_beat),
        ("Camera", _camera(scene)),
        ("Spoken dialogue", scene.dialogue_excerpt),
        ("Narrator voice-over", scene.narration_excerpt),
        ("Ends on", scene.end_frame_description),
    )
    return f"{scene.video_prompt}\n{details}"


def _find(state: dict[str, Any], scene_id: str) -> Scene:
    return next(item for item in state["scenes"] if item["scene_id"] == scene_id)


def _current(asset: Asset) -> dict[str, Any]:
    return next(
        item
        for item in asset["versions"]
        if item["version"] == asset["current_version"]
    )


def _keyframe_id(scene_id: str) -> str:
    return f"start_frame_{scene_id}"


def _clip_id(scene_id: str) -> str:
    return f"scene_video_{scene_id}"


class StudioVideoService(StudioJobRunner):
    model = VideoJobORM
    state_field = "snapshot"
    active_statuses = ACTIVE_STATUSES

    # --- Requests -----------------------------------------------------------

    async def create(
        self,
        session: AsyncSession,
        *,
        project_id: UUID,
        user_id: str,
        body: dict[str, Any],
        idempotency_key: str,
    ) -> VideoJobORM:
        try:
            request = VideoJobInput.model_validate(body)
        except ValidationError as error:
            first = error.errors()[0]
            raise AppError(
                code="INVALID_VIDEO_JOB",
                message=(
                    "The scene plan is invalid at "
                    f"{'.'.join(str(item) for item in first['loc'])}: {first['msg']}"
                ),
                status_code=422,
            ) from error
        self.require_provider()
        if not shutil.which("ffmpeg"):
            # Checked first, because it is needed after the media is paid for.
            raise AppError(
                code="FFMPEG_MISSING",
                message="Install ffmpeg on the backend to generate video.",
                status_code=503,
            )
        job_id = studio_job_id("video", user_id, idempotency_key)
        job = await session.get(VideoJobORM, job_id)
        if job is None:
            job = VideoJobORM(
                job_id=job_id,
                project_id=project_id,
                owner_id=user_id,
                status="accepted",
                stage="accepted",
                snapshot={
                    "characters": await self._characters(session, user_id, request),
                    "scenes": self._plan(request),
                    "assets": {},
                },
            )
            session.add(job)
            # The background task uses its own session, so it must see the row.
            await session.commit()
        if job.status in ACTIVE_STATUSES:
            self.ensure_running(job_id)
        return job

    @staticmethod
    async def _characters(
        session: AsyncSession, user_id: str, request: VideoJobInput
    ) -> dict[str, dict[str, Any]]:
        characters: dict[str, dict[str, Any]] = {}
        for binding in request.character_bindings:
            job = await session.get(
                CharacterNormalizationJobORM, binding.character_job_id
            )
            owned = job if job is not None and job.owner_id == user_id else None
            plates = {}
            for name in ("normalized", "angle_grid"):
                asset_id = (owned.asset_ids or {}).get(name) if owned else None
                media = (
                    await session.get(MediaAssetORM, UUID(asset_id))
                    if asset_id
                    else None
                )
                if media is not None:
                    plates[name] = [media.storage_key, media.mime_type]
            if "normalized" not in plates:
                raise AppError(
                    code="CHARACTER_NOT_READY",
                    message=(
                        f"The character plates for {binding.name} are not ready. "
                        "Lock the character again on the Characters page."
                    ),
                    status_code=409,
                )
            characters[binding.name] = plates
        return characters

    def _plan(self, request: VideoJobInput) -> list[Scene]:
        supported = video_durations(self.settings.elevenlabs_video_model)
        names = {item.name.casefold(): item.name for item in request.character_bindings}
        scenes: list[Scene] = []
        for index, scene in enumerate(request.project.scene_prompts, start=1):
            present = list(
                dict.fromkeys(
                    names[name.casefold()]
                    for name in scene.characters_present
                    if name.casefold() in names
                )
            )
            # IDs from the client end up in asset URLs, so odd ones are replaced.
            scene_id = scene.scene_id or ""
            if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", scene_id) or any(
                item["scene_id"] == scene_id for item in scenes
            ):
                scene_id = f"shot-{index}"
            seconds = provider_duration(scene.duration_seconds, supported)
            scenes.append(
                {
                    "scene_id": scene_id,
                    "sequence_number": index,
                    "title": scene.title or f"Scene {index}",
                    "status": "planned",
                    "characters": present,
                    "keyframe_prompt": _keyframe_prompt(
                        scene, present[:MAX_REFERENCES]
                    ),
                    "clip_prompt": _clip_prompt(scene),
                    "negative_prompt": scene.negative_prompt or "",
                    "segments": partition_provider_duration(seconds, supported),
                    "take": 1,
                    "correction": "",
                    # One automatic retake when the critics reject the first take.
                    "retakes_left": 1,
                    "error": None,
                }
            )
        return scenes

    async def snapshot(self, job: VideoJobORM) -> dict[str, Any]:
        if job.status in ACTIVE_STATUSES:
            self.ensure_running(job.job_id)
        return self.render(job)

    async def resume(self, job_id: str) -> None:
        """Continue a stopped job. Finished work is kept and not billed again."""
        async with self.locked(job_id) as (_, job, state):
            if job.status not in ACTIVE_STATUSES and job.status != "completed":
                for scene in state["scenes"]:
                    if scene["status"] == "failed":
                        scene.update(status="planned", error=None)
                state["error"] = None
                job.status = job.stage = "accepted"
            active = job.status in ACTIVE_STATUSES
        if active:
            self.ensure_running(job_id)

    async def cancel(self, job_id: str) -> None:
        async with self.locked(job_id) as (_, job, _state):
            if job.status in ACTIVE_STATUSES:
                job.status = job.stage = "cancelled"

    async def retry_scene(
        self, job_id: str, scene_id: str, instruction: str | None
    ) -> None:
        """Generate a new take of a finished scene. The old take is kept."""
        async with self.locked(job_id) as (_, job, state):
            scene = next(
                (item for item in state["scenes"] if item["scene_id"] == scene_id),
                None,
            )
            if scene is None:
                raise AppError(
                    code="SCENE_NOT_FOUND", message="Scene not found.", status_code=404
                )
            if scene["status"] not in FINISHED_SCENES:
                raise AppError(
                    code="SCENE_BUSY",
                    message="This scene is still being generated.",
                    status_code=409,
                )
            scene.update(
                status="video_queued",
                take=scene["take"] + 1,
                correction=(instruction or "").strip()[:2000],
                retakes_left=0,
                error=None,
            )
            state["error"] = None
            state["film_ready"] = False
            job.status = job.stage = "generating_videos"
        self.ensure_running(job_id)

    async def asset(
        self, job: VideoJobORM, asset_id: str, version: int | None
    ) -> tuple[bytes, str]:
        asset = ((job.snapshot or {}).get("assets") or {}).get(asset_id)
        wanted = version or (asset or {}).get("current_version")
        for item in (asset or {}).get("versions", []):
            if item["version"] == wanted:
                try:
                    content = await get_storage().get(item["storage_key"])
                except FileNotFoundError:
                    break
                return content, item["mime_type"]
        raise AppError(
            code="ASSET_NOT_FOUND", message="Video asset not found.", status_code=404
        )

    def render(self, job: VideoJobORM) -> dict[str, Any]:
        """Build the VideoJob that the frontend expects."""
        state = job.snapshot or {}
        assets = state.get("assets") or {}
        scenes = []
        for scene in state.get("scenes") or []:
            clip_id = _clip_id(scene["scene_id"])
            own = [_keyframe_id(scene["scene_id"]), clip_id]
            scenes.append(
                {
                    **{
                        name: scene[name]
                        for name in ("scene_id", "sequence_number", "title", "error")
                    },
                    "status": scene["status"],
                    "scene_version": scene["take"],
                    "asset_ids": [item for item in own if item in assets],
                    "audio_asset_id": None,
                    "completed_video_asset_id": clip_id if clip_id in assets else None,
                }
            )
        done = sum(scene["status"] == "completed" for scene in scenes)
        film_ready = bool(state.get("film_ready"))
        share = sum(SCENE_PROGRESS.get(item["status"], 0) for item in scenes)
        return {
            "job_id": job.job_id,
            "project_id": str(job.project_id),
            "status": job.status,
            "stage": job.stage or job.status,
            "scenes": scenes,
            "assets": {
                asset_id: {
                    **asset,
                    "versions": [
                        {
                            **{k: v for k, v in item.items() if k != "storage_key"},
                            "content_url": (
                                f"/v1/video-jobs/{job.job_id}/assets/{asset_id}"
                                f"?version={item['version']}"
                            ),
                            "review_state": (
                                "approved"
                                if item["version"] == asset["current_version"]
                                else "superseded"
                            ),
                        }
                        for item in asset["versions"]
                    ],
                }
                for asset_id, asset in assets.items()
            },
            "final_video_asset_id": FILM_ID if film_ready else None,
            "progress": {
                "scenes_total": len(scenes),
                "scenes_completed": done,
                "scenes_awaiting_approval": 0,
                "percent": 100
                if film_ready
                else round(95 * share / max(1, len(scenes))),
            },
            "error": state.get("error"),
        }

    # --- Background work ----------------------------------------------------

    async def run(self, job_id: str) -> None:
        while True:
            async with self.locked(job_id, active=True) as (_, job, state):
                pending = [
                    scene["scene_id"]
                    for scene in state["scenes"]
                    if scene["status"] not in FINISHED_SCENES
                ]
                failed = [s for s in state["scenes"] if s["status"] == "failed"]
                if failed and not pending:
                    job.status = job.stage = "needs_attention"
                    state["error"] = {
                        "code": "scenes_failed",
                        "message": (
                            f"{failed[0]['title']}: {failed[0]['error']['message']}"
                        ),
                    }
                    return
            if not pending:
                if await self._assemble(job_id):
                    return
                continue
            slots = asyncio.Semaphore(PARALLEL_SCENES)
            # Every scene must reach a safe point before an error is raised, or a
            # generation could be started without its ID being saved.
            results = await asyncio.gather(
                *[self._run_scene(job_id, item, slots) for item in pending],
                return_exceptions=True,
            )
            for result in results:
                if isinstance(result, BaseException):
                    raise result

    async def _set_scene(self, job_id: str, scene_id: str, **changes: Any) -> Scene:
        async with self.locked(job_id, active=True) as (_, job, state):
            scene = _find(state, scene_id)
            scene.update(changes)
            job.status = job.stage = (
                "generating_scene_images"
                if all(
                    item["status"] in {"planned", "images_generating"}
                    for item in state["scenes"]
                )
                else "generating_videos"
            )
            return scene

    async def _run_scene(
        self, job_id: str, scene_id: str, slots: asyncio.Semaphore
    ) -> None:
        async with slots:
            try:
                keyframe = await self._keyframe(job_id, scene_id)
                while await self._take(job_id, scene_id, keyframe):
                    pass
            except JobStopped:
                raise
            except Exception as error:
                logger.exception("Scene %s of job %s failed", scene_id, job_id)
                async with self.locked(job_id, active=True) as (_, _job, state):
                    # An earlier take is still usable when a retake fails.
                    _find(state, scene_id).update(
                        status="completed"
                        if _clip_id(scene_id) in state["assets"]
                        else "failed",
                        error=public_error(error),
                    )

    async def _keyframe(self, job_id: str, scene_id: str) -> bytes:
        _, state = await self.load(job_id)
        existing = state["assets"].get(_keyframe_id(scene_id))
        if existing:
            return await get_storage().get(_current(existing)["storage_key"])
        scene = await self._set_scene(job_id, scene_id, status="images_generating")
        plates = [state["characters"][name] for name in scene["characters"]]
        chosen = [item["normalized"] for item in plates]
        chosen += [item["angle_grid"] for item in plates if "angle_grid" in item]
        references = [
            (await get_storage().get(key), mime_type)
            for key, mime_type in chosen[:MAX_REFERENCES]
        ]
        content, _ = await self.generate(
            job_id,
            f"{scene_id}/keyframe",
            "image",
            image_request(
                model=self.settings.elevenlabs_image_model,
                prompt=scene["keyframe_prompt"],
                resolution=self.settings.elevenlabs_image_resolution,
                references=references,
            ),
        )
        frame = await asyncio.to_thread(to_png, content)
        # FaceFusion cannot tell characters apart, so shared shots are left alone.
        if len(plates) == 1:
            frame = await self._lock_face(references[0][0], frame)
        await self._save_asset(
            job_id, _keyframe_id(scene_id), scene_id, "start_frame", frame, "image/png"
        )
        return frame

    async def _lock_face(self, plate: bytes, frame: bytes) -> bytes:
        if not (self.settings.facefusion_url and self.settings.facefusion_token):
            return frame
        client = FaceFusionClient(
            self.settings.facefusion_url, self.settings.facefusion_token
        )
        try:
            face = await asyncio.to_thread(to_png, plate)
            return await asyncio.to_thread(client.swap, face, frame)
        except (ModalServiceError, RuntimeError) as error:
            logger.warning("Face lock skipped: %s", error)
            return frame

    async def _take(self, job_id: str, scene_id: str, keyframe: bytes) -> bool:
        """Make the scene's current take. Return whether the critics want another."""
        _, state = await self.load(job_id)
        scene = _find(state, scene_id)
        take = scene["take"]
        await self._set_scene(
            job_id,
            scene_id,
            status="video_generating" if take == 1 else "video_retrying",
        )
        prompt = scene["clip_prompt"]
        if scene["correction"]:
            prompt = f"{prompt}\n\nCORRECTION FROM REVIEW\n{scene['correction']}"
        segments = scene["segments"]
        clips = []
        for index, seconds in enumerate(segments, start=1):
            part = (
                f"\n\nThis clip is part {index} of {len(segments)} of one continuous "
                "shot. Show only this part of the action."
                if len(segments) > 1
                else ""
            )
            content, _ = await self.generate(
                job_id,
                f"{scene_id}/take-{take}/{index}",
                "video",
                video_request(
                    model=self.settings.elevenlabs_video_model,
                    prompt=prompt + part,
                    duration_seconds=seconds,
                    negative_prompt=scene["negative_prompt"],
                    resolution=self.settings.elevenlabs_video_resolution,
                    # Later parts continue the action, so only the first one
                    # starts from the keyframe.
                    start_frame=(keyframe, "image/png") if index == 1 else None,
                ),
            )
            clips.append(content)
        video = await self._join(clips)
        await self._save_asset(
            job_id, _clip_id(scene_id), scene_id, "scene_video", video, "video/mp4", take
        )
        if scene["retakes_left"] and can_review(self.settings):
            await self._set_scene(job_id, scene_id, status="critic_evaluating")
            try:
                report = await review_clip(
                    video,
                    prompt=scene["clip_prompt"],
                    keyframe=keyframe,
                    settings=self.settings,
                )
            except Exception as error:  # noqa: BLE001 - never lose a paid clip
                logger.warning("Clip review skipped for %s: %s", scene_id, error)
                report = {"passed": True, "review_error": type(error).__name__}
            if not report["passed"]:
                await self._set_scene(
                    job_id,
                    scene_id,
                    status="video_retrying",
                    review=report,
                    take=take + 1,
                    retakes_left=scene["retakes_left"] - 1,
                    correction=str(report.get("retry_prompt") or "")[:2000],
                )
                return True
            await self._set_scene(job_id, scene_id, review=report)
        await self._set_scene(job_id, scene_id, status="completed", error=None)
        return False

    async def _assemble(self, job_id: str) -> bool:
        """Join the scenes. Return False if a scene was reopened meanwhile."""
        async with self.locked(job_id, active=True) as (_, job, state):
            job.status = job.stage = "assembling"
            keys = [
                _current(state["assets"][_clip_id(scene["scene_id"])])["storage_key"]
                for scene in state["scenes"]
            ]
        try:
            film = await self._join([await get_storage().get(key) for key in keys])
        except (OSError, RuntimeError) as error:
            logger.exception("Film assembly failed for job %s", job_id)
            async with self.locked(job_id, active=True) as (_, job, state):
                job.status = job.stage = "needs_attention"
                state["error"] = {
                    "code": "assembly_failed",
                    "message": f"The scenes are ready but could not be joined. {error}"[
                        :300
                    ],
                }
            return True

        def finish(job: VideoJobORM, state: dict[str, Any]) -> bool:
            if any(s["status"] not in FINISHED_SCENES for s in state["scenes"]):
                return False
            job.status = job.stage = "completed"
            state["film_ready"] = True
            state["error"] = None
            return True

        return await self._save_asset(
            job_id, FILM_ID, "", FILM_ID, film, "video/mp4", then=finish
        )

    @staticmethod
    async def _join(clips: list[bytes]) -> bytes:
        if len(clips) == 1:
            return clips[0]
        return await CinematicVideoServiceClient.concatenate_mp4(clips)

    async def _save_asset(
        self,
        job_id: str,
        asset_id: str,
        scene_id: str,
        kind: str,
        content: bytes,
        mime_type: str,
        version: int | None = None,
        *,
        then: Callable[[VideoJobORM, dict[str, Any]], bool] | None = None,
    ) -> bool:
        job, _ = await self.load(job_id)
        suffix = "png" if mime_type == "image/png" else "mp4"
        key = build_storage_key(job.project_id, "studio-video", f"{asset_id}.{suffix}")
        await get_storage().put(key, content, mime_type)
        async with self.locked(job_id, active=True) as (_, job, state):
            asset = state["assets"].setdefault(
                asset_id,
                {
                    "asset_id": asset_id,
                    "scene_id": scene_id,
                    "kind": kind,
                    "current_version": 0,
                    "versions": [],
                },
            )
            number = version or asset["current_version"] + 1
            asset["versions"] = [
                item for item in asset["versions"] if item["version"] != number
            ] + [
                {
                    "version": number,
                    "sha256": hashlib.sha256(content).hexdigest(),
                    "bytes": len(content),
                    "mime_type": mime_type,
                    "storage_key": key,
                    "created_at": datetime.now(timezone.utc).isoformat(),
                }
            ]
            asset["current_version"] = number
            return then(job, state) if then else True


def payload_etag(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True).encode()
    return f'"{hashlib.sha256(encoded).hexdigest()[:16]}"'


studio_video_service = StudioVideoService()
