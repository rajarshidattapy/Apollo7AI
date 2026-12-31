from __future__ import annotations

import asyncio
import logging
import math
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import httpx
from pydantic import BaseModel, Field

from app.config import Settings, settings
from app.integrations.databricks_auth import service_token
from app.domain.production import (
    CharacterSpec,
    CinematicScript,
    LocationSpec,
    PropSpec,
    ShotSpec,
    VisualBible,
)
from app.integrations.media_service.cinematic_providers import VIDEO_PROVIDER_ID
from app.integrations.media_service.cinematic_render import local_cinematic_renderer
from app.integrations.media_service.clip_critic import can_review, review_clip
from app.integrations.media_service.elevenlabs_flows import (
    VIDEO_POLL_SECONDS,
    ElevenLabsError,
    ElevenLabsFlows,
    video_durations,
    video_request,
)

logger = logging.getLogger("orpheus.cinematic_video")

MASTER_ASSET_ID = "elevenlabs-master"
# The first generation, plus one automatic retry when the critics reject it.
MAX_CLIP_ATTEMPTS = 2


def partition_provider_duration(
    duration_seconds: int,
    supported: tuple[int, ...],
) -> list[int] | None:
    """Return the fewest exact provider clips, preferring longer clips."""

    if duration_seconds <= 0:
        return None
    best: list[int] | None = None

    def visit(remaining: int, values: list[int]) -> None:
        nonlocal best
        if remaining == 0:
            if best is None or len(values) < len(best):
                best = values
            return
        if best is not None and len(values) + 1 >= len(best):
            return
        for candidate in supported:
            if candidate <= remaining:
                visit(remaining - candidate, [*values, candidate])

    visit(duration_seconds, [])
    return best


def provider_duration(target_seconds: float, supported: tuple[int, ...]) -> int:
    """Find the shortest supported generation duration that covers the edit."""

    candidate = max(min(supported), math.ceil(target_seconds))
    while partition_provider_duration(candidate, supported) is None:
        candidate += 1
    return candidate


def _trim(shot: ShotSpec, supported: tuple[int, ...]) -> ProviderTrim:
    generated = provider_duration(shot.duration_seconds, supported)
    return ProviderTrim(
        shot_id=shot.entity_id,
        target_duration_seconds=shot.duration_seconds,
        generated_duration_seconds=generated,
        provider_segments=partition_provider_duration(generated, supported) or [],
        trim_tail_seconds=round(generated - shot.duration_seconds, 3),
    )


class ProviderTrim(BaseModel):
    shot_id: str
    target_duration_seconds: float
    generated_duration_seconds: int
    provider_segments: list[int]
    trim_tail_seconds: float = Field(ge=0)


class VideoServicePackage(BaseModel):
    provider_id: str
    ready: bool
    blockers: list[str] = Field(default_factory=list)
    request: dict[str, Any]
    trim_plan: list[ProviderTrim]
    target_duration_seconds: float
    generation_duration_seconds: int


class CinematicVideoServiceCompiler:
    def __init__(self, runtime: Settings = settings):
        self.settings = runtime

    def compile(
        self,
        *,
        project_id: UUID,
        title: str,
        script: CinematicScript,
        characters: list[CharacterSpec],
        visual_bible: VisualBible,
        shots: list[ShotSpec],
        locations: list[LocationSpec] | None = None,
        location: LocationSpec | None = None,
        props: list[PropSpec] | None = None,
        reference_assets: list[dict[str, Any]] | None = None,
    ) -> VideoServicePackage:
        ordered_shots = sorted(shots, key=lambda item: item.sequence)
        normalized_locations = list(locations or ([location] if location else []))
        normalized_props = list(props or [])
        character_by_id = {item.entity_id: item for item in characters}
        location_by_id = {item.entity_id: item for item in normalized_locations}
        prop_by_id = {item.entity_id: item for item in normalized_props}
        reference_ids = {
            str(item.get("entity_id"))
            for item in (reference_assets or [])
            if item.get("entity_id")
        }
        provider_id = VIDEO_PROVIDER_ID
        supported = video_durations(self.settings.elevenlabs_video_model)
        trim_plan = [_trim(shot, supported) for shot in ordered_shots]
        trim_by_shot = {item.shot_id: item for item in trim_plan}

        blockers: list[str] = []
        bindings: list[dict[str, str]] = []
        for character in characters:
            if (
                self.settings.cinematic_media_mode != "elevenlabs"
                and not character.provider_job_id
            ):
                blockers.append(
                    f"{character.name} needs an approved character-service job."
                )
                continue
            if character.provider_job_id:
                bindings.append(
                    {
                        "character_id": character.entity_id,
                        "name": character.name,
                        "character_job_id": character.provider_job_id,
                    }
                )
        if not normalized_locations:
            blockers.append("At least one approved location is required.")

        start_seconds = 0
        scene_prompts: list[dict[str, Any]] = []
        screenplay_scenes: list[dict[str, Any]] = []
        beat_by_sequence = {beat.sequence: beat for beat in script.beats}
        negative_style = ", ".join(visual_bible.negative_style_rules)

        for shot in ordered_shots:
            generation = trim_by_shot[shot.entity_id].generated_duration_seconds
            end_seconds = start_seconds + generation
            characters_present = [
                character_by_id[item].name
                for item in shot.character_ids
                if item in character_by_id
            ]
            selected_location = location_by_id.get(shot.location_id)
            if selected_location is None:
                blockers.append(
                    f"{shot.entity_id} references unknown location {shot.location_id}."
                )
                selected_location = normalized_locations[0]
            unknown_props = [
                entity_id for entity_id in shot.prop_ids if entity_id not in prop_by_id
            ]
            if unknown_props:
                blockers.append(
                    f"{shot.entity_id} references unknown props: "
                    f"{', '.join(unknown_props)}."
                )
            shot_reference_ids = [
                entity_id
                for entity_id in [shot.location_id, *shot.prop_ids]
                if entity_id in reference_ids
            ]
            beat = beat_by_sequence.get(shot.scene_beat_sequence)
            dialogue = " ".join(
                item.get("text", "")
                for item in (beat.dialogue if beat else [])
                if item.get("text")
            )
            narration = beat.narration if beat and beat.narration else ""
            scene_prompts.append(
                {
                    "scene_id": shot.entity_id,
                    "sequence_number": shot.sequence,
                    "title": shot.title,
                    "duration_seconds": generation,
                    "start_seconds": start_seconds,
                    "end_seconds": end_seconds,
                    "start_frame": start_seconds * 24,
                    "end_frame": end_seconds * 24,
                    "location": selected_location.name,
                    "location_id": selected_location.entity_id,
                    "prop_ids": [item for item in shot.prop_ids if item in prop_by_id],
                    "reference_asset_ids": shot_reference_ids,
                    "characters_present": characters_present,
                    "dialogue_excerpt": dialogue,
                    "narration_excerpt": narration,
                    "emotional_beat": (
                        beat.emotional_state if beat else shot.story_function
                    ),
                    "video_prompt": shot.prompt,
                    "negative_prompt": ", ".join(
                        [*shot.must_not, negative_style]
                    ).strip(", "),
                    "camera_angles": [
                        {
                            "shot_size": shot.shot_size,
                            "camera_angle": shot.camera_angle,
                            "movement": shot.camera_movement,
                            "lens_mm": shot.lens_mm,
                        }
                    ],
                    "start_frame_description": (
                        f"{shot.action_beats[0].action} "
                        f"Continuity entering: {'; '.join(shot.continuity_in)}"
                    ),
                    "end_frame_description": (
                        f"{shot.action_beats[-1].action} "
                        f"Continuity leaving: {'; '.join(shot.continuity_out)}"
                    ),
                    "editorial_target_duration_seconds": shot.duration_seconds,
                }
            )
            screenplay_scenes.append(
                {
                    "title": shot.title,
                    "dialogue": (
                        [item.model_dump(mode="json") for item in beat.dialogue]
                        if beat
                        else []
                    ),
                    "narration": (
                        [{"id": f"narration_{shot.sequence}", "text": narration}]
                        if narration
                        else []
                    ),
                }
            )
            start_seconds = end_seconds

        request = {
            "project": {
                "project_id": str(project_id),
                "title": title,
                "video_provider_profile": provider_id,
                "fps": 24,
                "total_duration_seconds": start_seconds,
                "total_frames": start_seconds * 24,
                "editorial_target_duration_seconds": (script.total_duration_seconds),
                "character_prompts": [
                    {
                        "character_id": item.entity_id,
                        "name": item.name,
                        "identity_description": item.identity_description,
                        "immutable_traits": item.immutable_traits,
                        "wardrobe_states": item.wardrobe_states,
                    }
                    for item in characters
                ],
                "visual_bible": visual_bible.model_dump(mode="json"),
                "location_bible": [
                    item.model_dump(mode="json") for item in normalized_locations
                ],
                "prop_bible": [
                    item.model_dump(mode="json") for item in normalized_props
                ],
                "reference_assets": reference_assets or [],
                "screenplay": {
                    "version": 1,
                    "title": script.title,
                    "scenes": screenplay_scenes,
                },
                "scene_prompts": scene_prompts,
            },
            "character_bindings": bindings,
            "output": {"aspect_ratio": "16:9", "resolution": "1080p"},
        }
        return VideoServicePackage(
            provider_id=provider_id,
            ready=not blockers,
            blockers=blockers,
            request=request,
            trim_plan=trim_plan,
            target_duration_seconds=script.total_duration_seconds,
            generation_duration_seconds=start_seconds,
        )


class CinematicVideoServiceClient:
    def __init__(
        self,
        runtime: Settings = settings,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        flows_transport: httpx.BaseTransport | None = None,
    ):
        self.settings = runtime
        self.transport = transport
        self.flows_transport = flows_transport
        # Reviews outlast one sync, so they run in the background between polls.
        self._reviews: dict[str, asyncio.Task[dict[str, Any]]] = {}

    def _flows(self) -> ElevenLabsFlows:
        return ElevenLabsFlows(
            self.settings.elevenlabs_api_key or "",
            base_url=self.settings.elevenlabs_base_url,
            transport=self.flows_transport,
        )

    def _headers(self, *, idempotency_key: str | None = None) -> dict[str, str]:
        headers = {"Accept": "application/json"}
        token = service_token(
            self.settings.media_service_token, self.settings.media_service_base_url
        )
        if token:
            headers["Authorization"] = f"Bearer {token}"
        if idempotency_key:
            headers["Idempotency-Key"] = idempotency_key
        return headers

    async def create_job(
        self,
        package: VideoServicePackage,
        *,
        idempotency_key: str,
        keyframes: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Submit a job. ``keyframes`` maps shot IDs to stored first frames."""
        if not package.ready:
            raise ValueError("; ".join(package.blockers))
        if self.settings.cinematic_media_mode == "elevenlabs":
            return await self._create_elevenlabs_job(package, keyframes or {})
        async with httpx.AsyncClient(
            base_url=self.settings.media_service_base_url,
            timeout=self.settings.media_job_timeout_seconds,
            transport=self.transport,
        ) as client:
            response = await client.post(
                "/v1/video-jobs",
                json=package.request,
                headers=self._headers(idempotency_key=idempotency_key),
            )
            response.raise_for_status()
            return response.json()

    async def _create_elevenlabs_job(
        self,
        package: VideoServicePackage,
        keyframes: dict[str, str],
    ) -> dict[str, Any]:
        flows = self._flows()
        scenes = package.request.get("project", {}).get("scene_prompts") or []
        trims = {item.shot_id: item for item in package.trim_plan}
        videos: list[dict[str, Any]] = []
        for scene in scenes:
            scene_id = str(scene["scene_id"])
            segments = trims[scene_id].provider_segments
            for segment_index, seconds in enumerate(segments, start=1):
                prompt = str(scene.get("video_prompt") or "")
                if len(segments) > 1:
                    prompt = (
                        f"{prompt}\n\nThis clip is part {segment_index} of "
                        f"{len(segments)} of one continuous shot. Show only this "
                        "part of the action."
                    )
                videos.append(
                    await self._start_clip(
                        flows,
                        {
                            "scene_id": scene_id,
                            "sequence_number": int(scene.get("sequence_number") or 0),
                            "segment_index": segment_index,
                            "seconds": seconds,
                            "prompt": prompt,
                            "negative_prompt": str(scene.get("negative_prompt") or ""),
                            # Later segments continue the action, so only the first
                            # one starts from the keyframe.
                            "keyframe": (
                                keyframes.get(scene_id) if segment_index == 1 else None
                            ),
                        },
                    )
                )
        return {
            "job_id": f"elevenlabs-{uuid4()}",
            "status": "accepted",
            "status_url": None,
            "provider_videos": videos,
        }

    async def _start_clip(
        self,
        flows: ElevenLabsFlows,
        clip: dict[str, Any],
        *,
        correction: str = "",
    ) -> dict[str, Any]:
        prompt = clip["prompt"]
        if correction:
            prompt = f"{prompt}\n\nCORRECTION FROM REVIEW\n{correction}"
        keyframe = self._keyframe(clip)
        body = video_request(
            model=self.settings.elevenlabs_video_model,
            prompt=prompt,
            duration_seconds=clip["seconds"],
            negative_prompt=clip["negative_prompt"],
            resolution=self.settings.elevenlabs_video_resolution,
            start_frame=(keyframe, "image/png") if keyframe else None,
        )
        video_id = await asyncio.to_thread(flows.create, "video", body)
        return {
            **clip,
            "video_id": video_id,
            "status": "pending",
            "polled_at": time.time(),
        }

    @staticmethod
    def _keyframe(clip: dict[str, Any]) -> bytes | None:
        if not clip.get("keyframe"):
            return None
        return local_cinematic_renderer.resolve_asset(clip["keyframe"]).read_bytes()

    async def _review_scene(
        self, flows: ElevenLabsFlows, clips: list[dict[str, Any]]
    ) -> dict[str, Any]:
        contents = [await self._download_clip(flows, item) for item in clips]
        return await review_clip(
            contents[0]
            if len(contents) == 1
            else await self.concatenate_mp4(contents),
            prompt=clips[0]["prompt"],
            keyframe=self._keyframe(clips[0]),
            settings=self.settings,
        )

    async def _apply_reviews(
        self, flows: ElevenLabsFlows, job_id: str, videos: list[dict[str, Any]]
    ) -> tuple[list[dict[str, Any]], bool]:
        """Review finished scenes, and regenerate a rejected scene once.

        Returns the clips and whether any review is still running. ``reviews`` on a
        clip holds one report per attempt; ``previous`` holds the clips it replaced.
        """
        result: list[dict[str, Any]] = []
        reviewing = False
        for scene_id in dict.fromkeys(item["scene_id"] for item in videos):
            clips = [item for item in videos if item["scene_id"] == scene_id]
            previous = clips[0].get("previous")
            if previous and any(item["status"] == "failed" for item in clips):
                # The retry failed, but the first version is still usable.
                clips = previous
            attempt = int(clips[0].get("attempt") or 1)
            reviews = clips[0].get("reviews") or []
            if (
                len(reviews) >= attempt
                or any(item["status"] != "completed" for item in clips)
                # Jobs submitted before reviews existed have no stored prompt.
                or "prompt" not in clips[0]
            ):
                result.extend(clips)
                continue
            key = f"{job_id}:{scene_id}:{attempt}"
            task = self._reviews.get(key)
            if task is None:
                task = asyncio.create_task(self._review_scene(flows, clips))
                self._reviews[key] = task
            if not task.done():
                reviewing = True
                result.extend(clips)
                continue
            del self._reviews[key]
            try:
                report = task.result()
            except Exception as error:  # noqa: BLE001 - never lose a paid clip
                logger.warning("Clip review skipped for %s: %s", scene_id, error)
                report = {"passed": True, "review_error": type(error).__name__}
            clips = [{**item, "reviews": [*reviews, report]} for item in clips]
            if not report["passed"] and attempt < MAX_CLIP_ATTEMPTS:
                try:
                    retried = []
                    for item in clips:
                        retried.append(
                            await self._start_clip(
                                flows,
                                {
                                    **item,
                                    "attempt": attempt + 1,
                                    "previous": clips,
                                },
                                correction=str(report.get("retry_prompt") or ""),
                            )
                        )
                    clips = retried
                except (ElevenLabsError, OSError, ValueError) as error:
                    logger.warning("Clip retry skipped for %s: %s", scene_id, error)
            result.extend(clips)
        return result, reviewing

    async def status(
        self,
        job_id: str,
        *,
        provider_videos: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        if self.settings.cinematic_media_mode == "elevenlabs":
            return await self._elevenlabs_status(job_id, provider_videos or [])
        async with httpx.AsyncClient(
            base_url=self.settings.media_service_base_url,
            timeout=60,
            transport=self.transport,
        ) as client:
            response = await client.get(
                f"/v1/video-jobs/{job_id}",
                headers=self._headers(),
            )
            response.raise_for_status()
            return response.json()

    async def _elevenlabs_status(
        self,
        job_id: str,
        videos: list[dict[str, Any]],
    ) -> dict[str, Any]:
        if not videos:
            raise ValueError("The video job has no ElevenLabs generation IDs.")
        flows = self._flows()
        snapshots: list[dict[str, Any]] = []
        for item in videos:
            # The project is synced more often than ElevenLabs allows polling.
            due = time.time() - float(item.get("polled_at") or 0) >= VIDEO_POLL_SECONDS
            if item["status"] in {"completed", "failed"} or not due:
                snapshots.append(item)
                continue
            payload = await asyncio.to_thread(flows.get, "video", item["video_id"])
            status = str(payload.get("status") or "unknown")
            snapshots.append(
                {
                    **item,
                    "status": status,
                    "polled_at": time.time(),
                    "error": (
                        {
                            "code": payload.get("failure_reason"),
                            "message": payload.get("error_message"),
                        }
                        if status == "failed"
                        else None
                    ),
                }
            )
        reviewing = False
        if can_review(self.settings):
            snapshots, reviewing = await self._apply_reviews(flows, job_id, snapshots)
        failed = next(
            (item for item in snapshots if item["status"] == "failed"),
            None,
        )
        if failed:
            return {
                "job_id": job_id,
                "status": "failed",
                "error": failed.get("error")
                or {"message": f"ElevenLabs video {failed['video_id']} failed."},
                "provider_videos": snapshots,
            }
        generated = all(item["status"] == "completed" for item in snapshots)
        complete = generated and not reviewing
        scenes: list[dict[str, Any]] = []
        for scene_id in dict.fromkeys(item["scene_id"] for item in snapshots):
            scene_videos = [item for item in snapshots if item["scene_id"] == scene_id]
            scenes.append(
                {
                    "scene_id": scene_id,
                    "sequence_number": scene_videos[0]["sequence_number"],
                    "status": "completed" if complete else "generating_video",
                    "completed_video_asset_id": scene_videos[0]["video_id"]
                    if complete
                    else None,
                    "video_attempts": [
                        {"attempt": index, "critic": report}
                        for index, report in enumerate(
                            scene_videos[0].get("reviews") or [], start=1
                        )
                    ],
                }
            )
        return {
            "job_id": job_id,
            "status": (
                "completed"
                if complete
                else "critic_evaluating"
                if generated
                else "generating_videos"
            ),
            "state_version": 1,
            "scenes": scenes,
            "assets": {
                asset_id: {
                    "asset_id": asset_id,
                    "current_version": 1,
                    "versions": [{"version": 1}],
                }
                for asset_id in (
                    MASTER_ASSET_ID,
                    *(item["video_id"] for item in snapshots),
                )
            },
            "final_video_asset_id": MASTER_ASSET_ID if complete else None,
            "model_versions": {"video": self.settings.elevenlabs_video_model},
            "costs": {},
            "provider_videos": snapshots,
        }

    async def approve_scene(
        self,
        *,
        job_id: str,
        scene_id: str,
        scene_version: int,
        assets: list[dict[str, Any]],
        actor_id: str,
        idempotency_key: str,
        audio_version: int | None = None,
    ) -> dict[str, Any]:
        headers = self._headers(idempotency_key=idempotency_key)
        headers["X-Orpheus-Actor-Id"] = actor_id
        async with httpx.AsyncClient(
            base_url=self.settings.media_service_base_url,
            timeout=60,
            transport=self.transport,
        ) as client:
            response = await client.post(
                f"/v1/video-jobs/{job_id}/scenes/{scene_id}/approve",
                json={
                    "scene_version": scene_version,
                    "assets": assets,
                    "audio_version": audio_version,
                },
                headers=headers,
            )
            response.raise_for_status()
            return response.json()

    async def revise_scene_asset(
        self,
        *,
        job_id: str,
        scene_id: str,
        asset_id: str,
        instruction: str,
        expected_scene_version: int,
        expected_asset_version: int,
        idempotency_key: str,
        reference_image: tuple[bytes, str] | None = None,
    ) -> dict[str, Any]:
        files = None
        if reference_image is not None:
            files = {
                "reference_image": (
                    "revision-reference.png",
                    reference_image[0],
                    reference_image[1],
                )
            }
        async with httpx.AsyncClient(
            base_url=self.settings.media_service_base_url,
            timeout=self.settings.media_job_timeout_seconds,
            transport=self.transport,
        ) as client:
            response = await client.post(
                (
                    f"/v1/video-jobs/{job_id}/scenes/{scene_id}/assets/"
                    f"{asset_id}/revisions"
                ),
                data={
                    "instruction": instruction,
                    "expected_scene_version": expected_scene_version,
                    "expected_asset_version": expected_asset_version,
                },
                files=files,
                headers=self._headers(idempotency_key=idempotency_key),
            )
            response.raise_for_status()
            return response.json()

    async def attach_scene_audio(
        self,
        *,
        job_id: str,
        scene_id: str,
        audio: bytes,
        mime_type: str,
        idempotency_key: str,
    ) -> dict[str, Any]:
        async with httpx.AsyncClient(
            base_url=self.settings.media_service_base_url,
            timeout=self.settings.media_job_timeout_seconds,
            transport=self.transport,
        ) as client:
            response = await client.post(
                f"/v1/video-jobs/{job_id}/scenes/{scene_id}/audio",
                files={"audio": ("scene.wav", audio, mime_type)},
                headers=self._headers(idempotency_key=idempotency_key),
            )
            response.raise_for_status()
            return response.json()

    async def retry_scene_video(
        self,
        *,
        job_id: str,
        scene_id: str,
        instruction: str | None,
        idempotency_key: str,
    ) -> dict[str, Any]:
        async with httpx.AsyncClient(
            base_url=self.settings.media_service_base_url,
            timeout=60,
            transport=self.transport,
        ) as client:
            response = await client.post(
                f"/v1/video-jobs/{job_id}/scenes/{scene_id}/video/retry",
                json={"instruction": instruction},
                headers=self._headers(idempotency_key=idempotency_key),
            )
            response.raise_for_status()
            return response.json()

    async def resume(
        self,
        *,
        job_id: str,
        idempotency_key: str,
    ) -> dict[str, Any]:
        async with httpx.AsyncClient(
            base_url=self.settings.media_service_base_url,
            timeout=60,
            transport=self.transport,
        ) as client:
            response = await client.post(
                f"/v1/video-jobs/{job_id}/resume",
                headers=self._headers(idempotency_key=idempotency_key),
            )
            response.raise_for_status()
            return response.json()

    async def asset(
        self,
        *,
        job_id: str,
        asset_id: str,
        version: int | None = None,
        provider_videos: list[dict[str, Any]] | None = None,
    ) -> tuple[bytes, str]:
        if self.settings.cinematic_media_mode == "elevenlabs":
            return await self._elevenlabs_asset(
                asset_id=asset_id,
                videos=provider_videos or [],
            )
        params = {"version": version} if version else None
        async with httpx.AsyncClient(
            base_url=self.settings.media_service_base_url,
            timeout=self.settings.media_job_timeout_seconds,
            transport=self.transport,
        ) as client:
            response = await client.get(
                f"/v1/video-jobs/{job_id}/assets/{asset_id}",
                params=params,
                headers=self._headers(),
            )
            response.raise_for_status()
            return (
                response.content,
                response.headers.get("content-type", "application/octet-stream"),
            )

    async def _elevenlabs_asset(
        self,
        *,
        asset_id: str,
        videos: list[dict[str, Any]],
    ) -> tuple[bytes, str]:
        selected = (
            sorted(
                videos,
                key=lambda item: (
                    int(item.get("sequence_number") or 0),
                    int(item.get("segment_index") or 0),
                ),
            )
            if asset_id == MASTER_ASSET_ID
            else [item for item in videos if item.get("video_id") == asset_id]
        )
        if not selected:
            raise ValueError("ElevenLabs video asset was not found.")
        flows = self._flows()
        clips: list[bytes] = []
        for item in selected:
            clips.append(await self._download_clip(flows, item))
        if len(clips) == 1:
            return clips[0], "video/mp4"
        content = await self.concatenate_mp4(clips)
        return content, "video/mp4"

    @staticmethod
    async def _download_clip(flows: ElevenLabsFlows, clip: dict[str, Any]) -> bytes:
        # Signed URLs expire, so fetch a fresh one for each download.
        state = await asyncio.to_thread(flows.get, "video", clip["video_id"])
        if state.get("status") != "completed":
            raise ValueError(f"Video {clip['video_id']} is not ready.")
        content, _ = await asyncio.to_thread(flows.download, state)
        return content

    @staticmethod
    async def concatenate_mp4(clips: list[bytes]) -> bytes:
        return await asyncio.to_thread(
            CinematicVideoServiceClient._concatenate_mp4_sync,
            clips,
        )

    @staticmethod
    def _concatenate_mp4_sync(clips: list[bytes]) -> bytes:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise RuntimeError("ffmpeg is required to assemble video clips.")
        with tempfile.TemporaryDirectory(prefix="orpheus-video-") as temp:
            root = Path(temp)
            paths: list[Path] = []
            for index, content in enumerate(clips):
                path = root / f"clip-{index:03d}.mp4"
                path.write_bytes(content)
                paths.append(path)
            manifest = root / "concat.txt"
            manifest.write_text(
                "".join(f"file '{path.as_posix()}'\n" for path in paths),
                encoding="utf-8",
            )
            output = root / "master.mp4"
            command = [
                ffmpeg,
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                manifest.as_posix(),
                "-c",
                "copy",
                "-movflags",
                "+faststart",
                output.as_posix(),
            ]
            completed = subprocess.run(
                command,
                capture_output=True,
                text=True,
                check=False,
            )
            if completed.returncode != 0:
                raise RuntimeError(
                    f"Video clip assembly failed: {completed.stderr[-500:]}"
                )
            return output.read_bytes()


cinematic_video_service_compiler = CinematicVideoServiceCompiler()
cinematic_video_service_client = CinematicVideoServiceClient()
