import pytest

from app.config import Settings
from app.domain.production import (
    GenerationPurpose,
    ShotBeat,
    ShotSpec,
)
from app.integrations.media_service.cinematic_providers import (
    CinematicProviderRegistry,
)


def shot() -> ShotSpec:
    return ShotSpec(
        entity_id="shot_001",
        sequence=1,
        scene_beat_sequence=1,
        title="Threshold",
        story_function="Establish the choice.",
        duration_seconds=6,
        character_ids=["char_protagonist"],
        location_id="loc_primary",
        action_beats=[ShotBeat(at_seconds=0, action="The keeper enters.")],
        shot_size="wide",
        camera_angle="eye level",
        lens_mm=35,
        camera_movement="locked frame",
        lighting="dawn",
        continuity_in=["empty frame"],
        continuity_out=["keeper at the beacon"],
        must=["preserve identity"],
        may_vary=["wind"],
        must_not=["no cuts"],
        prompt="A cinematic shot.",
    )


def registry(**overrides) -> CinematicProviderRegistry:
    return CinematicProviderRegistry(
        Settings(
            _env_file=None, database_url="postgresql+asyncpg://unused", **overrides
        )
    )


def test_unsupported_mode_fails_closed() -> None:
    with pytest.raises(RuntimeError, match="Only CINEMATIC_MEDIA_MODE=elevenlabs"):
        registry(cinematic_media_mode="unsupported").route_video(
            shot(), GenerationPurpose.PREVIEW
        )


def test_media_is_routed_only_to_elevenlabs() -> None:
    value = registry(openai_api_key="llm-key", elevenlabs_api_key="eleven-key")
    configured = {item.provider_id: item.configured for item in value.capabilities()}

    assert configured == {
        "llm_director": True,
        "elevenlabs_image": True,
        "elevenlabs_video": True,
        "elevenlabs_tts": True,
        "sarvam_tts": False,
    }
    route = value.route_video(shot(), GenerationPurpose.FINAL)
    assert route.provider_id == "elevenlabs_video"


def test_older_env_files_that_say_openai_now_use_elevenlabs() -> None:
    value = registry(cinematic_media_mode="openai")
    assert value.settings.cinematic_media_mode == "elevenlabs"


def test_video_fails_closed_without_api_key() -> None:
    with pytest.raises(RuntimeError, match="ELEVENLABS_API_KEY"):
        registry(openai_api_key="llm-key").route_video(
            shot(), GenerationPurpose.FINAL
        )
