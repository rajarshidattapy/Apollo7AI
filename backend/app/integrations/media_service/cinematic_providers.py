from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from app.config import Settings, settings
from app.domain.production import GenerationPurpose, ShotSpec
from app.integrations.media_service.elevenlabs_flows import video_durations

VIDEO_PROVIDER_ID = "elevenlabs_video"


class ProviderCapability(BaseModel):
    provider_id: str
    display_name: str
    configured: bool
    input_modalities: list[str]
    supports_human_references: bool
    max_image_references: int = 0
    supports_first_frame: bool = False
    supports_last_frame: bool = False
    supports_native_audio: bool = False
    supports_audio_reference: bool = False
    supports_multi_shot: bool = False
    supported_durations: list[int] = Field(default_factory=list)
    supported_resolutions: list[str] = Field(default_factory=list)
    cost_class: Literal["free", "standard", "premium"]
    role: str
    missing_resources: list[str] = Field(default_factory=list)


class ProviderRoute(BaseModel):
    provider_id: str
    purpose: GenerationPurpose
    reason: str


class CinematicProviderRegistry:
    def __init__(self, runtime: Settings = settings):
        self.settings = runtime

    def capabilities(self) -> list[ProviderCapability]:
        llm = bool(self.settings.openai_api_key)
        elevenlabs = bool(self.settings.elevenlabs_api_key)
        sarvam = bool(self.settings.sarvam_api_key)
        elevenlabs_missing = [] if elevenlabs else ["ELEVENLABS_API_KEY"]
        return [
            ProviderCapability(
                provider_id="llm_director",
                display_name=f"Structured director ({self.settings.reasoning_model})",
                configured=llm,
                input_modalities=["text"],
                supports_human_references=False,
                cost_class="standard",
                role=(
                    "Story development, timed screenplay, production design, "
                    "and continuity contracts."
                ),
                missing_resources=[] if llm else ["OPENAI_API_KEY"],
            ),
            ProviderCapability(
                provider_id="elevenlabs_image",
                display_name=(
                    f"ElevenLabs image ({self.settings.elevenlabs_image_model})"
                ),
                configured=elevenlabs,
                input_modalities=["text", "image"],
                supports_human_references=True,
                max_image_references=10,
                supported_resolutions=["1K", "2K", "4K"],
                cost_class="standard",
                role="Identity portraits, world assets, props, edits, and keyframes.",
                missing_resources=elevenlabs_missing,
            ),
            ProviderCapability(
                provider_id=VIDEO_PROVIDER_ID,
                display_name=(
                    f"ElevenLabs video ({self.settings.elevenlabs_video_model})"
                ),
                configured=elevenlabs,
                input_modalities=["text"],
                supports_human_references=False,
                supports_native_audio=True,
                supported_durations=sorted(
                    video_durations(self.settings.elevenlabs_video_model)
                ),
                supported_resolutions=["720p", "1080p"],
                cost_class="premium",
                role="Cinematic motion with synchronized native audio.",
                missing_resources=elevenlabs_missing,
            ),
            ProviderCapability(
                provider_id="elevenlabs_tts",
                display_name="ElevenLabs text to dialogue",
                configured=elevenlabs,
                input_modalities=["text"],
                supports_human_references=False,
                supports_native_audio=True,
                supported_durations=list(range(1, 301)),
                cost_class="standard",
                role="Narration and character performances.",
                missing_resources=elevenlabs_missing,
            ),
            ProviderCapability(
                provider_id="sarvam_tts",
                display_name="Sarvam text to speech (fallback)",
                configured=sarvam,
                input_modalities=["text"],
                supports_human_references=False,
                supports_native_audio=True,
                supported_durations=list(range(1, 301)),
                cost_class="standard",
                role="Speech when ElevenLabs is unavailable.",
                missing_resources=[] if sarvam else ["SARVAM_API_KEY"],
            ),
        ]

    def route_video(
        self,
        shot: ShotSpec,
        purpose: GenerationPurpose,
        *,
        requires_audio_reference: bool = False,
    ) -> ProviderRoute:
        if self.settings.cinematic_media_mode != "elevenlabs":
            raise RuntimeError("Only CINEMATIC_MEDIA_MODE=elevenlabs is supported.")
        if requires_audio_reference:
            raise RuntimeError("Audio-reference conditioning is not supported.")
        if not self.settings.elevenlabs_api_key:
            raise RuntimeError("ELEVENLABS_API_KEY is required for video generation.")
        return ProviderRoute(
            provider_id=VIDEO_PROVIDER_ID,
            purpose=purpose,
            reason="The shot is routed to the ElevenLabs video API.",
        )


cinematic_provider_registry = CinematicProviderRegistry()
