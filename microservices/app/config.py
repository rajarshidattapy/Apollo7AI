from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    app_name: str = "OrpheusAI GenAI Microservice"
    app_env: str = "development"
    host: str = "0.0.0.0"
    port: int = 8001
    enable_legacy_scene_api: bool = False

    # Any OpenAI-compatible LLM: base URL + that provider's key + model name.
    openai_api_key: str | None = None
    openai_model: str = "gpt-4o"
    openai_base_url: str = Field(
        default="https://api.openai.com/v1",
        validation_alias=AliasChoices("OPENAI_BASE_URL", "OPENAI_API_BASE_URL"),
    )

    # Image and video generation.
    elevenlabs_api_key: str | None = None
    elevenlabs_base_url: str = "https://api.elevenlabs.io"
    elevenlabs_image_model: str = "gemini-3-pro-image"
    elevenlabs_video_model: str = "veo-3.1-fast-generate-001"


settings = Settings()
