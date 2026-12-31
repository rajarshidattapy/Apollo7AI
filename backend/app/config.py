from pydantic import AliasChoices, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    app_env: str = "development"
    app_host: str = "0.0.0.0"
    app_port: int = 8000
    app_name: str = "OrpheusAI Backend"

    # Prefer DATABASE_URL. Or set PGHOST/PGUSER/PGDATABASE(/PGPASSWORD) for Lakebase.
    database_url: str | None = None
    pg_host: str | None = Field(
        default=None, validation_alias=AliasChoices("PGHOST", "pg_host")
    )
    pg_port: int = Field(
        default=5432, validation_alias=AliasChoices("PGPORT", "pg_port")
    )
    pg_database: str = Field(
        default="databricks_postgres",
        validation_alias=AliasChoices("PGDATABASE", "pg_database"),
    )
    pg_user: str | None = Field(
        default=None, validation_alias=AliasChoices("PGUSER", "pg_user")
    )
    pg_password: str | None = Field(
        default=None, validation_alias=AliasChoices("PGPASSWORD", "pg_password")
    )

    # password = native Postgres role password (simplest for MVP)
    # oauth = Databricks service principal + rotating Lakebase tokens
    database_auth_mode: str = "password"
    # None = auto (SSL on for Lakebase hosts / oauth). Set true/false to override.
    database_ssl: bool | None = None

    databricks_host: str | None = None
    databricks_client_id: str | None = None
    databricks_client_secret: str | None = None
    lakebase_endpoint: str | None = Field(
        default=None,
        validation_alias=AliasChoices(
            "LAKEBASE_ENDPOINT", "ENDPOINT_NAME", "lakebase_endpoint"
        ),
    )

    redis_url: str = "redis://localhost:6379/0"

    # --- LLM: any OpenAI-compatible API (script writing, director, analysis) ---
    openai_base_url: str = Field(
        default="https://api.openai.com/v1",
        validation_alias=AliasChoices(
            "OPENAI_BASE_URL", "OPENAI_API_BASE_URL", "openai_base_url"
        ),
    )
    openai_api_key: str | None = None
    openai_model: str = "gpt-5.5"
    # Optional: use a different model for one job. Empty means OPENAI_MODEL.
    openai_reasoning_model: str | None = None
    openai_screenplay_model: str | None = None

    # --- ElevenLabs: images, video and speech ---
    elevenlabs_api_key: str | None = None
    elevenlabs_base_url: str = "https://api.elevenlabs.io"
    elevenlabs_image_model: str = "gemini-3-pro-image"
    elevenlabs_image_resolution: str = "2K"
    elevenlabs_video_model: str = "veo-3.1-fast-generate-001"
    elevenlabs_video_resolution: str = "1080p"
    elevenlabs_dialogue_model: str = "eleven_v3"
    elevenlabs_default_voice_id: str = "JBFqnCBsd6RMkjVDRZzb"
    # Character name -> voice ID.
    elevenlabs_voice_map_json: dict[str, str] = Field(default_factory=dict)

    # --- Sarvam: speech, used only when ElevenLabs speech fails ---
    sarvam_api_key: str | None = None
    sarvam_base_url: str = "https://api.sarvam.ai"
    sarvam_tts_model: str = "bulbul:v3"
    sarvam_language_code: str = "en-IN"
    sarvam_speaker: str = "shubh"
    # Character name -> speaker name.
    sarvam_speaker_map_json: dict[str, str] = Field(default_factory=dict)

    # --- Hosted on Modal ---
    # TRIBE v2 reviews clips for engagement, alongside the LLM critic.
    tribe_url: str | None = None
    tribe_token: str | None = None
    # FaceFusion locks a character's approved face onto shot keyframes.
    facefusion_url: str | None = None
    facefusion_token: str | None = None

    object_storage_endpoint: str | None = None
    object_storage_bucket: str = "orpheus-assets"
    object_storage_access_key: str | None = None
    object_storage_secret_key: str | None = None
    object_storage_local_path: str = "./storage"

    media_service_base_url: str = "http://localhost:8001"
    media_service_token: str | None = None
    media_webhook_secret: str = "dev-webhook-secret"
    audio_service_base_url: str = "http://localhost:8003"
    audio_service_token: str | None = None
    # elevenlabs = call ElevenLabs directly; services = use the media microservices.
    cinematic_media_mode: str = "elevenlabs"
    cinematic_worker_proxy_token: str | None = None
    cinematic_orchestrator_poll_seconds: float = 3.0
    cinematic_orchestrator_max_seconds: int = 1800

    # Character Normalization microservice (local :8003 or Databricks App URL)
    character_service_base_url: str = "http://localhost:8003"
    character_service_token: str | None = None
    character_service_timeout_seconds: float = 60.0

    # Scene / Video Generation Databricks App (or local video service)
    video_service_base_url: str = (
        "https://orpheus-video-dev-7474657240663242.aws.databricksapps.com"
    )
    video_service_token: str | None = None
    video_service_timeout_seconds: float = 120.0

    # Most tokens of earlier-episode facts added to one LLM call.
    kg_context_token_budget: int = Field(default=1200, ge=100)

    director_min_score: float = 7.5
    max_scene_revisions: int = 2
    agent_timeout_seconds: int = 120
    media_job_timeout_seconds: int = 900

    cors_origins: str = "http://localhost:3000,http://127.0.0.1:3000"
    sql_echo: bool = False

    # --- Clerk authentication ---
    # Secret key is required for protected routes (JWKS fetch fallback + SDK).
    clerk_secret_key: str | None = None
    # PEM public JWT key enables networkless RS256 verification (recommended in prod).
    clerk_jwt_key: str | None = None
    # Comma-separated frontend origins allowed in the session token `azp` claim.
    clerk_authorized_parties: str = "http://localhost:3000,http://127.0.0.1:3000"
    # Audience claim allow-list (optional; leave empty to skip aud check).
    clerk_audiences: str = ""
    # Clock skew tolerance for JWT nbf/exp checks (ms).
    clerk_clock_skew_ms: int = 5000

    @field_validator(
        "clerk_secret_key",
        "clerk_jwt_key",
        "character_service_token",
        "video_service_token",
        "media_service_token",
        "openai_api_key",
        "openai_reasoning_model",
        "openai_screenplay_model",
        "elevenlabs_api_key",
        "sarvam_api_key",
        "tribe_url",
        "tribe_token",
        "facefusion_url",
        "facefusion_token",
        mode="before",
    )
    @classmethod
    def _empty_str_to_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("cinematic_media_mode")
    @classmethod
    def _migrate_media_mode(cls, value: str) -> str:
        # Older .env files say "openai", which called media APIs directly.
        return "elevenlabs" if value == "openai" else value

    @field_validator("clerk_jwt_key", mode="before")
    @classmethod
    def _normalize_pem(cls, value: object) -> object:
        if isinstance(value, str):
            return value.replace("\\n", "\n").strip() or None
        return value

    @property
    def reasoning_model(self) -> str:
        return self.openai_reasoning_model or self.openai_model

    @property
    def screenplay_model(self) -> str:
        return self.openai_screenplay_model or self.openai_model

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def clerk_authorized_party_list(self) -> list[str]:
        return [
            p.strip() for p in self.clerk_authorized_parties.split(",") if p.strip()
        ]

    @property
    def clerk_audience_list(self) -> list[str] | None:
        values = [a.strip() for a in self.clerk_audiences.split(",") if a.strip()]
        return values or None

    @property
    def is_production(self) -> bool:
        return self.app_env.lower() in {"production", "prod"}

    @property
    def use_local_storage(self) -> bool:
        return not self.object_storage_endpoint

    @property
    def use_lakebase_oauth(self) -> bool:
        return self.database_auth_mode.lower() == "oauth"

    def validate_auth_settings(self) -> None:
        """Fail fast when production auth is misconfigured."""
        if not self.clerk_secret_key:
            if self.is_production:
                raise RuntimeError(
                    "CLERK_SECRET_KEY is required when APP_ENV=production."
                )
            return

        if self.is_production and not self.clerk_authorized_party_list:
            raise RuntimeError(
                "CLERK_AUTHORIZED_PARTIES must list your frontend origin(s) in production."
            )

        if self.is_production and not self.clerk_jwt_key:
            # Soft requirement: networkless verification is strongly preferred.
            import logging

            logging.getLogger("orpheus.auth").warning(
                "CLERK_JWT_KEY is unset — Backend will fetch JWKS over the network. "
                "Set the PEM public key for networkless verification in production."
            )


settings = Settings()
