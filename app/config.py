"""Application configuration loaded from environment variables / .env."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "DataPilot"
    # Signs the session cookie. If unset, a random key is generated at startup
    # (sessions then end whenever the server restarts).
    secret_key: SecretStr = SecretStr("")

    app_database_path: Path = Path("data/app.db")
    datasets_database_path: Path = Path("data/datasets.db")

    max_upload_size_mb: int = 20
    preview_page_size: int = 50
    session_https_only: bool = False
    session_ttl_hours: int = Field(default=12, ge=1, le=24 * 30)

    # --- Login and registration throttling ---------------------------------------
    login_max_failures_per_account: int = Field(default=5, ge=1)
    login_max_failures_per_address: int = Field(default=20, ge=1)
    login_window_minutes: int = Field(default=15, ge=1)
    registrations_per_address_per_hour: int = Field(default=10, ge=1)

    # --- AI analyst (natural language -> SQL) -------------------------------------
    # Without a key the app still works; the analysis page explains that AI is off.
    anthropic_api_key: SecretStr = SecretStr("")
    anthropic_model: str = "claude-opus-5-5"
    # Effort controls how much the model reasons before answering (low/medium/high/xhigh/max).
    ai_effort: str = "low"
    ai_max_tokens: int = Field(default=16000, ge=256)
    ai_timeout_seconds: float = Field(default=60.0, gt=0)
    # Server-side fallback: if a safety classifier declines a request, the API may re-run it
    # on a recommended fallback model. On by default. Switch off (AI_SERVER_FALLBACK=false)
    # when every answer must come from the configured model, as in the evaluation harness.
    ai_server_fallback: bool = True
    # How many times a rejected or failing query is sent back to the AI for correction.
    ai_max_corrections: int = Field(default=2, ge=0, le=5)
    # Rows from the query result included in the explanation prompt.
    ai_explanation_rows: int = Field(default=50, ge=1, le=500)

    # --- Read-only query execution ------------------------------------------------
    query_max_rows: int = Field(default=500, ge=1, le=10_000)
    query_timeout_seconds: float = Field(default=5.0, gt=0, le=60)
    max_question_length: int = Field(default=1000, ge=10)

    @property
    def max_upload_size_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024

    @property
    def ai_configured(self) -> bool:
        return bool(self.anthropic_api_key.get_secret_value().strip())


@lru_cache
def get_settings() -> Settings:
    return Settings()
