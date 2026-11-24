"""Application configuration loaded from environment variables / .env."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "DataPilot"
    secret_key: str = "dev-insecure-secret-change-me"

    app_database_path: Path = Path("data/app.db")
    datasets_database_path: Path = Path("data/datasets.db")

    max_upload_size_mb: int = 20
    preview_page_size: int = 50
    session_https_only: bool = False

    @property
    def max_upload_size_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024


@lru_cache
def get_settings() -> Settings:
    return Settings()
