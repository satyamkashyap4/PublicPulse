"""Application configuration for PublicPulse using Pydantic and python-dotenv."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


class Settings(BaseModel):
    """Centralized, environment-driven application settings."""

    app_name: str = "PublicPulse"
    app_tagline: str = "Public Opinion & Survey Intelligence Platform"
    environment: str = Field(default_factory=lambda: os.getenv("APP_ENV", "development"))
    debug: bool = Field(default_factory=lambda: os.getenv("APP_DEBUG", "false").lower() == "true")

    # Paths
    base_dir: Path = BASE_DIR
    data_dir: Path = Field(default_factory=lambda: BASE_DIR / "data")
    uploads_dir: Path = Field(default_factory=lambda: BASE_DIR / "data" / "uploads")
    reports_dir: Path = Field(default_factory=lambda: BASE_DIR / "data" / "reports")
    sample_data_path: Path = Field(default_factory=lambda: BASE_DIR / "data" / "sample_survey.csv")

    # Upload constraints
    max_upload_size_mb: int = Field(default_factory=lambda: int(os.getenv("MAX_UPLOAD_SIZE_MB", "200")))
    allowed_extensions: tuple[str, ...] = (".csv", ".xlsx", ".xls")
    chunk_size_rows: int = Field(default_factory=lambda: int(os.getenv("CHUNK_SIZE_ROWS", "50000")))

    # Database
    database_url: str = Field(
        default_factory=lambda: os.getenv(
            "DATABASE_URL",
            f"sqlite:///{(BASE_DIR / 'data' / 'publicpulse.db').as_posix()}",
        )
    )
    fallback_sqlite_url: str = Field(
        default_factory=lambda: f"sqlite:///{(BASE_DIR / 'data' / 'publicpulse.db').as_posix()}"
    )

    # NLP / Sentiment
    sentiment_model_name: str = Field(
        default_factory=lambda: os.getenv(
            "SENTIMENT_MODEL_NAME",
            "cardiffnlp/twitter-roberta-base-sentiment-latest",
        )
    )
    sentiment_batch_size: int = Field(default_factory=lambda: int(os.getenv("SENTIMENT_BATCH_SIZE", "32")))
    sentiment_max_rows: int = Field(default_factory=lambda: int(os.getenv("SENTIMENT_MAX_ROWS", "2000")))

    # Optional AI insights (OpenAI-compatible)
    llm_api_key: Optional[str] = Field(default_factory=lambda: os.getenv("OPENAI_API_KEY") or None)
    llm_base_url: Optional[str] = Field(default_factory=lambda: os.getenv("OPENAI_BASE_URL") or None)
    llm_model: str = Field(default_factory=lambda: os.getenv("OPENAI_MODEL", "gpt-4o-mini"))

    # Security / optional auth
    auth_enabled: bool = Field(default_factory=lambda: os.getenv("AUTH_ENABLED", "false").lower() == "true")
    secret_key: str = Field(default_factory=lambda: os.getenv("APP_SECRET_KEY", "change-me-in-production"))

    def ensure_directories(self) -> None:
        """Create required runtime directories if they do not exist."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.reports_dir.mkdir(parents=True, exist_ok=True)


settings = Settings()
settings.ensure_directories()
