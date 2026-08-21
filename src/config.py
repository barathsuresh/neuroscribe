"""Shared config loading: yaml stage configs + .env settings."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIGS_DIR = REPO_ROOT / "configs"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    data_raw_dir: str = "data/raw"
    data_processed_dir: str = "data/processed"
    data_synthetic_dir: str = "data/synthetic"

    kaggle_username: str | None = None
    kaggle_key: str | None = None

    anthropic_api_key: str | None = None
    openai_api_key: str | None = None
    hf_token: str | None = None

    wandb_api_key: str | None = None
    wandb_project: str = "neuroscribe"

    serving_host: str = "0.0.0.0"
    serving_port: int = 8000
    model_path: str | None = None


def load_stage_config(stage: str) -> dict[str, Any]:
    """Load configs/<stage>.yaml as a dict."""
    path = CONFIGS_DIR / f"{stage}.yaml"
    with path.open() as f:
        return yaml.safe_load(f)


settings = Settings()
