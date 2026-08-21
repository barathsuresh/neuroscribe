"""Thin wrapper around the NVIDIA NIM OpenAI-compatible API."""

from __future__ import annotations

import os

from dotenv import load_dotenv
from openai import AsyncOpenAI

from src.config import REPO_ROOT

NIM_BASE_URL = "https://integrate.api.nvidia.com/v1"
NIM_MODEL = "nvidia/nemotron-3-ultra-550b-a55b"

_env_loaded = False


def _ensure_env_loaded() -> None:
    global _env_loaded
    if not _env_loaded:
        load_dotenv(REPO_ROOT / ".env")
        _env_loaded = True


def load_api_key() -> str:
    """Return NVIDIA_API_KEY from the environment, loading .env first.

    Raises RuntimeError with a clear message if the key is missing or empty —
    never lets a None/empty key silently reach the API client.
    """
    _ensure_env_loaded()
    api_key = os.getenv("NVIDIA_API_KEY")
    if not api_key:
        raise RuntimeError(
            "NVIDIA_API_KEY is not set. Copy .env.example to .env and set "
            "NVIDIA_API_KEY=<your key> (get one at https://build.nvidia.com)."
        )
    return api_key


def get_client() -> AsyncOpenAI:
    """Build an AsyncOpenAI client pointed at the NVIDIA NIM endpoint."""
    api_key = load_api_key()
    return AsyncOpenAI(base_url=NIM_BASE_URL, api_key=api_key)
