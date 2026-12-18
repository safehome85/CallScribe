"""Application configuration loaded from environment / .env file."""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
_PLACEHOLDER_KEYS = {"", "your_small_api_key_here", "changeme", "none", "null"}


class Settings(BaseSettings):
    """CallScribe settings.

    Values are read from environment variables and from a `.env` file
    (project root `.env`, then `backend/.env` / cwd `.env` which take priority).
    Missing SMALL_API_KEY is not fatal: STT works locally, and a clear warning
    is logged so the user knows LLM features are disabled.
    """

    model_config = SettingsConfigDict(
        env_file=(PROJECT_ROOT / ".env", PROJECT_ROOT / "backend" / ".env", ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    small_api_key: str = Field(default="")
    small_base_url: str = Field(default="https://ai.skiftrade.kz/v1")
    small_primary_model: str = Field(default="vllm/deepseek-latest")
    small_fallback_model: str = Field(default="vllm/glm-latest")

    callscribe_host: str = Field(default="127.0.0.1")
    callscribe_port: int = Field(default=8765, ge=1, le=65535)
    callscribe_data_dir: Path = Field(
        default_factory=lambda: Path("~/Documents/CallScribe").expanduser()
    )

    whisper_model: str = Field(default="mlx-community/whisper-large-v3-turbo")
    whisper_language: str = Field(default="auto")
    whisper_initial_prompt: str = Field(default="")
    stt_provider: str = Field(default="local")
    parakeet_model: str = Field(default="mlx-community/parakeet-tdt-0.6b-v3")
    groq_api_key: str = Field(default="")
    groq_stt_model: str = Field(default="whisper-large-v3")
    audio_retention_days: int = Field(default=30)

    @field_validator("callscribe_data_dir", mode="before")
    @classmethod
    def _expand_data_dir(cls, value: object) -> Path:
        if value is None or str(value).strip() == "":
            return Path("~/Documents/CallScribe").expanduser()
        return Path(str(value)).expanduser()

    @field_validator("small_api_key", "groq_api_key", mode="before")
    @classmethod
    def _strip_api_key(cls, value: object) -> str:
        if value is None:
            return ""
        return str(value).strip()

    @property
    def has_small_api_key(self) -> bool:
        """True when a non-placeholder API key is configured."""
        return self.small_api_key.strip().lower() not in _PLACEHOLDER_KEYS

    @property
    def has_groq_api_key(self) -> bool:
        """True when a non-placeholder Groq API key is configured."""
        return self.groq_api_key.strip().lower() not in _PLACEHOLDER_KEYS

    def model_post_init(self, __context: object) -> None:
        if not self.has_small_api_key:
            logger.warning(
                "SMALL_API_KEY is not configured: LLM features (live hints, "
                "summary, chat) are disabled. Local speech-to-text still works. "
                "Set SMALL_API_KEY in .env to enable AI features."
            )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()


def mask_api_key(key: str) -> str:
    """Return a masked representation of an API key without leaking the secret."""
    cleaned = (key or "").strip()
    if cleaned.lower() in _PLACEHOLDER_KEYS:
        return ""
    if len(cleaned) <= 8:
        return "****"
    return f"{cleaned[:3]}...{cleaned[-4:]}"


def update_env_file(env_path: Path, updates: dict[str, str]) -> None:
    """Update or append KEY=VALUE pairs in a .env file, preserving other lines."""
    lines: list[str] = []
    if env_path.is_file():
        lines = env_path.read_text(encoding="utf-8").splitlines()

    remaining = {k.upper(): v for k, v in updates.items()}
    new_lines: list[str] = []
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in line:
            new_lines.append(line)
            continue
        key_part = line.split("=", 1)[0].strip().upper()
        if key_part in remaining:
            new_lines.append(f"{key_part}={remaining.pop(key_part)}")
        else:
            new_lines.append(line)

    for key_part, val in remaining.items():
        new_lines.append(f"{key_part}={val}")

    env_path.parent.mkdir(parents=True, exist_ok=True)
    env_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
