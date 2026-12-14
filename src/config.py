"""Application configuration loaded safely from environment variables."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    """Immutable runtime settings for the multi-agent insurance support system."""

    openai_api_key: Optional[str] = None
    openai_model: str = "gpt-4o-mini"
    insurance_db_path: Path = Path("data/insurance_support.db")
    chroma_db_path: Path = Path("data/chroma_db")
    enable_chromadb: bool = False
    max_iterations: int = 3

    @property
    def has_openai_key(self) -> bool:
        """Return True when a non-empty OpenAI API key is configured."""
        return bool(self.openai_api_key and self.openai_api_key.strip())


def _parse_bool(value: Optional[str], default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def get_settings(env_file: Optional[str | Path] = None) -> Settings:
    """Load environment variables cleanly without import-time side effects.

    Checks ``OPENAI_API_KEY`` first and gracefully falls back to legacy
    ``OPEN_AI_KEY`` if present.
    """
    if env_file is not None:
        load_dotenv(dotenv_path=env_file, override=False)
    else:
        load_dotenv(override=False)

    api_key = os.getenv("OPENAI_API_KEY") or os.getenv("OPEN_AI_KEY")
    if api_key is not None:
        api_key = api_key.strip() or None

    model = (os.getenv("OPENAI_MODEL") or "gpt-4o-mini").strip()
    db_path = Path(os.getenv("INSURANCE_DB_PATH") or "data/insurance_support.db")
    chroma_path = Path(os.getenv("CHROMA_DB_PATH") or "data/chroma_db")
    enable_chroma = _parse_bool(os.getenv("ENABLE_CHROMADB"), default=False)

    max_iter_raw = os.getenv("MAX_ITERATIONS", "3")
    try:
        max_iterations = max(1, int(max_iter_raw))
    except ValueError:
        max_iterations = 3

    return Settings(
        openai_api_key=api_key,
        openai_model=model,
        insurance_db_path=db_path,
        chroma_db_path=chroma_path,
        enable_chromadb=enable_chroma,
        max_iterations=max_iterations,
    )


def configure_logging(level: int = logging.INFO, log_file: Optional[str | Path] = None) -> logging.Logger:
    """Opt-in logging setup (never executed automatically on module import)."""
    logger = logging.getLogger("insurance_support")
    logger.setLevel(level)

    if not logger.handlers:
        formatter = logging.Formatter(
            "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        )
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)

        if log_file is not None:
            log_path = Path(log_file)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            file_handler = logging.FileHandler(log_path, encoding="utf-8")
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)

    return logger
