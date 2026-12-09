"""Environment-driven settings for the API layer (Part 15: environment management)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

load_dotenv()


def _default_sqlite() -> str:
    try:
        from pitchprobe import config

        return config.CHECKPOINT_DB
    except ImportError:
        return "pitchprobe_checkpoints.db"


@dataclass(frozen=True)
class Settings:
    # Postgres for LangGraph checkpoints. Empty -> local SQLite file (dev only).
    database_url: str = field(default_factory=lambda: os.getenv("DATABASE_URL", ""))
    # Default: the same file the CLI scripts use (ai-service/pitchprobe_checkpoints.db), whatever the cwd.
    sqlite_path: str = field(default_factory=lambda: os.getenv("CHECKPOINT_SQLITE_PATH") or _default_sqlite())
    # Shared secret the Express backend sends in X-Internal-Key. Empty disables the check (dev only).
    internal_api_key: str = field(default_factory=lambda: os.getenv("AI_SERVICE_API_KEY", ""))
    # Model for the post-analysis Q&A chat. GUESS: same Groq model the agents use.
    chat_model: str = field(default_factory=lambda: os.getenv("CHAT_MODEL", "groq:llama-3.3-70b-versatile"))
    chat_history_window: int = field(default_factory=lambda: int(os.getenv("CHAT_HISTORY_WINDOW", "20")))
    max_upload_mb: int = field(default_factory=lambda: int(os.getenv("MAX_UPLOAD_MB", "25")))


settings = Settings()
