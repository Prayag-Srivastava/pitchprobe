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


def _default_chat_model() -> str:
    """Same model as the agents (PITCHPROBE_MODEL), in init_chat_model's provider:model form."""
    try:
        from pitchprobe import config

        return f"{config.DEFAULT_PROVIDER}:{config.DEFAULT_MODEL}"
    except ImportError:
        return "groq:openai/gpt-oss-120b"


@dataclass(frozen=True)
class Settings:
    # Postgres for LangGraph checkpoints. Empty -> local SQLite file (dev only).
    database_url: str = field(default_factory=lambda: os.getenv("DATABASE_URL", ""))
    # Default: the same file the CLI scripts use (ai-service/pitchprobe_checkpoints.db), whatever the cwd.
    sqlite_path: str = field(default_factory=lambda: os.getenv("CHECKPOINT_SQLITE_PATH") or _default_sqlite())
    # Shared secret the Express backend sends in X-Internal-Key. Empty disables the check (dev only).
    internal_api_key: str = field(default_factory=lambda: os.getenv("AI_SERVICE_API_KEY", ""))
    # Model for the post-analysis Q&A chat. GUESS: same Groq model the agents use.
    chat_model: str = field(default_factory=lambda: os.getenv("CHAT_MODEL") or _default_chat_model())
    chat_history_window: int = field(default_factory=lambda: int(os.getenv("CHAT_HISTORY_WINDOW", "20")))
    # Startup: how many ~5 s waits for Postgres before giving up (~2.5 min by default).
    db_connect_retries: int = field(default_factory=lambda: int(os.getenv("DB_CONNECT_RETRIES", "30")))
    max_upload_mb: int = field(default_factory=lambda: int(os.getenv("MAX_UPLOAD_MB", "25")))


settings = Settings()
