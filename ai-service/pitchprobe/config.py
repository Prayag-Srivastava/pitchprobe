"""
Central configuration for the PitchProbe agent service.

Every value can be overridden with an environment variable (or a line in
ai-service/.env). Relative paths are resolved against the ai-service/
directory so the service behaves the same no matter where it is started from.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

SERVICE_DIR = Path(__file__).resolve().parent.parent  # .../ai-service

load_dotenv(SERVICE_DIR / ".env")
load_dotenv()  # also honour a .env in the current working directory


def _path(env_name: str, default: str) -> str:
    raw = os.getenv(env_name, default)
    p = Path(raw)
    return str(p if p.is_absolute() else SERVICE_DIR / p)


# --- LLM -------------------------------------------------------------------
DEFAULT_MODEL = os.getenv("PITCHPROBE_MODEL", "llama-3.3-70b-versatile")
DEFAULT_PROVIDER = os.getenv("PITCHPROBE_MODEL_PROVIDER", "groq")

# --- RAG -------------------------------------------------------------------
EMBEDDING_MODEL = os.getenv("PITCHPROBE_EMBEDDING_MODEL", "models/gemini-embedding-001")
CHROMA_DIR = _path("PITCHPROBE_CHROMA_DIR", "chroma_db_advanced")
# Chroma distance threshold: chunks with a distance above this are too weak.
SCORE_THRESHOLD = float(os.getenv("PITCHPROBE_SCORE_THRESHOLD", "0.85"))

# --- Web search ------------------------------------------------------------
WEB_SEARCH_MAX_RESULTS = int(os.getenv("PITCHPROBE_WEB_MAX_RESULTS", "5"))

# --- Persistence -----------------------------------------------------------
CHECKPOINT_DB = _path("PITCHPROBE_CHECKPOINT_DB", "pitchprobe_checkpoints.db")

# --- MCP (Part 11, optional) -----------------------------------------------
# External MCP servers whose tools are added to the agents. Off when both are empty.
# PITCHPROBE_MCP_SERVERS takes inline JSON, PITCHPROBE_MCP_CONFIG a path to a JSON file.
MCP_SERVERS_JSON = os.getenv("PITCHPROBE_MCP_SERVERS", "")
MCP_CONFIG_PATH = _path("PITCHPROBE_MCP_CONFIG", "") if os.getenv("PITCHPROBE_MCP_CONFIG") else ""
