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
# Groq retired llama-3.3-70b-versatile and llama-3.1-8b-instant on 2026-08-16
# (https://console.groq.com/docs/deprecations). Every model name is read from the
# environment so the next retirement is a .env change, not a code change.
DEFAULT_MODEL = os.getenv("PITCHPROBE_MODEL", "openai/gpt-oss-120b")       # specialists, supervisor, writer
BIG_MODEL = os.getenv("PITCHPROBE_BIG_MODEL", DEFAULT_MODEL)               # review agents
SMALL_MODEL = os.getenv("PITCHPROBE_SMALL_MODEL", "openai/gpt-oss-20b")     # budget fallback
DEFAULT_PROVIDER = os.getenv("PITCHPROBE_MODEL_PROVIDER", "groq")

# Reasoning models (gpt-oss, qwen3, deepseek-r1) think before they answer, and on
# Groq those reasoning tokens count against max_tokens. A small limit (e.g. 512)
# can be used up by reasoning, leaving no room for the tool call or answer, so
# reasoning models get at least REASONING_MIN_TOKENS.
REASONING_PREFIXES = ("openai/gpt-oss", "qwen/qwen3", "deepseek-r1")
REASONING_EFFORT = os.getenv("PITCHPROBE_REASONING_EFFORT", "medium")      # low | medium | high
REASONING_MIN_TOKENS = int(os.getenv("PITCHPROBE_REASONING_MIN_TOKENS", "4096"))


def is_reasoning_model(name: str | None) -> bool:
    return bool(name) and name.startswith(REASONING_PREFIXES)


def _flag(env_name: str, default: bool) -> bool:
    raw = os.getenv(env_name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


# --- Per-agent models (free-tier friendly) ---------------------------------
# Groq's free tier gives EACH model its own daily token quota (about 200k tokens/day
# for gpt-oss-120b, gpt-oss-20b and qwen3.8-27b, see console.groq.com/docs/rate-limits).
# Running every agent on one model burns one quota while the others sit unused, so
# the default spreads the agents across three models. Every agent that calls tools
# (market, risk, team, fact_check) is on a model that supports tool calling on Groq.
#
# Override any agent with PITCHPROBE_MODEL_<AGENT>, e.g. PITCHPROBE_MODEL_CRITIC=openai/gpt-oss-120b.
# With a provider other than groq, every agent uses PITCHPROBE_MODEL unless overridden.
GROQ_120B = "openai/gpt-oss-120b"
GROQ_20B = "openai/gpt-oss-20b"
GROQ_QWEN = "qwen/qwen3.8-27b"

AGENT_MODEL_DEFAULTS: dict[str, str] = {
    "supervisor": GROQ_20B,    # one short structured call
    "market":     GROQ_120B,   # tool-calling specialists
    "risk":       GROQ_120B,
    "team":       GROQ_20B,
    "fact_check": GROQ_QWEN,   # tool calling (check_citations, search_web, execute_python)
    "critic":     GROQ_QWEN,
    "judge":      GROQ_QWEN,
    "debate":     GROQ_20B,    # bull / bear arguments
    "writer":     GROQ_120B,   # synthesizer: the memo's substance
    "editor":     GROQ_20B,
}
AGENTS = tuple(AGENT_MODEL_DEFAULTS)


def agent_model(agent: str) -> str:
    """The model for ``agent``: PITCHPROBE_MODEL_<AGENT>, else the free-tier spread (groq), else DEFAULT_MODEL."""
    override = os.getenv(f"PITCHPROBE_MODEL_{agent.upper()}")
    if override:
        return override
    if DEFAULT_PROVIDER == "groq" and agent in AGENT_MODEL_DEFAULTS:
        return AGENT_MODEL_DEFAULTS[agent]
    return DEFAULT_MODEL


# --- Fallback provider ------------------------------------------------------
# When Groq answers 429 (daily quota used up, or the per-minute limit does not clear
# within RATE_LIMIT_MAX_WAIT seconds) or refuses the request (5xx, over capacity,
# retired model, malformed tool call), the call is retried on Gemini with the same
# messages and tools. Needs GOOGLE_API_KEY (already required for embeddings).
FALLBACK_ENABLED = _flag("PITCHPROBE_FALLBACK", True)
FALLBACK_PROVIDER = os.getenv("PITCHPROBE_FALLBACK_PROVIDER", "google_genai")
FALLBACK_MODEL = os.getenv("PITCHPROBE_FALLBACK_MODEL", "gemini-3.5-flash-lite")  # free tier, 15 requests/min
FALLBACK_RPS = float(os.getenv("PITCHPROBE_FALLBACK_RPS", "0.2"))                 # stay under Gemini's RPM
RATE_LIMIT_MAX_WAIT = float(os.getenv("PITCHPROBE_RATE_LIMIT_MAX_WAIT", "20"))    # seconds to wait out a per-minute 429
RATE_LIMIT_RETRIES = int(os.getenv("PITCHPROBE_RATE_LIMIT_RETRIES", "2"))

# --- Economy mode -----------------------------------------------------------
# On by default, for free API keys. It:
#   * allows at most one revision round, and after it skips re-running the
#     fact-check and critic on the revised reports,
#   * debates at most one contested point, and only when the critic rated the
#     reports below ECONOMY_DEBATE_BELOW (a clear-cut review needs no debate),
#   * uses reasoning_effort="low" for the short verdict agents,
#   * keeps the top 3 web results, each cut to WEB_RESULT_MAX_CHARS.
# ECONOMY_MODE=false restores the full review loop.
ECONOMY_MODE = _flag("ECONOMY_MODE", _flag("PITCHPROBE_ECONOMY_MODE", True))
ECONOMY_DEBATE_BELOW = int(os.getenv("PITCHPROBE_ECONOMY_DEBATE_BELOW", "8"))
VERDICT_AGENTS = ("supervisor", "critic", "judge")

# --- RAG -------------------------------------------------------------------
EMBEDDING_MODEL = os.getenv("PITCHPROBE_EMBEDDING_MODEL", "models/gemini-embedding-001")
CHROMA_DIR = _path("PITCHPROBE_CHROMA_DIR", "chroma_db_advanced")
# Chroma distance threshold: chunks with a distance above this are too weak.
SCORE_THRESHOLD = float(os.getenv("PITCHPROBE_SCORE_THRESHOLD", "0.85"))

# --- Web search ------------------------------------------------------------
WEB_SEARCH_MAX_RESULTS = int(os.getenv("PITCHPROBE_WEB_MAX_RESULTS", "3" if ECONOMY_MODE else "5"))
# Each result's text is cut to this many characters before it reaches a model.
WEB_RESULT_MAX_CHARS = int(os.getenv("PITCHPROBE_WEB_RESULT_MAX_CHARS", "1200" if ECONOMY_MODE else "4000"))

# --- Persistence -----------------------------------------------------------
CHECKPOINT_DB = _path("PITCHPROBE_CHECKPOINT_DB", "pitchprobe_checkpoints.db")

# --- MCP (Part 11, optional) -----------------------------------------------
# External MCP servers whose tools are added to the agents. Off when both are empty.
# PITCHPROBE_MCP_SERVERS takes inline JSON, PITCHPROBE_MCP_CONFIG a path to a JSON file.
MCP_SERVERS_JSON = os.getenv("PITCHPROBE_MCP_SERVERS", "")
MCP_CONFIG_PATH = _path("PITCHPROBE_MCP_CONFIG", "") if os.getenv("PITCHPROBE_MCP_CONFIG") else ""


def max_tokens_for(n: int, model: str | None = None) -> int:
    """max_tokens for ``model`` (default: DEFAULT_MODEL), raised to REASONING_MIN_TOKENS for reasoning models."""
    return max(n, REASONING_MIN_TOKENS) if is_reasoning_model(model or DEFAULT_MODEL) else n
