"""
Free-tier resilience: wait out short rate limits, fall back to Gemini for the rest
==================================================================================
Groq's free tier has two kinds of 429:

* per-minute (TPM / RPM): clears in seconds. Waiting ``retry-after`` and sending
  the same request again is the cheapest fix.
* per-day (TPD / RPD): does not clear until the next day. Waiting is pointless,
  so the call goes to the fallback model (Gemini) straight away, and the Groq
  model is marked exhausted so later calls skip it without spending a request.

The same fallback is used when Groq refuses a request it will never accept from
this client: 5xx / over capacity, a retired model, or a malformed tool call the
model produced (``tool_use_failed``).

Every switch emits a ``model_fallback`` event so the live feed can show
"switched to Gemini" next to the agent.
"""

from __future__ import annotations

import re
import threading
import time
from functools import lru_cache
from typing import Any, Callable, Optional

from pitchprobe import config

# ------------------------------------------------------------------ error classification

_RETRY_IN = re.compile(r"try again in\s+(?:(\d+)h)?\s*(?:(\d+)m(?!s))?\s*(?:([\d.]+)s)?\s*(?:([\d.]+)ms)?", re.I)
_DAILY = re.compile(r"per day|\bTPD\b|\bRPD\b|daily", re.I)
_REFUSED = re.compile(
    r"tool_use_failed|failed to call a function|output_parse_failed|json_validate_failed|"
    r"tool call validation failed|did not match schema|"
    r"model_decommissioned|decommissioned|model_not_found|does not exist|over capacity|"
    r"service unavailable|internal server error",
    re.I,
)


def status_of(exc: BaseException) -> Optional[int]:
    code = getattr(exc, "status_code", None)
    if code is None:
        code = getattr(getattr(exc, "response", None), "status_code", None)
    return code if isinstance(code, int) else None


def is_rate_limited(exc: BaseException) -> bool:
    if status_of(exc) == 429:
        return True
    text = str(exc)
    return "rate_limit_exceeded" in text and "Request too large" not in text


def is_daily_limit(exc: BaseException) -> bool:
    return is_rate_limited(exc) and bool(_DAILY.search(str(exc)))


def retry_after_seconds(exc: BaseException) -> Optional[float]:
    """Seconds until the limit clears, from the retry-after header or Groq's 'try again in 1m2.5s'."""
    headers = getattr(getattr(exc, "response", None), "headers", None) or {}
    try:
        raw = headers.get("retry-after")
        if raw is not None:
            return float(raw)
    except (TypeError, ValueError, AttributeError):
        pass
    m = _RETRY_IN.search(str(exc))
    if not m or not any(m.groups()):
        return None
    h, mi, s, ms = m.groups()
    return int(h or 0) * 3600 + int(mi or 0) * 60 + float(s or 0) + float(ms or 0) / 1000


def is_refused(exc: BaseException) -> bool:
    """Errors a retry on the same Groq model will not fix (rate limits are handled separately)."""
    code = status_of(exc)
    if code is not None and (code >= 500 or code in (498, 404)):
        return True
    if type(exc).__name__ in ("APIConnectionError", "APITimeoutError", "InternalServerError"):
        return True
    return bool(_REFUSED.search(str(exc)))


_UNAVAILABLE = re.compile(
    r"model_not_found|does not exist|do not have access|not have access|model_permission|"
    r"permission_blocked|decommissioned|not available|terms acceptance|requires terms",
    re.I,
)


def is_model_unavailable(exc: BaseException) -> bool:
    """The account can't use this model at all (not on its plan, retired, terms not accepted)."""
    if is_rate_limited(exc):
        return False
    code = status_of(exc)
    if code in (403, 404):
        return True
    return code in (None, 400) and bool(_UNAVAILABLE.search(str(exc)))


def should_fall_back(exc: BaseException) -> bool:
    return is_rate_limited(exc) or is_refused(exc) or is_model_unavailable(exc)


def short_reason(exc: BaseException) -> str:
    if is_daily_limit(exc):
        return "daily limit reached"
    if is_rate_limited(exc):
        return "rate limit reached"
    code = status_of(exc)
    if code and code >= 500:
        return f"provider error {code}"
    text = str(exc)
    if "decommissioned" in text or "not_found" in text or "does not exist" in text:
        return "model unavailable"
    if ("tool_use_failed" in text or "failed to call a function" in text
            or "tool call validation failed" in text or "did not match schema" in text):
        return "malformed tool call"
    return type(exc).__name__


# ------------------------------------------------------------------ exhausted models

_exhausted: dict[str, float] = {}   # model -> unix time until which it is skipped
_lock = threading.Lock()
DEFAULT_DAILY_COOLDOWN = 3600.0     # re-try a daily-limited model after an hour when Groq gives no time


def mark_exhausted(model: str, seconds: Optional[float]) -> None:
    with _lock:
        _exhausted[model] = time.time() + (seconds if seconds and seconds > 0 else DEFAULT_DAILY_COOLDOWN)


def is_exhausted(model: str) -> bool:
    with _lock:
        until = _exhausted.get(model)
        if until is None:
            return False
        if until <= time.time():
            _exhausted.pop(model, None)
            return False
        return True


_unavailable: set[str] = set()   # models this account can't use: skipped for the life of the process


def mark_unavailable(model: str) -> None:
    with _lock:
        _unavailable.add(model)


def is_unavailable(model: str) -> bool:
    with _lock:
        return model in _unavailable


def reset_exhausted() -> None:
    with _lock:
        _exhausted.clear()
        _unavailable.clear()
        _announced.clear()


# ------------------------------------------------------------------ fallback model

_factory_override: Optional[Callable[[int | None, float | None], Any]] = None


def set_fallback_factory(factory: Optional[Callable[[int | None, float | None], Any]]) -> None:
    """Tests: replace the Gemini client with a fake. ``None`` restores the default."""
    global _factory_override
    _factory_override = factory
    _gemini.cache_clear()


def fallback_available() -> bool:
    if not config.FALLBACK_ENABLED or not config.FALLBACK_MODEL:
        return False
    if _factory_override is not None:
        return True
    import os

    if config.FALLBACK_PROVIDER in ("google_genai", "google", "gemini"):
        return bool(os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"))
    return True


@lru_cache(maxsize=1)
def _fallback_rate_limiter():
    from langchain_core.rate_limiters import InMemoryRateLimiter

    return InMemoryRateLimiter(requests_per_second=config.FALLBACK_RPS, check_every_n_seconds=0.1,
                               max_bucket_size=2)


@lru_cache(maxsize=16)
def _gemini(max_tokens: int | None, temperature: float | None):
    from langchain.chat_models import init_chat_model

    kwargs: dict[str, Any] = {"rate_limiter": _fallback_rate_limiter(), "max_retries": 2}
    if max_tokens:
        kwargs["max_tokens"] = max_tokens
    if temperature is not None:
        kwargs["temperature"] = temperature
    return init_chat_model(config.FALLBACK_MODEL, model_provider=config.FALLBACK_PROVIDER, **kwargs)


def fallback_model(max_tokens: int | None = None, temperature: float | None = None):
    if _factory_override is not None:
        return _factory_override(max_tokens, temperature)
    return _gemini(max_tokens, temperature)


def translate_tool_choice(choice: Any) -> Any:
    """OpenAI/Groq tool_choice -> the forms langchain-google-genai accepts."""
    if isinstance(choice, dict):
        fn = choice.get("function") or {}
        return fn.get("name") or "any"
    return choice


def bound_fallback(kwargs: dict, max_tokens: int | None, temperature: float | None):
    """The fallback model with the same tools / tool_choice the Groq request carried."""
    llm = fallback_model(max_tokens, temperature)
    tools = kwargs.get("tools")
    if tools:
        choice = translate_tool_choice(kwargs.get("tool_choice"))
        llm = llm.bind_tools(tools, **({"tool_choice": choice} if choice not in (None, "auto") else {}))
    return llm


# ------------------------------------------------------------------ live-feed event

_announced: set[tuple] = set()


def _run_context() -> tuple[Optional[str], Optional[str]]:
    try:
        from langgraph.config import get_config

        cfg = get_config()
    except Exception:
        return None, None
    meta = cfg.get("metadata") or {}
    thread = (cfg.get("configurable") or {}).get("thread_id") or meta.get("thread_id")
    return meta.get("langgraph_node"), thread


def _agent_from_node(node: Optional[str]) -> Optional[str]:
    if not node:
        return None
    if node.endswith("_specialist"):
        return node[: -len("_specialist")]
    return {"synthesizer": "writer"}.get(node, node)


def announce_fallback(from_model: str, exc: BaseException | None, reason: str | None = None,
                      to_model: str | None = None) -> None:
    """Emit one ``model_fallback`` event per (run, agent, model) into the live stream."""
    node, thread = _run_context()
    key = (thread, node, from_model)
    with _lock:
        if key in _announced:
            return
        _announced.add(key)
    event = {
        "event": "model_fallback",
        "agent": _agent_from_node(node),
        "node": node,
        "from_model": from_model,
        "to_model": to_model or config.FALLBACK_MODEL,
        "reason": reason or (short_reason(exc) if exc is not None else "fallback"),
        "detail": str(exc)[:500] if exc is not None else "",
    }
    try:
        from langgraph.config import get_stream_writer

        get_stream_writer()(event)
    except Exception:
        print(f"   [{event['agent'] or 'model'}] {from_model}: {event['reason']}, switched to {event['to_model']}")


__all__ = [
    "announce_fallback", "bound_fallback", "fallback_available", "fallback_model", "is_daily_limit",
    "is_exhausted", "is_model_unavailable", "is_unavailable", "mark_unavailable", "is_rate_limited", "is_refused", "mark_exhausted", "reset_exhausted",
    "retry_after_seconds", "set_fallback_factory", "short_reason", "should_fall_back",
    "translate_tool_choice",
]
