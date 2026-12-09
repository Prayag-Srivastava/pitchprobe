"""
Per-request token limits (Groq TPM)
===================================
Groq counts a request as ``input tokens + max_tokens`` and rejects it with a 413
("Request too large ... on tokens per minute (TPM): Limit 8000, Requested 8094")
when that sum is above the model's per-minute limit. On the free tier that limit
is 8,000 for gpt-oss-120b and gpt-oss-20b, and reasoning models here get
max_tokens >= 4096, so any prompt above ~3,900 tokens fails: a specialist re-run
with several search results in its history, a large synthesis prompt, and so on.

``TokenLimitedChatGroq`` fits every request under the limit before sending it:

1. Estimate the input tokens (messages + tool schemas).
2. Lower max_tokens to what is left (never below a floor that leaves a reasoning
   model room to answer); use reasoning_effort="low" when the room is tight.
3. If even the floor does not fit, shorten the oldest tool results first, then
   the middle of long messages, keeping the system prompt, the task and the
   latest tool results intact.
4. If Groq still answers 413, learn the real limit and how far off the estimate
   was from the error text, refit and retry once, then retry on the fallback
   model (big <-> small) before giving up.

Set PITCHPROBE_TPM_LIMIT to your tier's limit (0 turns fitting off).
"""

from __future__ import annotations

import json
import os
import re
import threading
from typing import Any, Iterator, Optional

from langchain_core.messages import BaseMessage, ToolMessage
from langchain_groq import ChatGroq
from pydantic import Field

from pitchprobe import config

DEFAULT_TPM_LIMIT = int(os.getenv("PITCHPROBE_TPM_LIMIT", "8000"))
SAFETY = 0.92            # aim below the limit; the estimate is approximate
CHARS_PER_TOKEN = 3.2     # conservative for JSON-heavy prompts
MIN_OUTPUT_REASONING = 1536
MIN_OUTPUT = 512
TIGHT_OUTPUT = 2500       # below this, ask a reasoning model to think less
TRIM_MARK = "\n...[trimmed to fit the model's token limit]...\n"

_413 = re.compile(r"Limit\s+(\d+),\s*Requested\s+(\d+)")

# What each model taught us at runtime: {model: limit} and {model: real/estimated ratio}.
_learned_limit: dict[str, int] = {}
_learned_ratio: dict[str, float] = {}
_lock = threading.Lock()


# ------------------------------------------------------------------ estimates

def _content_chars(content: Any) -> int:
    if isinstance(content, str):
        return len(content)
    if isinstance(content, list):
        return sum(_content_chars(c.get("text", c) if isinstance(c, dict) else c) for c in content)
    return len(str(content))


def _message_chars(msg: BaseMessage) -> int:
    n = _content_chars(msg.content) + 16
    for tc in getattr(msg, "tool_calls", None) or []:
        n += len(tc.get("name", "")) + len(json.dumps(tc.get("args", {}), default=str)) + 16
    return n


def estimate_tokens(messages: list[BaseMessage], tools: Any = None, model: str | None = None) -> int:
    chars = sum(_message_chars(m) for m in messages)
    if tools:
        chars += len(json.dumps(tools, default=str))
    est = int(chars / CHARS_PER_TOKEN) + 8
    return int(est * _learned_ratio.get(model or "", 1.0))


def tpm_limit_for(model: str | None, default: int | None = None) -> int:
    default = DEFAULT_TPM_LIMIT if default is None else default
    learned = _learned_limit.get(model or "")
    return min(default, learned) if (learned and default) else (learned or default)


def is_request_too_large(exc: BaseException) -> bool:
    if getattr(exc, "status_code", None) == 413:
        return True
    text = str(exc)
    return "Request too large" in text or ("413" in text and "tokens" in text)


def learn_from_413(model: str, exc: BaseException, sent_max_tokens: int, estimated_input: int) -> None:
    """Record the real limit, and how far off our input estimate was, from Groq's error text."""
    m = _413.search(str(exc))
    if not m:
        with _lock:  # no numbers: be 15% more pessimistic next time
            _learned_ratio[model] = _learned_ratio.get(model, 1.0) * 1.15
        return
    limit, requested = int(m.group(1)), int(m.group(2))
    real_input = max(requested - sent_max_tokens, 1)
    with _lock:
        _learned_limit[model] = limit
        if estimated_input > 0:
            ratio = real_input / (estimated_input / _learned_ratio.get(model, 1.0))
            _learned_ratio[model] = max(_learned_ratio.get(model, 1.0), min(ratio * 1.05, 3.0))


def reset_learned() -> None:
    with _lock:
        _learned_limit.clear()
        _learned_ratio.clear()


# ------------------------------------------------------------------ trimming

def _shorten(text: str, keep: int) -> str:
    if len(text) <= keep + len(TRIM_MARK):
        return text
    head = max(keep * 2 // 3, 0)
    tail = max(keep - head, 0)
    return text[:head] + TRIM_MARK + (text[-tail:] if tail else "")


def _with_content(msg: BaseMessage, content: str) -> BaseMessage:
    return msg.model_copy(update={"content": content})


def trim_messages_to(messages: list[BaseMessage], target_tokens: int, tools: Any = None,
                     model: str | None = None, keep_last_tools: int = 2) -> list[BaseMessage]:
    """
    Shorten ``messages`` until their estimate is <= target_tokens.
    Order: older tool results, then the latest ones, then long human/AI text
    (middle removed). The first message (system prompt or task) is kept whole
    unless nothing else is left to cut.
    """
    msgs = list(messages)

    def over() -> int:
        return estimate_tokens(msgs, tools, model) - target_tokens

    if over() <= 0:
        return msgs
    tool_idx = [i for i, m in enumerate(msgs) if isinstance(m, ToolMessage)]
    older, latest = tool_idx[:-keep_last_tools] if keep_last_tools else tool_idx, \
        tool_idx[-keep_last_tools:] if keep_last_tools else []
    other_idx = [i for i, m in enumerate(msgs) if not isinstance(m, ToolMessage) and i != 0]

    ratio = _learned_ratio.get(model or "", 1.0)
    for group, floor in ((older, 200), (latest, 600), (other_idx, 800), ([0], 1500)):
        for i in group:
            excess = over()
            if excess <= 0:
                return msgs
            text = msgs[i].content if isinstance(msgs[i].content, str) else str(msgs[i].content)
            cut_chars = int(excess * CHARS_PER_TOKEN / ratio) + 64
            keep = max(len(text) - cut_chars, floor)
            if keep < len(text):
                msgs[i] = _with_content(msgs[i], _shorten(text, keep))
    return msgs


def fit_request(messages: list[BaseMessage], kwargs: dict, *, model: str, default_max_tokens: int | None,
                limit: int, reasoning: bool) -> tuple[list[BaseMessage], dict, int]:
    """Return (messages, kwargs, estimated_input) that fit ``limit``; kwargs gets max_tokens set."""
    kwargs = dict(kwargs)
    if not limit:
        return messages, kwargs, estimate_tokens(messages, kwargs.get("tools"), model)
    budget = int(limit * SAFETY)
    want = kwargs.get("max_tokens") or default_max_tokens or 2048
    floor = min(want, MIN_OUTPUT_REASONING if reasoning else MIN_OUTPUT)
    tools = kwargs.get("tools")
    est = estimate_tokens(messages, tools, model)
    if est + floor > budget:
        messages = trim_messages_to(messages, budget - floor, tools, model)
        est = estimate_tokens(messages, tools, model)
    out = max(min(want, budget - est), floor)
    kwargs["max_tokens"] = out
    if reasoning and out < TIGHT_OUTPUT:
        kwargs["reasoning_effort"] = "low"
    return messages, kwargs, est


# ------------------------------------------------------------------ the model

def fallback_for(model: str) -> Optional[str]:
    if model == config.SMALL_MODEL and config.BIG_MODEL != model:
        return config.BIG_MODEL
    if model != config.SMALL_MODEL:
        return config.SMALL_MODEL
    return None


class TokenLimitedChatGroq(ChatGroq):
    """ChatGroq that fits each request under the TPM limit and recovers from 413s."""

    tpm_limit: int = Field(default_factory=lambda: DEFAULT_TPM_LIMIT)
    fallback_model: Optional[str] = None

    # -- helpers
    def _fit(self, messages, kwargs, model: str | None = None):
        model = model or self.model_name
        return fit_request(
            messages, kwargs, model=model, default_max_tokens=self.max_tokens,
            limit=tpm_limit_for(model, self.tpm_limit), reasoning=config.is_reasoning_model(model),
        )

    def _fallback(self) -> Optional["TokenLimitedChatGroq"]:
        name = self.fallback_model
        if not name or name == self.model_name:
            return None
        # Same client settings and limit; no further fallback from the fallback.
        return self.model_copy(update={"model_name": name, "fallback_model": None})

    def _attempts(self):
        yield self
        fb = self._fallback()
        if fb is not None:
            yield fb

    # -- sync
    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        last: BaseException | None = None
        for target in self._attempts():
            for _ in range(2):  # fit, and refit once with what a 413 taught us
                msgs, kw, est = target._fit(messages, kwargs)
                try:
                    return ChatGroq._generate(target, msgs, stop=stop, run_manager=run_manager, **kw)
                except Exception as e:
                    if not is_request_too_large(e):
                        raise
                    last = e
                    learn_from_413(target.model_name, e, kw["max_tokens"], est)
        raise last  # type: ignore[misc]

    def _stream(self, messages, stop=None, run_manager=None, **kwargs) -> Iterator:
        last: BaseException | None = None
        for target in self._attempts():
            for _ in range(2):
                msgs, kw, est = target._fit(messages, kwargs)
                gen = ChatGroq._stream(target, msgs, stop=stop, run_manager=run_manager, **kw)
                try:
                    first = next(gen)
                except StopIteration:
                    return
                except Exception as e:
                    if not is_request_too_large(e):
                        raise
                    last = e
                    learn_from_413(target.model_name, e, kw["max_tokens"], est)
                    continue
                yield first
                yield from gen
                return
        raise last  # type: ignore[misc]

    # -- async
    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        last: BaseException | None = None
        for target in self._attempts():
            for _ in range(2):
                msgs, kw, est = target._fit(messages, kwargs)
                try:
                    return await ChatGroq._agenerate(target, msgs, stop=stop, run_manager=run_manager, **kw)
                except Exception as e:
                    if not is_request_too_large(e):
                        raise
                    last = e
                    learn_from_413(target.model_name, e, kw["max_tokens"], est)
        raise last  # type: ignore[misc]

    async def _astream(self, messages, stop=None, run_manager=None, **kwargs):
        last: BaseException | None = None
        for target in self._attempts():
            for _ in range(2):
                msgs, kw, est = target._fit(messages, kwargs)
                gen = ChatGroq._astream(target, msgs, stop=stop, run_manager=run_manager, **kw)
                try:
                    first = await gen.__anext__()
                except StopAsyncIteration:
                    return
                except Exception as e:
                    if not is_request_too_large(e):
                        raise
                    last = e
                    learn_from_413(target.model_name, e, kw["max_tokens"], est)
                    continue
                yield first
                async for chunk in gen:
                    yield chunk
                return
        raise last  # type: ignore[misc]


__all__ = [
    "TokenLimitedChatGroq", "estimate_tokens", "fit_request", "trim_messages_to",
    "is_request_too_large", "learn_from_413", "tpm_limit_for", "fallback_for", "reset_learned",
]
