"""
Chat model factory.

Models are created on first use and cached, so importing a module that needs
an LLM costs nothing and every node that asks for the same role shares one
client. Each "role" has sensible defaults (temperature / max_tokens) that
match what the Part 5-8 scripts used.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Optional

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel

from pitchprobe import config

ROLE_DEFAULTS: dict[str, dict] = {
    "specialist":       {"temperature": 0.2, "max_tokens": 2048},
    "supervisor":       {"temperature": 0.2, "max_tokens": 512},
    "synth_structured": {"temperature": 0.4, "max_tokens": 2048},
    "synth_narrative":  {"temperature": 0.5, "max_tokens": 600},
    "chat":             {"temperature": 0.3, "max_tokens": 1024},
}


@lru_cache(maxsize=None)
def get_chat_model(
    role: str = "specialist",
    *,
    agent: Optional[str] = None,
    model: Optional[str] = None,
    provider: Optional[str] = None,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    reasoning_effort: Optional[str] = None,
) -> BaseChatModel:
    """
    Return a cached chat model for ``role``; any argument overrides the role default.

    ``agent`` (e.g. "market", "critic", "writer") picks that agent's model from
    config.agent_model() (PITCHPROBE_MODEL_<AGENT> or the free-tier spread);
    an explicit ``model`` wins over it.

    Every model shares one token-bucket rate limiter (Part 9) so parallel agents
    stay under Groq's per-minute request limit. ``reasoning_effort`` is passed
    only for reasoning models (e.g. openai/gpt-oss-120b on Groq).
    """
    from pitchprobe.middleware.rate_limit import get_rate_limiter

    defaults = ROLE_DEFAULTS.get(role, ROLE_DEFAULTS["specialist"])
    name = model or (config.agent_model(agent) if agent else config.DEFAULT_MODEL)
    tokens = defaults["max_tokens"] if max_tokens is None else max_tokens
    extra = {}
    if config.ECONOMY_MODE and agent in config.VERDICT_AGENTS and not reasoning_effort:
        reasoning_effort = "low"  # short verdicts don't need long hidden reasoning
    if config.is_reasoning_model(name):
        # Reasoning tokens count against max_tokens on Groq; leave room for the answer.
        # Low effort reasons briefly, so a verdict agent needs a smaller floor.
        effort = reasoning_effort or config.REASONING_EFFORT
        floor = min(config.REASONING_MIN_TOKENS, 2048) if effort == "low" else config.REASONING_MIN_TOKENS
        tokens = max(tokens, floor)
        extra["reasoning_effort"] = effort
    elif reasoning_effort:
        extra["reasoning_effort"] = reasoning_effort
    provider = provider or config.DEFAULT_PROVIDER
    temp = defaults["temperature"] if temperature is None else temperature
    if provider == "groq":
        # Fits each request under the per-minute token limit (input + max_tokens)
        # and falls back to the other model on a 413. See pitchprobe/token_limits.py.
        from pitchprobe.token_limits import TokenLimitedChatGroq, fallback_for

        return TokenLimitedChatGroq(
            model=name, temperature=temp, max_tokens=tokens,
            rate_limiter=get_rate_limiter(), fallback_model=fallback_for(name),
            # Rate limits and retries are handled in TokenLimitedChatGroq (wait out a
            # per-minute 429, go to Gemini on a daily one). The SDK's own retries would
            # spend requests re-sending calls that cannot succeed today.
            max_retries=0, **extra,
        )
    return init_chat_model(
        name,
        model_provider=provider,
        temperature=temp,
        max_tokens=tokens,
        rate_limiter=get_rate_limiter(),
        **extra,
    )
