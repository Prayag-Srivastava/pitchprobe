"""
Token usage + cost tracking (Part 9)
====================================
Two layers:

* CostTracker, a LangChain callback handler. Put it in the graph's run config
  (`config={"callbacks": [tracker]}`) and it sees EVERY chat model call in the
  run, including calls made inside create_agent sub-agents. It sums
  usage_metadata per model and prices it with PRICES_PER_MTOK.

* TokenBudgetMiddleware, an agent middleware. It reads usage_metadata off each
  AIMessage after the model call (after_model), and if the agent's own
  token count passes its budget it jumps to the end of the agent loop instead
  of letting a runaway tool loop burn money.

The active tracker is kept in a ContextVar so middleware and nodes can read it
without threading it through every function.
"""

from __future__ import annotations

import os
import threading
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Optional

from langchain.agents.middleware import AgentMiddleware, AgentState, hook_config
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage
from langchain_core.outputs import LLMResult

# USD per 1M tokens (input, output). Groq list prices from console.groq.com/docs/models
# (Dec 2026); override with PITCHPROBE_PRICE_<MODEL>=in,out, e.g.
# PITCHPROBE_PRICE_OPENAI_GPT_OSS_120B=0.33,0.71. Reasoning tokens bill as output.
PRICES_PER_MTOK: dict[str, tuple[float, float]] = {
    "openai/gpt-oss-120b": (0.33, 0.71),
    "openai/gpt-oss-20b": (0.17, 0.36),
    "qwen/qwen3.8-27b": (0.80, 4.00),
    # retired on Groq 2026-08-16, kept so old traces still price correctly
    "llama-3.3-70b-versatile": (0.59, 0.79),
    "llama-3.1-8b-instant": (0.05, 0.08),
}

_current: ContextVar[Optional["CostTracker"]] = ContextVar("pitchprobe_cost_tracker", default=None)


def price_for(model: str) -> tuple[float, float]:
    env = os.getenv("PITCHPROBE_PRICE_" + model.upper().replace("/", "_").replace("-", "_").replace(".", "_"))
    if env:
        a, b = env.split(",")
        return float(a), float(b)
    return PRICES_PER_MTOK.get(model, (0.0, 0.0))


@dataclass
class ModelUsage:
    input_tokens: int = 0
    output_tokens: int = 0
    calls: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


# eq=False keeps identity hashing. A plain @dataclass sets __hash__ = None, and
# LangChain merges callback handlers with set(), so an unhashable tracker made
# every model call that has bound config (bind_tools, with_config, structured
# output) raise "TypeError: unhashable type: 'CostTracker'".
@dataclass(eq=False)
class CostTracker(BaseCallbackHandler):
    budget_usd: Optional[float] = None
    by_model: dict[str, ModelUsage] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    # BaseCallbackHandler flags
    raise_error: bool = False
    run_inline: bool = True

    def __post_init__(self):
        super().__init__()

    # -- recording ---------------------------------------------------
    def record(self, model: str, input_tokens: int, output_tokens: int) -> None:
        with self._lock:
            u = self.by_model.setdefault(model or "unknown", ModelUsage())
            u.input_tokens += int(input_tokens or 0)
            u.output_tokens += int(output_tokens or 0)
            u.calls += 1

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        for gens in response.generations:
            for gen in gens:
                msg = getattr(gen, "message", None)
                if not isinstance(msg, AIMessage) or not msg.usage_metadata:
                    continue
                meta = msg.response_metadata or {}
                model = meta.get("model_name") or meta.get("model") or "unknown"
                self.record(model, msg.usage_metadata.get("input_tokens", 0),
                            msg.usage_metadata.get("output_tokens", 0))

    # -- reporting ---------------------------------------------------
    @property
    def total_tokens(self) -> int:
        return sum(u.total_tokens for u in self.by_model.values())

    @property
    def total_cost(self) -> float:
        cost = 0.0
        for model, u in self.by_model.items():
            pin, pout = price_for(model)
            cost += u.input_tokens / 1e6 * pin + u.output_tokens / 1e6 * pout
        return round(cost, 6)

    @property
    def over_budget(self) -> bool:
        return self.budget_usd is not None and self.total_cost > self.budget_usd

    def summary(self) -> dict:
        return {
            "total_tokens": self.total_tokens,
            "total_cost_usd": self.total_cost,
            "budget_usd": self.budget_usd,
            "by_model": {
                m: {"input": u.input_tokens, "output": u.output_tokens, "calls": u.calls}
                for m, u in self.by_model.items()
            },
        }

    # -- context management -----------------------------------------
    def __enter__(self) -> "CostTracker":
        self._token = _current.set(self)
        return self

    def __exit__(self, *exc) -> None:
        _current.reset(self._token)


def current_tracker() -> Optional[CostTracker]:
    return _current.get()


class TokenBudgetMiddleware(AgentMiddleware):
    """Stop an agent's loop once it has used `max_tokens` tokens in this run."""

    def __init__(self, max_tokens: int = 60_000):
        super().__init__()
        self.max_tokens = max_tokens

    @staticmethod
    def tokens_used(state: AgentState) -> int:
        total = 0
        for m in state.get("messages", []):
            if isinstance(m, AIMessage) and m.usage_metadata:
                total += m.usage_metadata.get("total_tokens", 0)
        return total

    @hook_config(can_jump_to=["end"])
    def before_model(self, state: AgentState, runtime) -> dict | None:
        used = self.tokens_used(state)
        tracker = current_tracker()
        if used >= self.max_tokens or (tracker is not None and tracker.over_budget):
            return {
                "messages": [AIMessage(content=(
                    f"Stopping: token budget reached ({used} tokens used, limit {self.max_tokens})."
                ))],
                "jump_to": "end",
            }
        return None
