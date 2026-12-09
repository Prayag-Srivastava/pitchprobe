"""
Model selection (Part 9)
========================
Three ideas from the Part 9 docs in one place:

1. Per-role models: cheap/fast model for extraction-style work, the big model
   for reasoning. Override any role with env vars, e.g.
   PITCHPROBE_MODEL_CRITIC=openai/gpt-oss-120b.
2. Reasoning models: if a role's model is a reasoning model on Groq
   (gpt-oss / qwen3 / deepseek-r1), `reasoning_effort` is passed through.
3. Dynamic model selection middleware: `BudgetAwareModelMiddleware` swaps an
   agent's model for the small one when the run's spend gets close to budget
   or the conversation gets long, using wrap_model_call + request.override().
"""

from __future__ import annotations

import os
from typing import Callable

from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse

BIG_MODEL = os.getenv("PITCHPROBE_BIG_MODEL", "llama-3.3-70b-versatile")
SMALL_MODEL = os.getenv("PITCHPROBE_SMALL_MODEL", "llama-3.1-8b-instant")
REASONING_PREFIXES = ("openai/gpt-oss", "qwen/qwen3", "deepseek-r1")

ROLE_DEFAULTS: dict[str, dict] = {
    "fact_check": {"model": BIG_MODEL, "temperature": 0.0, "max_tokens": 2048},
    "critic":     {"model": BIG_MODEL, "temperature": 0.2, "max_tokens": 1536},
    "debate":     {"model": BIG_MODEL, "temperature": 0.7, "max_tokens": 700},
    "judge":      {"model": BIG_MODEL, "temperature": 0.0, "max_tokens": 600},
    "editor":     {"model": BIG_MODEL, "temperature": 0.3, "max_tokens": 3000},
    "extract":    {"model": SMALL_MODEL, "temperature": 0.0, "max_tokens": 1024},
}


def is_reasoning_model(name: str) -> bool:
    return name.startswith(REASONING_PREFIXES)


def model_for_role(role: str) -> dict:
    spec = dict(ROLE_DEFAULTS.get(role, ROLE_DEFAULTS["critic"]))
    env_name = os.getenv(f"PITCHPROBE_MODEL_{role.upper()}")
    if env_name:
        spec["model"] = env_name
    spec.setdefault("model_provider", "groq")
    if is_reasoning_model(spec["model"]):
        spec["reasoning_effort"] = os.getenv("PITCHPROBE_REASONING_EFFORT", "medium")
    return spec


class BudgetAwareModelMiddleware(AgentMiddleware):
    """
    Dynamic model selection. Before each model call, decide whether to downgrade:
      - the run's tracked cost passed `downgrade_at` (fraction of budget), or
      - the message history is longer than `max_messages_for_big_model`.
    The small model is built lazily once.
    """

    def __init__(
        self,
        small_model_factory: Callable[[], object] | None = None,
        downgrade_at: float = 0.8,
        max_messages_for_big_model: int = 40,
    ):
        super().__init__()
        self._factory = small_model_factory
        self._small = None
        self.downgrade_at = downgrade_at
        self.max_messages = max_messages_for_big_model
        self.downgrades = 0

    def _small_model(self):
        if self._small is None:
            if self._factory is not None:
                self._small = self._factory()
            else:
                from langchain.chat_models import init_chat_model
                from pitchprobe.middleware.rate_limit import get_rate_limiter

                self._small = init_chat_model(SMALL_MODEL, model_provider="groq",
                                              temperature=0.1, rate_limiter=get_rate_limiter())
        return self._small

    def should_downgrade(self, request: ModelRequest) -> bool:
        from pitchprobe.middleware.cost import current_tracker

        tracker = current_tracker()
        if tracker is not None and tracker.budget_usd and tracker.total_cost >= tracker.budget_usd * self.downgrade_at:
            return True
        return len(request.messages) > self.max_messages

    def wrap_model_call(self, request: ModelRequest, handler: Callable[[ModelRequest], ModelResponse]):
        if self.should_downgrade(request):
            self.downgrades += 1
            request = request.override(model=self._small_model())
        return handler(request)
