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

from pitchprobe import config

# Model names come from .env (see pitchprobe/config.py).
BIG_MODEL = config.BIG_MODEL
SMALL_MODEL = config.SMALL_MODEL

# Models per agent come from config.agent_model() (the free-tier spread, or
# PITCHPROBE_MODEL_<AGENT>). Verdict agents get small output limits.
ROLE_DEFAULTS: dict[str, dict] = {
    "fact_check": {"temperature": 0.0, "max_tokens": 2048},
    "critic":     {"temperature": 0.2, "max_tokens": 1024},
    "debate":     {"temperature": 0.7, "max_tokens": 500},
    "judge":      {"temperature": 0.0, "max_tokens": 400},
    "editor":     {"temperature": 0.3, "max_tokens": 3000},
    "extract":    {"model": SMALL_MODEL, "temperature": 0.0, "max_tokens": 1024},
}


is_reasoning_model = config.is_reasoning_model


def model_for_role(role: str) -> dict:
    spec = dict(ROLE_DEFAULTS.get(role, ROLE_DEFAULTS["critic"]))
    env_name = os.getenv(f"PITCHPROBE_MODEL_{role.upper()}")
    if env_name:
        spec["model"] = env_name
    elif "model" not in spec:
        spec["model"] = config.agent_model(role)
    spec.setdefault("model_provider", config.DEFAULT_PROVIDER)
    if is_reasoning_model(spec["model"]):
        low = config.ECONOMY_MODE and role in config.VERDICT_AGENTS
        spec["reasoning_effort"] = "low" if low else os.getenv("PITCHPROBE_REASONING_EFFORT", config.REASONING_EFFORT)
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
                from pitchprobe.llm import get_chat_model

                self._small = get_chat_model("specialist", model=SMALL_MODEL, temperature=0.1)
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
