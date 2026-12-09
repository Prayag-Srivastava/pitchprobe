"""
Part 9 production middleware for PitchProbe agents.

    from pitchprobe.middleware import default_middleware
    agent = create_agent(model, tools, middleware=default_middleware())
"""

from __future__ import annotations

from langchain.agents.middleware import (
    ModelCallLimitMiddleware,
    ModelRetryMiddleware,
    PIIMiddleware,
    ToolCallLimitMiddleware,
    ToolRetryMiddleware,
)

from .cost import CostTracker, TokenBudgetMiddleware, current_tracker
from .guardrails import (
    SourceGroundingMiddleware,
    ToolOutputSanitizerMiddleware,
    check_startup_input,
)
from .model_selection import BudgetAwareModelMiddleware, model_for_role
from .rate_limit import get_rate_limiter


def default_middleware(
    *,
    max_model_calls: int = 12,
    max_tool_calls: int = 15,
    max_tokens: int = 60_000,
    ground_sources: bool = True,
    dynamic_model: bool = True,
) -> list:
    """
    The standard stack, outermost first:
      retries -> call limits -> token budget -> dynamic model -> tool sanitizer
      -> PII redaction on output -> source grounding.
    """
    stack = [
        # on_failure="error": after the retries, raise. The default ("continue") turns
        # the exception into an AI message and the agent then ends with no report
        # and no visible reason.
        ModelRetryMiddleware(max_retries=3, on_failure="error"),
        ToolRetryMiddleware(max_retries=2),
        ModelCallLimitMiddleware(run_limit=max_model_calls, exit_behavior="end"),
        ToolCallLimitMiddleware(run_limit=max_tool_calls),
        TokenBudgetMiddleware(max_tokens=max_tokens),
    ]
    if dynamic_model:
        stack.append(BudgetAwareModelMiddleware())
    stack += [
        ToolOutputSanitizerMiddleware(),
        PIIMiddleware("email", strategy="redact", apply_to_input=False, apply_to_output=True),
        PIIMiddleware("credit_card", strategy="mask", apply_to_input=False, apply_to_output=True),
    ]
    if ground_sources:
        stack.append(SourceGroundingMiddleware())
    return stack


__all__ = [
    "BudgetAwareModelMiddleware", "CostTracker", "SourceGroundingMiddleware",
    "TokenBudgetMiddleware", "ToolOutputSanitizerMiddleware", "check_startup_input",
    "current_tracker", "default_middleware", "get_rate_limiter", "model_for_role",
]
