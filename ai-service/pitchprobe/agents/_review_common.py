"""Helpers shared by the review-loop agents."""

from __future__ import annotations

import json
from typing import Any, Mapping

from pydantic import BaseModel


def get_review_model(role: str, **overrides):
    """
    Return a chat model for a review agent.

    Uses the project-wide factory (pitchprobe.llm.get_chat_model) when it exists so
    that rate limiting, retries and configurable fields are shared. Falls back to
    init_chat_model so this module also works on its own.
    """
    from pitchprobe.middleware.model_selection import model_for_role

    spec = model_for_role(role)
    spec.update(overrides)
    try:
        from pitchprobe.llm import get_chat_model  # type: ignore
    except ImportError:  # pragma: no cover - only when the factory is missing
        get_chat_model = None

    if get_chat_model is not None:
        return get_chat_model(
            role,
            model=spec["model"],
            provider=spec.get("model_provider"),
            temperature=spec.get("temperature"),
            max_tokens=spec.get("max_tokens"),
            reasoning_effort=spec.get("reasoning_effort"),
        )

    from langchain.chat_models import init_chat_model
    from pitchprobe.middleware.rate_limit import get_rate_limiter

    name = spec.pop("model")
    provider = spec.pop("model_provider", "groq")
    return init_chat_model(name, model_provider=provider, rate_limiter=get_rate_limiter(), **spec)


def report_to_dict(report: Any) -> Any:
    if isinstance(report, BaseModel):
        return report.model_dump()
    if isinstance(report, Mapping):
        return {k: report_to_dict(v) for k, v in report.items()}
    if isinstance(report, (list, tuple)):
        return [report_to_dict(v) for v in report]
    return report


def normalize_reports(reports: Any) -> dict[str, Any]:
    """
    Accept specialist reports either as {name: report} (new layout) or as
    [{"name": ..., "report": ...}] (Part 5-8 layout) and return {name: dict}.
    """
    if not reports:
        return {}
    if isinstance(reports, Mapping):
        items = reports.items()
    else:
        items = ((r["name"], r["report"]) for r in reports)
    return {name: report_to_dict(rep) for name, rep in items}


def reports_as_text(startup: str, reports: Any, max_chars: int = 12000) -> str:
    """Render specialist reports as compact JSON blocks for an LLM prompt."""
    parts = [f"# Startup under review: {startup}"]
    for name, rep in normalize_reports(reports).items():
        body = rep if isinstance(rep, str) else json.dumps(rep, indent=1, default=str)
        parts.append(f"\n## {name.upper()} report\n{body}")
    text = "\n".join(parts)
    return text if len(text) <= max_chars else text[:max_chars] + "\n...[truncated]"


def collect_sources(reports: Any) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for name, rep in normalize_reports(reports).items():
        if isinstance(rep, dict):
            out[name] = [s for s in rep.get("sources", []) if isinstance(s, str)]
    return out


def failure_reason(result: dict) -> str:
    """Best explanation for an agent run that ended without a structured response."""
    messages = (result or {}).get("messages") or []
    for msg in reversed(messages):
        if getattr(msg, "type", "") == "ai":
            text = msg.content if isinstance(msg.content, str) else str(msg.content)
            if text.strip():
                return text.strip()[:300]
            if getattr(msg, "tool_calls", None):
                return "stopped while still calling tools (call or token limit reached)"
            break
    return "the model returned no final answer"


def successful_reports(reports: Any) -> dict[str, Any]:
    """Only the reports that are real structured reports (failed ones are error strings)."""
    return {k: v for k, v in normalize_reports(reports).items() if isinstance(v, dict)}
