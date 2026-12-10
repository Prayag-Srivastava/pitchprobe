"""Helpers shared by the review-loop agents."""

from __future__ import annotations

import json
from typing import Any, Mapping

from pydantic import BaseModel


def _agents() -> tuple:
    from pitchprobe import config

    return config.AGENTS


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
            agent=role if role in _agents() else None,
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


FINALIZE_INSTRUCTION = (
    "You have run out of steps for tool calls. Using ONLY the evidence already gathered "
    "above, return your final answer now in the required structured format. Where the "
    "evidence is missing, say so in the answer (lower confidence, 'unverifiable') instead "
    "of inventing it."
)


def _answered_history(messages: list) -> list:
    """Drop tool calls that never got a tool result (the API rejects them) and empty AI turns."""
    from langchain_core.messages import AIMessage, ToolMessage

    answered = {m.tool_call_id for m in messages if isinstance(m, ToolMessage)}
    out = []
    for m in messages:
        if isinstance(m, AIMessage) and m.tool_calls:
            calls = [tc for tc in m.tool_calls if tc.get("id") in answered]
            if not calls and not (m.content if isinstance(m.content, str) else m.content):
                continue
            if len(calls) != len(m.tool_calls):
                m = m.model_copy(update={"tool_calls": calls, "additional_kwargs": {
                    k: v for k, v in m.additional_kwargs.items() if k != "tool_calls"}})
        out.append(m)
    return out


def force_structured_response(result: dict, schema, model, system_prompt: str = "", config=None):
    """
    The agent ended without its structured answer (a reasoning model sometimes stops
    with plain text, or the call limit ran out). Make one more call that FORCES the
    schema as a tool call (tool_choice, not JSON mode, which Groq rejects alongside
    tools), over the conversation so far. Returns the parsed schema or None.
    """
    from langchain_core.messages import HumanMessage, SystemMessage

    history = _answered_history(list((result or {}).get("messages") or []))
    if not history:
        return None
    msgs = ([SystemMessage(content=system_prompt)] if system_prompt else []) + history + [
        HumanMessage(content=FINALIZE_INSTRUCTION)]
    try:
        if callable(model) and not hasattr(model, "with_structured_output"):
            model = model()  # factory: only build the model when it is needed
        llm = model.with_structured_output(schema, method="function_calling")
        out = llm.invoke(msgs, config=config)
    except Exception:
        return None
    if isinstance(out, schema):
        return out
    if isinstance(out, dict):
        try:
            return schema.model_validate(out)
        except Exception:
            return None
    return None
