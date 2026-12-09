"""
LangSmith tracing (Part 10)
===========================
Tracing is switched on purely by environment variables; LangChain and
LangGraph pick them up automatically:

    LANGSMITH_TRACING=true
    LANGSMITH_API_KEY=lsv2_...
    LANGSMITH_PROJECT=pitchprobe          # optional, default "pitchprobe"

run_config() builds a RunnableConfig with a readable run name, tags and
metadata so traces can be filtered in LangSmith by startup, thread and
review round, plus the CostTracker callback.
"""

from __future__ import annotations

import os
import uuid
from typing import Any, Optional


def tracing_enabled() -> bool:
    return os.getenv("LANGSMITH_TRACING", os.getenv("LANGCHAIN_TRACING_V2", "")).lower() == "true" \
        and bool(os.getenv("LANGSMITH_API_KEY") or os.getenv("LANGCHAIN_API_KEY"))


def configure_tracing(project: str = "pitchprobe") -> bool:
    """Set a default project name; returns whether tracing is active."""
    os.environ.setdefault("LANGSMITH_PROJECT", project)
    return tracing_enabled()


def run_config(
    startup_name: str,
    thread_id: Optional[str] = None,
    *,
    tracker=None,
    tags: Optional[list[str]] = None,
    extra_metadata: Optional[dict[str, Any]] = None,
    recursion_limit: int = 60,
) -> dict:
    thread_id = thread_id or f"{startup_name.lower().replace(' ', '-')}-{uuid.uuid4().hex[:8]}"
    cfg: dict[str, Any] = {
        "configurable": {"thread_id": thread_id},
        "run_name": f"pitchprobe:{startup_name}",
        "tags": ["pitchprobe", *(tags or [])],
        "metadata": {"startup_name": startup_name, "thread_id": thread_id, **(extra_metadata or {})},
        "recursion_limit": recursion_limit,
    }
    if tracker is not None:
        cfg["callbacks"] = [tracker]
    return cfg
