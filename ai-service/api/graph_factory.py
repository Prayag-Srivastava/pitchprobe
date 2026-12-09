"""
The ONLY place the API touches ai-service internals.

Builds the graph from the package entry point (`pitchprobe.graph.builder.build_graph`),
with a fallback to the Part 8.3 script so the API also runs against the legacy layout.

Checkpointer: PostgresSaver when DATABASE_URL is set (production), SqliteSaver otherwise.
"""

from __future__ import annotations

import logging
import sqlite3
import threading
from typing import Any, Callable

from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

from .settings import settings

log = logging.getLogger("pitchprobe.api")

_lock = threading.Lock()
_checkpointer = None
_graph = None
_layout: str | None = None  # "package" | "legacy"
_pool = None


def _serde() -> JsonPlusSerializer:
    """Serializer that may rebuild PitchProbe's report models (newer LangGraph blocks unknown types)."""
    try:
        from pitchprobe.graph.checkpoint import allowed_report_types

        return JsonPlusSerializer(pickle_fallback=True, allowed_msgpack_modules=allowed_report_types())
    except ImportError:  # legacy layout
        return JsonPlusSerializer(pickle_fallback=True)


def _wait_for_postgres(conninfo: str) -> None:
    """Block until Postgres accepts connections, so a slow DB start doesn't crash the service."""
    import time

    import psycopg

    attempts = settings.db_connect_retries
    for attempt in range(1, attempts + 1):
        try:
            psycopg.connect(conninfo, connect_timeout=5).close()
            return
        except psycopg.OperationalError as exc:
            if attempt == attempts:
                raise RuntimeError(f"Could not connect to Postgres after {attempts} attempts: {exc}") from exc
            delay = min(attempt, 5)
            log.warning("Postgres not reachable yet (attempt %d/%d, %s); retrying in %ds",
                        attempt, attempts, str(exc).splitlines()[0], delay)
            time.sleep(delay)


def get_checkpointer():
    """Create the checkpointer once per process."""
    global _checkpointer, _pool
    with _lock:
        if _checkpointer is not None:
            return _checkpointer
        serde = _serde()
        if settings.database_url:
            from langgraph.checkpoint.postgres import PostgresSaver
            from psycopg.rows import dict_row
            from psycopg_pool import ConnectionPool

            _pool = ConnectionPool(
                conninfo=settings.database_url,
                max_size=10,
                kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
                open=False,
            )
            _wait_for_postgres(settings.database_url)
            _pool.open(wait=True, timeout=30)
            saver = PostgresSaver(_pool, serde=serde)
            saver.setup()  # creates checkpoint tables + runs LangGraph migrations
            log.info("Using PostgresSaver")
        else:
            from langgraph.checkpoint.sqlite import SqliteSaver

            conn = sqlite3.connect(settings.sqlite_path, check_same_thread=False)
            saver = SqliteSaver(conn=conn, serde=serde)
            log.warning("DATABASE_URL not set; using SqliteSaver at %s (dev only)", settings.sqlite_path)
        _checkpointer = saver
        return saver


def _load_builder() -> tuple[Callable[..., Any], str]:
    try:
        from pitchprobe.graph.builder import build_graph  # type: ignore

        return (lambda cp: build_graph(checkpointer=cp, with_approval=True)), "package"
    except ModuleNotFoundError as exc:
        if exc.name and not exc.name.startswith("pitchprobe"):
            raise  # a real missing dependency inside the package; don't hide it
        log.info("pitchprobe package not found; falling back to part8_3 graph")
        import part8_3_pitchprobe_with_approval as legacy  # builds LLMs on import

        return legacy.build_graph, "legacy"


def get_graph():
    """Build the compiled analysis graph lazily (first request), then reuse it."""
    global _graph, _layout
    if _graph is not None:
        return _graph
    cp = get_checkpointer()
    with _lock:
        if _graph is None:
            builder, layout = _load_builder()
            _graph = builder(cp)
            _layout = layout
            log.info("Analysis graph ready (layout=%s)", layout)
    return _graph


def set_graph_for_tests(graph, layout: str = "package") -> None:
    global _graph, _layout
    _graph, _layout = graph, layout


def layout() -> str | None:
    return _layout


def to_resume_value(action: str, instructions: str | None, edits: dict | None) -> Any:
    """
    Map the API's approval decision onto what the graph's interrupt expects.

    package layout: dict {"action", "instructions", "edits"} (restructure thread's contract)
    legacy layout:  plain string, "y" approves, anything else = custom instructions
    """
    if _layout == "legacy":
        if action == "approve":
            return "y"
        if action == "instructions" and instructions:
            return instructions
        if action == "reject":
            raise ValueError("The legacy Part 8.3 graph has no reject path; upgrade to the pitchprobe package.")
        if action == "edit":
            raise ValueError("The legacy Part 8.3 graph does not support edit-before-execute.")
        return "y"
    payload: dict[str, Any] = {"action": action}
    if instructions:
        payload["instructions"] = instructions
    if edits:
        payload["edits"] = edits
    return payload


def close() -> None:
    """Release the Postgres pool on shutdown."""
    global _pool
    if _pool is not None:
        _pool.close()
        _pool = None
