"""SQLite persistence helpers (Part 7). Survives process restarts."""

from __future__ import annotations

import sqlite3
from typing import Optional

from pitchprobe import config


def allowed_report_types() -> list[tuple[str, str]]:
    """Report classes the checkpoint serializer may rebuild (newer LangGraph blocks unknown types)."""
    from pitchprobe.agents import schemas

    names = ["MarketResearchReport", "RiskReport", "TeamReport", "FounderProfile",
             "FinalInvestmentReport", "SupervisorDecision"]
    legacy = [  # checkpoints written before the package restructure
        ("pitchprobe_agents.market_agent", "MarketResearchReport"),
        ("pitchprobe_agents.risk_agent", "RiskReport"),
        ("pitchprobe_agents.team_agent", "TeamReport"),
        ("pitchprobe_agents.team_agent", "FounderProfile"),
        ("part6_6_full_streaming_pitchprobe", "FinalInvestmentReport"),
    ]
    return [(schemas.__name__, n) for n in names] + legacy


def report_serde():
    from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

    return JsonPlusSerializer(pickle_fallback=True, allowed_msgpack_modules=allowed_report_types())


def memory_checkpointer():
    """InMemorySaver that may rebuild report models without the 'unregistered type' warning."""
    from langgraph.checkpoint.memory import InMemorySaver

    return InMemorySaver(serde=report_serde())


def sqlite_checkpointer(path: Optional[str] = None):
    from langgraph.checkpoint.sqlite import SqliteSaver

    conn = sqlite3.connect(path or config.CHECKPOINT_DB, check_same_thread=False)
    return SqliteSaver(conn=conn, serde=report_serde())


def sqlite_store(path: Optional[str] = None):
    from langgraph.store.sqlite import SqliteStore

    conn = sqlite3.connect(path or config.CHECKPOINT_DB, check_same_thread=False, isolation_level=None)
    store = SqliteStore(conn)
    store.setup()
    return store
