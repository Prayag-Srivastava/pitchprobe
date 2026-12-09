"""
API tests with a fake graph that mirrors the real one's shape
(validate -> specialists -> approval interrupt -> synthesizer) but uses fake LLMs,
so they run offline with no API keys.
"""

import json
import operator
from typing import Annotated, Optional, TypedDict

import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from pydantic import BaseModel

from api import chat as chat_mod
from api import graph_factory
from api.main import app


class FakeReport(BaseModel):
    recommendation: str
    instructions: Optional[str] = None


class State(TypedDict, total=False):
    startup_name: str
    is_valid: bool
    validation_message: str
    specialist_reports: Annotated[list, operator.add]
    decision: Optional[dict]
    final_report: Optional[FakeReport]
    final_summary: Optional[str]


def build_fake_graph(checkpointer):
    narrator = GenericFakeChatModel(messages=iter([AIMessage("Strong team. Big market.")] * 10)).with_config(
        {"tags": ["synth-narrative"]}
    )

    def validate(s):
        ok = bool(s["startup_name"].strip()) and s["startup_name"] != "bad"
        return {"is_valid": ok, "validation_message": "Valid." if ok else "Invalid."}

    def market(s):
        get_stream_writer()({"event": "web_search_started", "agent": "market", "tool": "search_web"})
        return {"specialist_reports": [{"name": "market", "report": {"industry": "travel"}}]}

    def gate(s):
        decision = interrupt({"question": "Approve?", "specialist_summaries": ["[MARKET] travel"]})
        return {"decision": decision}

    def synth(s):
        text = narrator.invoke("go").content
        instr = (s.get("decision") or {}).get("instructions")
        return {"final_report": FakeReport(recommendation="neutral", instructions=instr), "final_summary": text}

    b = StateGraph(State)
    for name, fn in [("validate", validate), ("market_specialist", market), ("approval_gate", gate), ("synthesizer", synth)]:
        b.add_node(name, fn)
    b.add_edge(START, "validate")
    b.add_conditional_edges("validate", lambda s: "ok" if s["is_valid"] else "bad", {"ok": "market_specialist", "bad": END})
    b.add_edge("market_specialist", "approval_gate")
    b.add_edge("approval_gate", "synthesizer")
    b.add_edge("synthesizer", END)
    return b.compile(checkpointer=checkpointer)


@pytest.fixture()
def client():
    cp = InMemorySaver()
    graph_factory._checkpointer = cp
    graph_factory.set_graph_for_tests(build_fake_graph(cp), layout="package")
    chat_mod._chat_graph = None
    chat_mod.get_chat_graph(cp, llm=GenericFakeChatModel(messages=iter([AIMessage("It is neutral.")] * 10)))
    with TestClient(app) as c:
        yield c


def events(resp):
    out = []
    for line in resp.text.splitlines():
        if line.startswith("data: "):
            out.append(json.loads(line[6:]))
    return out


def test_full_hitl_flow(client):
    r = client.post("/threads/t1/runs", json={"startup_name": "Airbnb"})
    assert r.status_code == 200
    ev = events(r)
    types = [e["type"] for e in ev]
    assert types[0] == "run_started"
    assert "node_started" in types and "node_completed" in types
    assert any(e["type"] == "tool_event" and e["tool"] == "search_web" for e in ev)
    assert ev[-1]["type"] == "interrupt"
    assert ev[-1]["payload"]["question"] == "Approve?"

    s = client.get("/threads/t1").json()
    assert s["status"] == "awaiting_approval"

    r = client.post("/threads/t1/resume", json={"action": "instructions", "instructions": "focus on unit economics"})
    ev = events(r)
    assert "".join(e["text"] for e in ev if e["type"] == "narrative_token") == "Strong team. Big market."
    done = ev[-1]
    assert done["type"] == "completed" and done["status"] == "completed"
    assert done["final_report"]["instructions"] == "focus on unit economics"
    assert done["health"]["outcome"] == "ok"

    # resume twice is rejected
    assert client.post("/threads/t1/resume", json={"action": "approve"}).status_code == 409
    # starting the same thread again is rejected
    assert client.post("/threads/t1/runs", json={"startup_name": "Airbnb"}).status_code == 409

    r = client.post("/threads/t1/chat", json={"message": "What's the verdict?"})
    ev = events(r)
    assert ev[-1] == {"type": "chat_completed", "answer": "It is neutral."}
    hist = client.get("/threads/t1/chat").json()["messages"]
    assert [m["role"] for m in hist] == ["user", "assistant"]


def test_invalid_startup(client):
    ev = events(client.post("/threads/t2/runs", json={"startup_name": "bad"}))
    assert ev[-1]["type"] == "completed" and ev[-1]["status"] == "invalid"


def test_chat_before_completion_rejected(client):
    events(client.post("/threads/t3/runs", json={"startup_name": "Stripe"}))
    assert client.post("/threads/t3/chat", json={"message": "hi"}).status_code == 409


def test_unknown_thread(client):
    assert client.get("/threads/nope").status_code == 404


def test_internal_key(client, monkeypatch):
    from api import main

    monkeypatch.setattr(main, "settings", type("S", (), {"internal_api_key": "k", "database_url": ""})())
    assert client.get("/threads/x").status_code == 401
    assert client.get("/threads/x", headers={"X-Internal-Key": "k"}).status_code == 404


def test_legacy_resume_mapping():
    graph_factory._layout = "legacy"
    try:
        assert graph_factory.to_resume_value("approve", None, None) == "y"
        assert graph_factory.to_resume_value("instructions", "be skeptical", None) == "be skeptical"
        with pytest.raises(ValueError):
            graph_factory.to_resume_value("reject", None, None)
    finally:
        graph_factory._layout = "package"
