"""
Offline tests for the PitchProbe graph: no API keys, no network.
LLMs and specialist agents are replaced with fakes.
"""

import dataclasses
import importlib
import sys

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from pitchprobe.agents import registry
from pitchprobe.agents.schemas import (
    FinalInvestmentReport, FounderProfile, MarketResearchReport, RiskReport,
    SupervisorDecision, TeamReport,
)
from pitchprobe.graph import approval, builder, nodes, synthesizer
from pitchprobe.graph.runner import pending_interrupt


def _market(name="Acme", size="$10B"):
    return MarketResearchReport(
        startup_name=name, industry="Fintech", market_size_usd=size, growth_trends=["t"],
        target_customers=["c"], main_competitors=["x"], market_opportunities=["o"],
        market_risks=["r"], deck_available=False, confidence="medium", sources=["https://a"],
    )


def _risk(name="Acme"):
    return RiskReport(
        startup_name=name, regulatory_risks=["r"], financial_risks=[], operational_risks=[],
        market_risks=[], overall_severity="medium", deck_available=False,
        confidence="medium", sources=[],
    )


def _team(name="Acme"):
    return TeamReport(
        startup_name=name, founders=[FounderProfile(name="A", role="CEO", background="b")],
        notable_strengths=["s"], overall_team_score="strong", deck_available=False,
        confidence="low", sources=[],
    )


FINAL = FinalInvestmentReport(
    startup_name="Acme", executive_summary="e", investment_recommendation="neutral",
    confidence_in_recommendation="medium", key_strengths=["s"], key_concerns=["c"],
    cross_cutting_insights=["i"], due_diligence_next_steps=["n"], overall_reasoning="r",
)


class _Fake:
    def __init__(self, fn):
        self.fn = fn
        self.calls = []

    def invoke(self, arg, *a, **k):
        self.calls.append(arg)
        return self.fn(arg)


@pytest.fixture
def fakes(monkeypatch):
    calls = {"supervisor": 0}
    makers = {"market": _market, "risk": _risk, "team": _team}

    for key, spec in list(registry.SPECIALISTS.items()):
        agent = _Fake(lambda _msg, k=key: {"structured_response": makers[k]()})
        monkeypatch.setitem(registry.SPECIALISTS, key, dataclasses.replace(spec, get_agent=lambda a=agent: a))

    def sup(_):
        calls["supervisor"] += 1
        return SupervisorDecision(specialists_to_run=["market", "risk", "team"], reasoning="all")

    structured = _Fake(lambda _msgs: FINAL)
    monkeypatch.setattr(nodes, "_supervisor_llm", lambda: _Fake(sup))
    monkeypatch.setattr(synthesizer, "_structured_llm", lambda: structured)
    monkeypatch.setattr(synthesizer, "_narrative_llm", lambda: _Fake(lambda _m: AIMessage(content="story")))
    return {"calls": calls, "structured": structured}


def _cfg(tid):
    return {"configurable": {"thread_id": tid}}


def test_import_has_no_side_effects():
    for mod in [m for m in sys.modules if m.startswith("pitchprobe")]:
        del sys.modules[mod]
    importlib.import_module("pitchprobe.graph")
    importlib.import_module("pitchprobe_agents.risk_agent")
    from pitchprobe.agents import market, risk, team
    for m in (market, risk, team):
        getter = next(v for k, v in vars(m).items() if k.startswith("get_") and k.endswith("_agent"))
        assert getter.cache_info().currsize == 0


def test_risk_prompt_does_not_inline_deck_names():
    from pitchprobe.agents import risk
    assert "Currently loaded pitch decks" not in risk.SYSTEM_PROMPT
    assert "You do NOT know which ones" in risk.SYSTEM_PROMPT


def test_full_run_without_approval(fakes):
    g = builder.build_graph(with_approval=False)
    out = g.invoke({"startup_name": "Acme"})
    assert {e["name"] for e in out["specialist_reports"]} == {"market", "risk", "team"}
    assert out["final_report"] == FINAL and out["narrative"] == "story"


def test_rerun_on_same_thread_replaces_reports(fakes):
    g = builder.build_graph(checkpointer=InMemorySaver(), with_approval=False)
    g.invoke({"startup_name": "Acme"}, _cfg("t1"))
    out = g.invoke({"startup_name": "Acme"}, _cfg("t1"))
    assert len(out["specialist_reports"]) == 3


def test_supervisor_skipping_a_specialist_still_reaches_gate(fakes, monkeypatch):
    monkeypatch.setattr(nodes, "_supervisor_llm", lambda: _Fake(
        lambda _: SupervisorDecision(specialists_to_run=["market"], reasoning="only market")))
    g = builder.build_graph()
    g.invoke({"startup_name": "Acme"}, _cfg("t2"))
    assert pending_interrupt(g, _cfg("t2")) is not None


def test_invalid_name_stops_early(fakes):
    out = builder.build_graph(with_approval=False).invoke({"startup_name": "  "})
    assert out["is_valid"] is False and fakes["calls"]["supervisor"] == 0


def test_approve(fakes):
    g = builder.build_graph()
    g.invoke({"startup_name": "Acme"}, _cfg("a"))
    payload = g.get_state(_cfg("a")).tasks[0].interrupts[0].value
    assert set(payload["reports"]) == {"market", "risk", "team"}
    out = g.invoke(Command(resume="y"), _cfg("a"))
    assert out["review_action"] == "approve" and out["final_report"] == FINAL


def test_custom_instructions_reach_prompt(fakes):
    g = builder.build_graph()
    g.invoke({"startup_name": "Acme"}, _cfg("b"))
    g.invoke(Command(resume="focus on unit economics"), _cfg("b"))
    system_prompt = fakes["structured"].calls[-1][0].content
    assert "focus on unit economics" in system_prompt


def test_edit_before_execute(fakes):
    g = builder.build_graph()
    g.invoke({"startup_name": "Acme"}, _cfg("c"))
    out = g.invoke(Command(resume={"action": "edit", "edits": {"market": {"market_size_usd": "$99B"}}}), _cfg("c"))
    market = next(e["report"] for e in out["specialist_reports"] if e["name"] == "market")
    assert market.market_size_usd == "$99B"
    assert "$99B" in fakes["structured"].calls[-1][1].content


def test_invalid_edit_reasks_then_accepts(fakes):
    g = builder.build_graph()
    g.invoke({"startup_name": "Acme"}, _cfg("d"))
    g.invoke(Command(resume={"action": "edit", "edits": {"risk": {"overall_severity": "apocalyptic"}}}), _cfg("d"))
    # Note: after a repeated interrupt in the same node, snapshot.next can be empty
    # in LangGraph 1.2 while the task still carries the interrupt, so check tasks.
    payload = pending_interrupt(g, _cfg("d"))
    assert payload is not None and "overall_severity" in payload["error"]
    out = g.invoke(Command(resume={"action": "edit", "edits": {"risk": {"overall_severity": "high"}}}), _cfg("d"))
    risk = next(e["report"] for e in out["specialist_reports"] if e["name"] == "risk")
    assert risk.overall_severity == "high" and out["final_report"] == FINAL


def test_reject_skips_synthesis(fakes):
    g = builder.build_graph()
    g.invoke({"startup_name": "Acme"}, _cfg("e"))
    out = g.invoke(Command(resume="reject"), _cfg("e"))
    assert out["review_action"] == "reject" and out.get("final_report") is None
    assert fakes["structured"].calls == []


def test_parse_review_errors():
    with pytest.raises(ValueError):
        approval.parse_review({"action": "explode"})
    with pytest.raises(ValueError):
        approval.parse_review({"action": "edit"})
    with pytest.raises(ValueError):
        approval.apply_edits([{"name": "market", "report": _market()}], {"market": {"nope": 1}})
