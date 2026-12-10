"""End-to-end test of the review loop wiring with fake agents (no API calls)."""

import operator
from typing import Annotated, Any, Optional, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, StateGraph
from langgraph.types import Send

from conftest import FakeAgent, FakeStructured, FakeText
from pitchprobe.agents.review_schemas import (
    AgentCritique, ClaimCheck, CritiqueReport, DebateVerdict, EditedReport, FactCheckReport,
)
from pitchprobe.graph.review import (
    add_review_loop, make_critic_node, make_debate_node, make_editor_node, make_fact_check_node,
    revision_prompt_suffix, review_context_for_synthesizer,
)


def merge(a, b):
    return {**(a or {}), **(b or {})}


class S(TypedDict, total=False):
    startup_name: str
    specialist_reports: Annotated[dict, merge]
    fact_check: Optional[dict]
    critique: Optional[dict]
    review_round: int
    revision_feedback: dict
    debates: list
    review_errors: Annotated[list, operator.add]
    final_report: Any
    final_summary: str
    edited_report: Optional[dict]
    final_memo: str


def build(critic_outputs, fact_agent=None, editor_llm=None):
    calls = {"market": [], "risk": [], "team": [], "synth_prompt": []}

    def specialist(name):
        def node(state):
            calls[name].append(revision_prompt_suffix(state, name))
            return {"specialist_reports": {name: {"v": len(calls[name]), "sources": []}}}
        return node

    def synthesizer(state):
        calls["synth_prompt"].append(review_context_for_synthesizer(state))
        return {"final_report": {"investment_recommendation": "neutral"}, "final_summary": "draft"}

    b = StateGraph(S)
    b.add_node("supervisor", lambda s: {})
    for n in ["market", "risk", "team"]:
        b.add_node(f"{n}_specialist", specialist(n))
    b.add_node("approval_gate", lambda s: {})
    b.add_node("synthesizer", synthesizer)
    b.add_edge(START, "supervisor")
    b.add_conditional_edges("supervisor", lambda s: [Send(f"{n}_specialist", s) for n in ["market", "risk", "team"]],
                            ["market_specialist", "risk_specialist", "team_specialist"])
    b.add_edge("approval_gate", "synthesizer")

    fc = FactCheckReport(claims=[ClaimCheck(claim="c", agent="market", verdict="supported", evidence="e")],
                         overall_reliability="high")
    calls["critic_llm"] = critic_llm = FakeStructured(*critic_outputs)
    add_review_loop(
        b, ["market", "risk", "team"],
        fact_check=make_fact_check_node(lambda: fact_agent or FakeAgent(fc)),
        critic=make_critic_node(llm=critic_llm, max_rounds=1),
        debate=make_debate_node(bull=FakeText("bull"), bear=FakeText("bear"),
                                judge=FakeStructured(DebateVerdict(winner="draw", verdict="unclear", confidence="low"))),
        editor=make_editor_node(llm=editor_llm or FakeStructured(EditedReport(headline="Neutral", memo_markdown="## Summary\nok"))),
    )
    return b.compile(checkpointer=InMemorySaver()), calls


MAJOR_MARKET = CritiqueReport(overall_quality=3, agent_critiques=[
    AgentCritique(agent="market", severity="major", revision_request="Source the TAM figure"),
])
CONTESTED = CritiqueReport(overall_quality=7, contested_points=["Is the TAM credible?"])
CLEAN = CritiqueReport(overall_quality=8)


def test_revision_round_then_debate_then_editor(full_review):
    graph, calls = build([MAJOR_MARKET, CONTESTED])
    out = graph.invoke({"startup_name": "Acme"}, {"configurable": {"thread_id": "t1"}})

    assert len(calls["market"]) == 2 and len(calls["risk"]) == 1 and len(calls["team"]) == 1
    assert calls["market"][0] == "" and "Source the TAM figure" in calls["market"][1]
    assert out["specialist_reports"]["market"]["v"] == 2
    assert out["review_round"] == 1
    assert out["debates"][0]["topic"] == "Is the TAM credible?"
    assert "DEBATE OUTCOMES" in calls["synth_prompt"][0] and "FACT-CHECK" in calls["synth_prompt"][0]
    assert out["final_memo"].startswith("# Acme: Neutral")
    assert "Sources & verification" in out["final_memo"]


def test_max_rounds_stops_revision_loop(full_review):
    graph, calls = build([MAJOR_MARKET, MAJOR_MARKET, MAJOR_MARKET])
    out = graph.invoke({"startup_name": "Acme"}, {"configurable": {"thread_id": "t2"}})
    assert len(calls["market"]) == 2  # one revision only
    assert out["revision_feedback"] == {}
    assert out.get("debates") is None  # no contested points -> straight to approval


def test_clean_review_skips_debate():
    graph, calls = build([CLEAN])
    out = graph.invoke({"startup_name": "Acme"}, {"configurable": {"thread_id": "t3"}})
    assert len(calls["market"]) == 1 and "final_memo" in out


def test_review_failures_are_soft():
    class Boom:
        def invoke(self, *a, **k):
            raise RuntimeError("groq 429")

    graph, _ = build([CLEAN], fact_agent=Boom(), editor_llm=Boom())
    out = graph.invoke({"startup_name": "Acme"}, {"configurable": {"thread_id": "t4"}})
    assert any("fact_check" in e for e in out["review_errors"])
    assert any("editor" in e for e in out["review_errors"])
    assert out["final_memo"].startswith("draft")


# ------------------------------------------------------------------ economy mode

def test_economy_one_revision_without_second_review():
    """Economy mode: the revised report is not fact-checked or critiqued again."""
    from pitchprobe import config

    assert config.ECONOMY_MODE  # the default, for free API keys
    fact_calls = []

    class CountingAgent(FakeAgent):
        def invoke(self, inputs, config=None):
            fact_calls.append(inputs)
            return super().invoke(inputs, config)

    fc = FactCheckReport(claims=[], overall_reliability="high")
    graph, calls = build([MAJOR_MARKET, CONTESTED], fact_agent=CountingAgent(fc))
    out = graph.invoke({"startup_name": "Acme"}, {"configurable": {"thread_id": "eco"}})

    assert len(calls["market"]) == 2 and out["review_round"] == 1
    assert len(fact_calls) == 1 and len(calls["critic_llm"].calls) == 1   # no second pass
    # The re-run sees its own last report and the critic's request, not the full history.
    assert "YOUR PREVIOUS REPORT" in calls["market"][1] and "Source the TAM figure" in calls["market"][1]
    # MAJOR_MARKET has quality 3 and no contested points: no debate either.
    assert not out.get("debates")


def test_economy_debates_only_unclear_reviews():
    from pitchprobe.graph.review import debate_needed

    assert debate_needed(CritiqueReport(overall_quality=5, contested_points=["x?"]))
    assert not debate_needed(CritiqueReport(overall_quality=9, contested_points=["x?"]))

