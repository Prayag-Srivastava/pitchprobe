"""
Offline demo server: the real FastAPI app with a scripted fake graph (no API keys needed).
Useful for frontend/backend development and UI demos.
FAKE_FAIL=all (or e.g. FAKE_FAIL=team) makes specialists fail with a rate-limit error.

    cd ai-service && python -m tests.fake_server     # serves on :8000
"""

import os
import time
from typing import Annotated, Optional, TypedDict
import operator

import uvicorn
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send, interrupt

from api import chat as chat_mod
from api import graph_factory
from api.main import app

NARRATIVE = (
    "Demo Co sits in a large, growing market, and the team has shipped in this space before. "
    "The main open question is unit economics: customer acquisition costs are rising faster than "
    "revenue per user. We would proceed to a partner meeting, conditional on seeing cohort data."
)


class State(TypedDict, total=False):
    startup_name: str
    is_valid: bool
    validation_message: str
    specialist_reports: Annotated[list, operator.add]
    decision: Optional[object]
    final_report: Optional[dict]
    final_summary: Optional[str]


def _llm(text, tag):
    return GenericFakeChatModel(messages=iter([AIMessage(text)] * 1000)).with_config({"tags": [tag]})


def build(checkpointer):
    narrator = _llm(NARRATIVE, "synth-narrative")

    def validate(s):
        return {"is_valid": True, "validation_message": "Valid."}

    def supervisor(s):
        time.sleep(0.5)
        return {}

    def specialist(name, findings):
        thinker = _llm(f"Looking into the {name} picture for this startup, checking the deck and recent news.", "agent")

        def node(s):
            w = get_stream_writer()
            w({"event": "web_search_started", "agent": name, "tool": "search_web", "query": f"{s['startup_name']} {name}"})
            thinker.invoke("x")
            time.sleep(1.0)
            w({"event": "web_search_complete", "agent": name, "tool": "search_web", "query": f"{s['startup_name']} {name}"})
            fail = os.getenv("FAKE_FAIL", "")  # "all" or a comma list of agents, to demo failed/partial runs
            if fail == "all" or name in fail.split(","):
                return {"specialist_reports": [{"name": name, "report": (
                    f"[{name} agent error: RateLimitError: Error code: 429 - Rate limit reached for model "
                    "openai/gpt-oss-120b on tokens per minute (TPM): Limit 8000]")}]}
            return {"specialist_reports": [{"name": name, "report": findings}]}

        return node

    def gate(s):
        return {"decision": interrupt({
            "type": "approval_request",
            "question": "The specialists are done. Approve the synthesis, steer it, or reject.",
            "startup_name": s["startup_name"],
            "specialist_summaries": [
                "[MARKET] Industry: travel | Market size: $80B | Confidence: medium",
                "[RISK] Overall severity: medium | 6 risks | Confidence: medium",
                "[TEAM] Team score: strong | 3 founders | Confidence: high",
            ],
            "reports": {r["name"]: r["report"] for r in s.get("specialist_reports", [])},
        })}

    def synthesizer(s):
        text = "".join(c.content for c in narrator.stream("x"))
        d = s.get("decision")
        instr = d.get("instructions") if isinstance(d, dict) else None
        report = {
            "startup_name": s["startup_name"],
            "executive_summary": "A strong team in a big market with unproven unit economics.",
            "investment_recommendation": "invest_with_caution",
            "confidence_in_recommendation": "medium",
            "key_strengths": ["Experienced founders", "Large, growing market", "Clear product wedge"],
            "key_concerns": ["Rising CAC", "Crowded competitive field"],
            "red_flags": [],
            "cross_cutting_insights": ["Market and team reports agree on distribution strength"],
            "due_diligence_next_steps": ["Request cohort retention data", "Reference-check the CTO"],
            "overall_reasoning": "Signals converge on execution ability; economics need proof." + (f" (Steer: {instr})" if instr else ""),
        }
        return {"final_report": report, "final_summary": f"# {s['startup_name']}\n\n{text}"}

    b = StateGraph(State)
    b.add_node("validate", validate)
    b.add_node("supervisor", supervisor)
    for name, f in [("market", {"industry": "travel", "market_size_usd": "$80B"}),
                    ("risk", {"overall_severity": "medium"}),
                    ("team", {"overall_team_score": "strong"})]:
        b.add_node(f"{name}_specialist", specialist(name, f))
        b.add_edge(f"{name}_specialist", "approval_gate")
    b.add_node("approval_gate", gate)
    b.add_node("synthesizer", synthesizer)
    b.add_edge(START, "validate")
    b.add_edge("validate", "supervisor")
    b.add_conditional_edges("supervisor", lambda s: [Send(f"{n}_specialist", s) for n in ("market", "risk", "team")],
                            ["market_specialist", "risk_specialist", "team_specialist"])
    b.add_edge("approval_gate", "synthesizer")
    b.add_edge("synthesizer", END)
    return b.compile(checkpointer=checkpointer)


if __name__ == "__main__":
    cp = graph_factory.get_checkpointer()
    graph_factory.set_graph_for_tests(build(cp), layout="package")
    chat_mod.get_chat_graph(cp, llm=_llm("Based on the report, the biggest risk is rising customer acquisition cost.", "x"))
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "8000")))
