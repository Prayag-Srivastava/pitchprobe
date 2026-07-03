"""
Part 8.3 — PitchProbe with Human-in-the-Loop Approval Gate
============================================================
Extends Part 6.6's full streaming multi-agent PitchProbe with an approval
gate between the specialist agents and the synthesizer.

Flow:
  START → validate → supervisor → [market, risk, team in parallel]
                                    ↓
                              🛑 approval_gate  ← PAUSES for VC review
                                    ↓
                              synthesizer (with optional custom instructions)
                                    ↓
                                   END

At the approval gate, the VC can:
- Approve (just press Enter or type 'y') → default synthesis runs
- Provide custom instructions (e.g. "focus on unit economics") → injected
  into the synthesizer's system prompt

Uses SqliteSaver in pitchprobe_checkpoints.db, so:
- The graph can be paused and resumed across Python process restarts
- The full analysis + approval + synthesis is one thread_id, resumable at any time
"""

from __future__ import annotations

import os
import sqlite3
import sys
import time
from typing import Annotated, Literal, Optional, TypedDict

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, Send, interrupt
from pydantic import BaseModel, Field

from pitchprobe_agents.market_agent import MarketResearchReport, create_market_research_agent
from pitchprobe_agents.risk_agent import RiskReport, create_risk_agent
from pitchprobe_agents.team_agent import TeamReport, create_team_agent

# Re-use Part 6.6's synthesizer helpers and schema
# Re-use Part 6.6's synthesizer helpers and schema
from part6_6_full_streaming_pitchprobe import (
    FinalInvestmentReport,
    format_reports_for_llm,
    format_final_report,
)

load_dotenv()

# ============================================================
# Config
# ============================================================

DB_PATH = "pitchprobe_checkpoints.db"

# ============================================================
# State
# ============================================================

class PitchProbeState(TypedDict):
    startup_name: str
    is_valid: bool
    validation_message: str
    specialists_to_run: list[str]
    specialist_reports: Annotated[list[dict], lambda a, b: a + b]  # merge lists
    synthesis_custom_instructions: Optional[str]  # NEW: injected from approval_gate
    final_summary: Optional[str]
    final_report: Optional[FinalInvestmentReport]

# ============================================================
# LLMs
# ============================================================

# Supervisor LLM — structured output, tagged nostream
supervisor_base = init_chat_model(
    "llama-3.3-70b-versatile",
    model_provider="groq",
    temperature=0.2,
    max_tokens=512,
)

class SupervisorDecision(BaseModel):
    specialists_to_run: list[Literal["market", "risk", "team"]] = Field(
        description="Which specialist agents to run in parallel"
    )
    reasoning: str = Field(description="Why these specialists were chosen")

supervisor_llm = supervisor_base.with_config({"tags": ["nostream"]}).with_structured_output(
    SupervisorDecision
)

# Synthesizer LLMs — dual (structured for data + plain text for streaming)
synth_structured_llm = init_chat_model(
    "llama-3.3-70b-versatile",
    model_provider="groq",
    temperature=0.4,
    max_tokens=2048,
).with_config({"tags": ["nostream"]}).with_structured_output(FinalInvestmentReport)

synth_narrative_llm = init_chat_model(
    "llama-3.3-70b-versatile",
    model_provider="groq",
    temperature=0.4,
    max_tokens=1024,
).with_config({"tags": ["synth-narrative"]})

# Real specialist agents (loaded once)
print("⚙️  Initializing all real agents...")
print("   - Market Research Agent...")
market_agent = create_market_research_agent()
print("   - Risk Analysis Agent...")
risk_agent = create_risk_agent()
print("   - Team Analysis Agent...")
team_agent = create_team_agent()
print("✓ All agents ready.\n")

# ============================================================
# Node: validate
# ============================================================

def validate(state: PitchProbeState) -> dict:
    name = state.get("startup_name", "").strip()
    if not name:
        return {"is_valid": False, "validation_message": "Startup name is empty."}
    if len(name) > 100:
        return {"is_valid": False, "validation_message": "Startup name too long."}
    return {"is_valid": True, "validation_message": "Valid."}

def route_after_validation(state: PitchProbeState) -> str:
    return "valid" if state["is_valid"] else "invalid"

# ============================================================
# Node: supervisor
# ============================================================

SUPERVISOR_PROMPT = """You are the supervisor of a startup analysis system.

Given a startup name, decide which specialist agents to invoke:
- 'market' — market research and competitive landscape
- 'risk' — regulatory, financial, operational, and market risks
- 'team' — founding team background and expertise

For most established startups, run ALL THREE.
For very small/local businesses, you may skip 'risk' or 'team' if not relevant.
"""

def supervisor(state: PitchProbeState) -> dict:
    result = supervisor_llm.invoke([
        {"role": "system", "content": SUPERVISOR_PROMPT},
        {"role": "user", "content": f"Startup to analyze: '{state['startup_name']}'"}
    ])
    print(f"🎯 [supervisor] Selected specialists: {result.specialists_to_run}")
    print(f"   Reasoning: {result.reasoning[:120]}...")
    return {"specialists_to_run": result.specialists_to_run}

def route_to_specialists(state: PitchProbeState) -> list[Send]:
    return [Send(f"{name}_specialist", state) for name in state["specialists_to_run"]]

# ============================================================
# Nodes: specialists (real agents)
# ============================================================

def market_specialist(state: PitchProbeState) -> dict:
    print("\n🔍 [market_specialist] Invoking Market Research Agent...")
    result = market_agent.invoke({
        "messages": [{"role": "user", "content": f"Analyze the market for '{state['startup_name']}'"}]
    })
    report = result.get("structured_response")
    if report is None:
        return {"specialist_reports": [{"name": "market", "report": "⚠️ Failed to produce structured report"}]}
    return {"specialist_reports": [{"name": "market", "report": report}]}


def risk_specialist(state: PitchProbeState) -> dict:
    print("\n⚠️  [risk_specialist] Invoking Risk Analysis Agent...")
    result = risk_agent.invoke({
        "messages": [{"role": "user", "content": f"Analyze the risks for '{state['startup_name']}'"}]
    })
    report = result.get("structured_response")
    if report is None:
        return {"specialist_reports": [{"name": "risk", "report": "⚠️ Failed to produce structured report"}]}
    return {"specialist_reports": [{"name": "risk", "report": report}]}


def team_specialist(state: PitchProbeState) -> dict:
    print("\n👥 [team_specialist] Invoking Team Analysis Agent...")
    result = team_agent.invoke({
        "messages": [{"role": "user", "content": f"Analyze the team for '{state['startup_name']}'"}]
    })
    report = result.get("structured_response")
    if report is None:
        return {"specialist_reports": [{"name": "team", "report": "⚠️ Failed to produce structured report"}]}
    return {"specialist_reports": [{"name": "team", "report": report}]}

# ============================================================
# Node: 🛑 approval_gate (THE NEW HITL NODE)
# ============================================================

def _summarize_report_for_approval(entry: dict) -> str:
    """Produce a short human-readable summary of one specialist report."""
    name = entry["name"]
    r = entry["report"]

    if isinstance(r, MarketResearchReport):
        return (
            f"[MARKET] Industry: {r.industry} | "
            f"Market size: {r.market_size_usd or 'unknown'} | "
            f"Confidence: {r.confidence} | Deck: {r.deck_available}"
        )
    elif isinstance(r, RiskReport):
        total_risks = (
            len(r.regulatory_risks) + len(r.financial_risks)
            + len(r.operational_risks) + len(r.market_risks)
        )
        return (
            f"[RISK] Overall severity: {r.overall_severity} | "
            f"# risks identified: {total_risks} | "
            f"Confidence: {r.confidence}"
        )
    elif isinstance(r, TeamReport):
        return (
            f"[TEAM] Team score: {r.overall_team_score} | "
            f"# founders: {len(r.founders)} | "
            f"# executives: {len(r.key_executives)} | "
            f"Confidence: {r.confidence}"
        )
    else:
        # Fallback for error strings or unknown types
        return f"[{name.upper()}] {str(r)[:150]}"


def approval_gate(state: PitchProbeState) -> dict:
    """
    THE INTERRUPT NODE.

    Pauses the graph after all specialists finish, presenting the VC with:
    - Summaries of the 3 specialist reports
    - An option to approve (default synthesis) or provide custom instructions

    Resume payload:
    - "y" / "yes" / "" → default synthesis
    - Anything else → treated as custom instructions injected into synthesizer prompt
    """
    print("\n" + "=" * 60)
    print("🛑 [approval_gate] All specialists complete. Awaiting VC review.")
    print("=" * 60)

    reports = state["specialist_reports"]
    summaries = [_summarize_report_for_approval(entry) for entry in reports]

    # Pause. This blocks until Command(resume=<value>) is provided.
    user_response = interrupt({
        "question": (
            "The specialist agents have completed their analysis. "
            "Approve default synthesis, or provide custom instructions to steer it."
        ),
        "startup_name": state["startup_name"],
        "specialist_summaries": summaries,
        "options": (
            "Reply 'y' / 'yes' / '' (empty) to approve default synthesis. "
            "Reply with any other text to inject it as custom synthesis instructions "
            "(e.g. 'focus on unit economics' or 'be more skeptical of market claims')."
        ),
    })

    # THIS CODE RUNS ONLY AFTER RESUME
    print(f"\n✅ [approval_gate] Resumed with response: {repr(user_response)}")

    response_stripped = str(user_response).strip().lower()
    if response_stripped in {"y", "yes", ""}:
        print("   → Approved. Proceeding with default synthesis.")
        return {"synthesis_custom_instructions": None}
    else:
        print(f"   → Custom instructions received: '{user_response}'")
        return {"synthesis_custom_instructions": str(user_response).strip()}

# ============================================================
# Node: synthesizer (now with custom instructions support)
# ============================================================

BASE_SYNTHESIS_SYSTEM_PROMPT = """You are a Senior Partner at a top-tier venture capital firm.

You have received 3 specialist reports about a startup — Market, Risk, and Team.

Your job is NOT to summarize — it's to REASON ACROSS them:
- Find alignments (multiple specialists agree on something → high signal)
- Find contradictions (specialists disagree → red flag or ambiguity to investigate)
- Find patterns (things visible only when combining reports)
- Identify what's NOT covered (gaps in the analysis)

RECOMMENDATION CRITERIA:
- strong_invest: rare, use only when 3+ reports converge on exceptional signals
- invest_with_caution: strong potential + addressable concerns
- neutral: mixed signals, needs more work before commitment
- weak_pass: concerns outweigh strengths, but not fatal
- strong_pass: serious problems, unlikely to justify further investigation

If specialist confidence is low, cap your recommendation confidence at MEDIUM.
Surface contradictions. VCs hate surprises later.
"""


def synthesizer(state: PitchProbeState) -> dict:
    reports = state["specialist_reports"]
    custom = state.get("synthesis_custom_instructions")

    # Build system prompt (with optional custom injection)
    if custom:
        system_prompt = (
            BASE_SYNTHESIS_SYSTEM_PROMPT
            + f"\n\n## ADDITIONAL VC-PROVIDED INSTRUCTIONS\n{custom}\n"
        )
        print(f"\n📝 [synthesizer] Using custom instructions: '{custom}'")
    else:
        system_prompt = BASE_SYNTHESIS_SYSTEM_PROMPT
        print(f"\n📝 [synthesizer] Using default synthesis prompt.")

    # Format reports into LLM-friendly text
    formatted = format_reports_for_llm(state["startup_name"], reports)

    # 1. Structured call (data layer — non-streamed)
    print("   → Generating structured FinalInvestmentReport...")
    final_report = synth_structured_llm.invoke([
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": formatted},
    ])

    # 2. Narrative call (streams tokens to consumer via tag)
    print("   → Generating narrative summary (streams live)...")
    narrative_prompt = (
        f"{formatted}\n\n"
        f"---\n\n"
        f"Produce a 3-4 paragraph narrative summary of your investment analysis. "
        f"Reference specific findings from the reports. Do not use lists — just flowing prose."
    )
    narrative_response = synth_narrative_llm.invoke([
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": narrative_prompt},
    ])

    # Combine for display
    formatted_final = format_final_report(final_report, reports)
    combined_summary = (
        f"{formatted_final}\n\n"
        f"## Narrative Analysis\n{narrative_response.content}"
    )

    return {
        "final_report": final_report,
        "final_summary": combined_summary,
    }

# ============================================================
# Build Graph
# ============================================================

def build_graph(checkpointer):
    builder = StateGraph(PitchProbeState)

    builder.add_node("validate", validate)
    builder.add_node("supervisor", supervisor)
    builder.add_node("market_specialist", market_specialist)
    builder.add_node("risk_specialist", risk_specialist)
    builder.add_node("team_specialist", team_specialist)
    builder.add_node("approval_gate", approval_gate)
    builder.add_node("synthesizer", synthesizer)

    builder.add_edge(START, "validate")
    builder.add_conditional_edges("validate", route_after_validation,
                                   {"valid": "supervisor", "invalid": END})

    builder.add_conditional_edges("supervisor", route_to_specialists,
                                   ["market_specialist", "risk_specialist", "team_specialist"])

    # All specialists feed into approval_gate (fan-in)
    builder.add_edge("market_specialist", "approval_gate")
    builder.add_edge("risk_specialist", "approval_gate")
    builder.add_edge("team_specialist", "approval_gate")

    # Approval → synthesizer → END
    builder.add_edge("approval_gate", "synthesizer")
    builder.add_edge("synthesizer", END)

    return builder.compile(checkpointer=checkpointer)

# ============================================================
# Streaming Runner
# ============================================================

def run_analysis(graph, thread_id: str, startup_name: str) -> None:
    """
    Run a new analysis, handle any interrupts, stream tokens.
    Uses graph.stream() with v2 protocol (same as Part 6.6) — familiar and stable.
    """
    print("\n" + "=" * 60)
    print(f"🎬 Starting analysis | thread_id: {thread_id}")
    print(f"   Startup: {startup_name}")
    print("=" * 60)

    config = {"configurable": {"thread_id": thread_id}}
    current_input = {"startup_name": startup_name}

    # HITL loop — keep resuming until analysis completes (no more interrupts)
    while True:
        in_narrative = False
        narrative_chunks = 0

        for chunk in graph.stream(
            current_input,
            config=config,
            stream_mode=["updates", "messages"],
            version="v2",
        ):
            ctype = chunk["type"]

            if ctype == "updates":
                for node_name, state_update in chunk["data"].items():
                    print(f"\n✓ Node finished: {node_name}")

            elif ctype == "messages":
                msg, metadata = chunk["data"]
                tags = (metadata or {}).get("tags") or []
                if "synth-narrative" in tags and hasattr(msg, "content") and msg.content:
                    if not in_narrative:
                        print("\n\n📖 LIVE NARRATIVE BRIEFING:")
                        print("─" * 72)
                        in_narrative = True
                    print(msg.content, end="", flush=True)
                    narrative_chunks += 1

        if in_narrative:
            print()
            print("─" * 72)
            print(f"(narrative streamed in {narrative_chunks} chunks)")

        # Check if graph is paused at an interrupt
        snapshot = graph.get_state(config)
        if not snapshot.next:
            # Graph is complete
            break

        # Graph is paused — extract interrupt payload
        interrupt_payload = None
        for task in snapshot.tasks:
            if hasattr(task, "interrupts") and task.interrupts:
                interrupt_payload = task.interrupts[0].value
                break

        if interrupt_payload is None:
            print("\n⚠️  Graph is paused but no interrupt payload found. Aborting.")
            return

        # Show interrupt to user
        print("\n\n" + "🛑" * 30)
        print("GRAPH PAUSED — AWAITING VC REVIEW")
        print("🛑" * 30)
        print(f"\n📬 Interrupt payload:")
        print(f"   Question: {interrupt_payload['question']}")
        print(f"   Startup: {interrupt_payload['startup_name']}")
        print(f"\n   Specialist summaries:")
        for s in interrupt_payload['specialist_summaries']:
            print(f"     • {s}")
        print(f"\n   Options: {interrupt_payload['options']}")

        # Get VC response
        print()
        vc_response = input("👤 Your response: ").strip()

        print(f"\n▶️  Resuming with response: {repr(vc_response)}...")
        current_input = Command(resume=vc_response)

    # Analysis complete — print final report
    print("\n\n" + "=" * 60)
    print("🏁 ANALYSIS COMPLETE")
    print("=" * 60)
    final_state = graph.get_state(config).values
    if final_state.get("final_summary"):
        print(final_state["final_summary"])
    else:
        print("⚠️  No final summary produced.")


def resume_paused_analysis(graph, thread_id: str) -> None:
    """Resume a paused analysis from a previous process."""
    print("\n" + "=" * 60)
    print(f"↩️  Resuming paused analysis | thread_id: {thread_id}")
    print("=" * 60)

    config = {"configurable": {"thread_id": thread_id}}
    snapshot = graph.get_state(config)

    if not snapshot.next:
        print("⚠️  Thread is not paused (already complete). Final state:")
        if snapshot.values.get("final_summary"):
            print(snapshot.values["final_summary"])
        return

    print(f"📌 Currently paused at: {snapshot.next}")
    print(f"📊 Startup: {snapshot.values.get('startup_name')}")

    # Show pending interrupt
    interrupt_payload = None
    for task in snapshot.tasks:
        if hasattr(task, "interrupts") and task.interrupts:
            interrupt_payload = task.interrupts[0].value
            break

    if interrupt_payload:
        print(f"\n📬 Pending question: {interrupt_payload['question']}")
        print(f"\n   Specialist summaries:")
        for s in interrupt_payload['specialist_summaries']:
            print(f"     • {s}")
        print(f"\n   Options: {interrupt_payload['options']}")

    print()
    vc_response = input("👤 Your response: ").strip()

    print(f"\n▶️  Resuming with response: {repr(vc_response)}...")

    # Delegate to run_analysis using Command(resume=...) as the initial input
    # We can't easily reuse run_analysis since it accepts a startup_name, so we
    # implement a mini-loop here.
    in_narrative = False
    narrative_chunks = 0

    for chunk in graph.stream(
        Command(resume=vc_response),
        config=config,
        stream_mode=["updates", "messages"],
        version="v2",
    ):
        ctype = chunk["type"]

        if ctype == "updates":
            for node_name, state_update in chunk["data"].items():
                print(f"\n✓ Node finished: {node_name}")

        elif ctype == "messages":
            msg, metadata = chunk["data"]
            tags = (metadata or {}).get("tags") or []
            if "synth-narrative" in tags and hasattr(msg, "content") and msg.content:
                if not in_narrative:
                    print("\n\n📖 LIVE NARRATIVE BRIEFING:")
                    print("─" * 72)
                    in_narrative = True
                print(msg.content, end="", flush=True)
                narrative_chunks += 1

    if in_narrative:
        print()
        print("─" * 72)
        print(f"(narrative streamed in {narrative_chunks} chunks)")

    # Check if there was ANOTHER interrupt (unlikely but possible)
    snapshot2 = graph.get_state(config)
    if snapshot2.next:
        print("\n⚠️  Another interrupt fired. Re-run script to resume.")
        return

    print("\n\n" + "=" * 60)
    print("🏁 ANALYSIS COMPLETE")
    print("=" * 60)
    final_state = graph.get_state(config).values
    if final_state.get("final_summary"):
        print(final_state["final_summary"])

# ============================================================
# Main
# ============================================================

def main():
    print("=" * 60)
    print("🚀 Part 8.3 — PitchProbe with HITL Approval Gate")
    print("=" * 60)

    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    serde = JsonPlusSerializer(pickle_fallback=True)
    checkpointer = SqliteSaver(conn=conn, serde=serde)
    graph = build_graph(checkpointer)

    print("\nModes:")
    print("  1. Approve default synthesis  (thread: approve-airbnb)")
    print("  2. Custom instructions        (thread: custom-airbnb)")
    print("  3. Cross-restart test         (thread: restart-stripe)")
    print("     - Analysis pauses at approval → Ctrl+C to exit")
    print("     - Re-run and pick option 3 to resume from disk")
    print("  4. Resume by thread_id (specify)")

    choice = input("\nChoose mode (1/2/3/4): ").strip()

    if choice == "1":
        run_analysis(graph, "approve-airbnb-hitl", "Airbnb")
    elif choice == "2":
        run_analysis(graph, "custom-airbnb-hitl", "Airbnb")
    elif choice == "3":
        config = {"configurable": {"thread_id": "restart-stripe-hitl"}}
        snapshot = graph.get_state(config)
        if snapshot.next:
            print(f"\n🔄 Detected paused thread. Resuming...")
            resume_paused_analysis(graph, "restart-stripe-hitl")
        else:
            print("\n🆕 No paused thread found. Starting fresh...")
            print("   ⚠️  When 'GRAPH PAUSED' appears, press Ctrl+C to exit WITHOUT answering.")
            print("       Then rerun and pick option 3.\n")
            run_analysis(graph, "restart-stripe-hitl", "Stripe")
    elif choice == "4":
        tid = input("Enter thread_id: ").strip()
        resume_paused_analysis(graph, tid)
    else:
        print("Invalid choice.")
        sys.exit(1)


if __name__ == "__main__":
    main()