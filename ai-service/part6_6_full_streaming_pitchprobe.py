"""
Part 6.6 of PitchProbe: Full Streaming Multi-Agent System
==========================================================

The graph, agents and synthesizer now live in the ``pitchprobe`` package; this
file is the demo that runs them with full streaming (no approval gate):

  1. Dual-LLM synthesizer: structured FinalInvestmentReport (data layer)
     + streamed prose tagged "synth-narrative" (UX layer)
  2. Supervisor tagged "nostream" to keep internal tokens out of the stream
  3. stream_mode=["updates", "messages", "custom"] at once
  4. Custom events from tools via get_stream_writer (pitchprobe.tools.events)

The names below are re-exported because Part 7 scripts import them from here.
Importing this module no longer builds any LLM or agent.
"""

from pitchprobe.agents.schemas import (  # noqa: F401  (re-exports for Part 7 scripts)
    FinalInvestmentReport,
    MarketResearchReport,
    RiskReport,
    SupervisorDecision,
    TeamReport,
)
from pitchprobe.graph import builder as _builder
from pitchprobe.graph.formatting import format_final_report, format_reports_for_llm  # noqa: F401
from pitchprobe.graph.runner import render_custom_event, render_node_complete, stream_once  # noqa: F401
from pitchprobe.graph.state import PitchProbeState  # noqa: F401


def build_graph(checkpointer=None, store=None):
    """Part 6.6 graph: validate → supervisor → specialists → synthesizer (no HITL gate)."""
    return _builder.build_graph(checkpointer=checkpointer, store=store, with_approval=False)


def run_streaming(graph, startup_name: str, thread_id: str | None = None) -> dict:
    """Run the graph with full streaming and return the final state values."""
    print("\n" + "═" * 72 + f"\n🚀 LIVE ANALYSIS: {startup_name}\n" + "═" * 72)
    config = {"configurable": {"thread_id": thread_id}} if thread_id else {}
    final_state: dict = {}
    for chunk in graph.stream({"startup_name": startup_name}, config=config,
                              stream_mode=["updates", "messages", "custom"], version="v2"):
        if chunk["type"] == "custom":
            render_custom_event(chunk["data"])
        elif chunk["type"] == "updates":
            for node, update in chunk["data"].items():
                render_node_complete(node, update)
                final_state.update(update or {})
        elif chunk["type"] == "messages":
            msg, meta = chunk["data"]
            if "synth-narrative" in ((meta or {}).get("tags") or []) and getattr(msg, "content", None):
                print(msg.content, end="", flush=True)
    print()
    return final_state


def main():
    print("🚀 PitchProbe — Part 6.6: Full Streaming Multi-Agent System\n" + "=" * 72)
    graph = build_graph()

    print("\n\n🧪 TEST 1: Airbnb (deck loaded)")
    final = run_streaming(graph, "Airbnb")
    print(final.get("final_summary", ""))

    print("\n\n🧪 TEST 2: Stripe (no deck)")
    final = run_streaming(graph, "Stripe")
    print(final.get("final_summary", ""))

    print("\n\n🧪 TEST 3: Empty name (validation gate)")
    final = run_streaming(graph, "")
    if not final.get("is_valid"):
        print(f"\n[Validation gate stopped execution: {final.get('validation_message')}]")


if __name__ == "__main__":
    main()
