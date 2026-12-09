"""
Part 10: Observability, testing and evals
=========================================

1. LangSmith tracing
   Add to ai-service/.env:
       LANGSMITH_TRACING=true
       LANGSMITH_API_KEY=lsv2_...
       LANGSMITH_PROJECT=pitchprobe
   Every node, agent, tool call and LLM call then shows up as one trace per run,
   named "pitchprobe:<startup>" and tagged/filterable by startup and thread.

2. LangSmith Studio (visual debugger)
       pip install -U "langgraph-cli[inmem]"
       langgraph dev            # uses langgraph.json -> pitchprobe/studio.py
   Step through the graph, inspect state at each node, answer the approval
   interrupt, and fork a run from any checkpoint. Agent Chat UI can connect to
   the same local server.

3. Tests (offline, no API keys):  pytest
   Live smoke tests:              pytest --live -m live

4. Evals:                         python -m evals.run_evals --limit 2
                                  python -m evals.run_evals --langsmith --judge

This script runs one traced analysis and tells you where to find it.
"""

import sys

from pitchprobe.graph import build_graph
from pitchprobe.graph.runner import exit_on_ctrl_c, run_to_end
from pitchprobe.middleware.cost import CostTracker
from pitchprobe.observability.tracing import configure_tracing, run_config


def main():
    startup = sys.argv[1] if len(sys.argv) > 1 else "Airbnb"
    active = configure_tracing("pitchprobe")
    print("=" * 60 + "\n🔭 Part 10: Observability\n" + "=" * 60)
    print("LangSmith tracing:", "ON" if active else "OFF (set LANGSMITH_TRACING=true and LANGSMITH_API_KEY)")

    tracker = CostTracker()
    cfg = run_config(startup, tracker=tracker, tags=["part10"])
    try:
        with tracker:
            out = run_to_end(build_graph(with_approval=False), {"startup_name": startup}, cfg)
    except KeyboardInterrupt:
        exit_on_ctrl_c(cfg["configurable"]["thread_id"])

    print(f"\nRun name: {cfg['run_name']}  thread_id: {cfg['configurable']['thread_id']}")
    print(f"Tokens: {tracker.total_tokens:,}  cost: ${tracker.total_cost:.4f}")
    if active:
        print("Open https://smith.langchain.com → project 'pitchprobe' → filter by tag 'part10'.")
    print("\n" + (out.get("final_memo") or out.get("final_summary") or ""))


if __name__ == "__main__":
    main()
