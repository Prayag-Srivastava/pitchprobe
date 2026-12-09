"""
Part 8.3: PitchProbe with Human-in-the-Loop Approval Gate
===========================================================

  START → validate → supervisor → [market, risk, team in parallel]
                                    ↓
                              🛑 approval_gate  ← PAUSES for VC review
                                    ↓ (or END if rejected)
                              synthesizer (with optional custom instructions)
                                    ↓
                                   END

At the gate the VC can:
  - Approve           press Enter or type 'y'
  - Steer synthesis   type instructions, e.g. "focus on unit economics"
  - Edit a report     type 'edit', pick agent + field + new value (edit-before-execute);
                      the edit is schema-validated and an invalid one re-asks
  - Inspect a report  'show market' / 'show risk' / 'show team'
  - Reject            type 'reject' (no synthesis runs)

API clients resume with Command(resume={"action": ..., "instructions": ..., "edits": ...});
see pitchprobe/graph/approval.py.

State is saved with SqliteSaver in pitchprobe_checkpoints.db, so a paused run
can be resumed after the Python process restarts.
"""

import sys

from pitchprobe.graph import build_graph
from pitchprobe.graph.checkpoint import sqlite_checkpointer
from pitchprobe.graph.runner import pending_interrupt, run_interactive


def main():
    print("=" * 60 + "\n🚀 Part 8.3: PitchProbe with HITL Approval Gate\n" + "=" * 60)
    graph = build_graph(checkpointer=sqlite_checkpointer(), with_approval=True)

    print("\nModes:")
    print("  1. Analyze Airbnb               (thread: approve-airbnb-hitl)")
    print("  2. Analyze Airbnb, then steer    (thread: custom-airbnb-hitl)")
    print("  3. Cross-restart test            (thread: restart-stripe-hitl)")
    print("     - when the gate appears, press Ctrl+C, re-run and pick 3 again")
    print("  4. Resume by thread_id")
    print("  5. Analyze any startup")
    print("\n  Ctrl+C stops a run at any point; finished steps are saved. Resume with option 4.")

    choice = input("\nChoose mode (1-5): ").strip()
    if choice == "1":
        run_interactive(graph, "approve-airbnb-hitl", "Airbnb")
    elif choice == "2":
        run_interactive(graph, "custom-airbnb-hitl", "Airbnb")
    elif choice == "3":
        tid = "restart-stripe-hitl"
        if pending_interrupt(graph, {"configurable": {"thread_id": tid}}):
            print("\n🔄 Detected paused thread. Resuming from disk...")
            run_interactive(graph, tid)
        else:
            print("\n🆕 No paused thread found. Starting fresh (Ctrl+C at the gate to test restart).")
            run_interactive(graph, tid, "Stripe")
    elif choice == "4":
        run_interactive(graph, input("Enter thread_id: ").strip())
    elif choice == "5":
        name = input("Startup name: ").strip()
        run_interactive(graph, input("thread_id: ").strip() or f"hitl-{name.lower()}", name)
    else:
        print("Invalid choice.")
        sys.exit(1)


if __name__ == "__main__":
    main()
