"""
Part 8.2 — Toy Interrupt Graph
================================
A minimal 3-node graph that demonstrates:
- interrupt() to pause execution
- Command(resume=...) to continue
- State persistence via checkpointer during the pause
- Cross-restart resume (bonus test)

Flow:
  START → generate_proposal → 🛑 approval_gate → publish_proposal → END
                                    ↓
                                (interrupt pauses here)
                                    ↓
                              Command(resume="y" or "n")
                                    ↓
                              publish OR cancel_proposal → END

Educational only — no LLM, no PitchProbe agents. Just interrupt mechanics.
"""

from __future__ import annotations

import sqlite3
import sys
from typing import Literal, Optional, TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

# ============================================================
# Config
# ============================================================

DB_PATH = "toy_interrupt.db"  # separate DB so we don't pollute pitchprobe_checkpoints.db

# ============================================================
# State
# ============================================================

class ProposalState(TypedDict):
    """Simple state tracking a proposal through the approval flow."""
    topic: str                                       # what the proposal is about
    draft: Optional[str]                             # generated content
    decision: Optional[Literal["approved", "rejected"]]
    final_status: Optional[str]                       # what happened at the end

# ============================================================
# Nodes
# ============================================================

def generate_proposal(state: ProposalState) -> dict:
    """
    Node 1: Generate a fake proposal draft.
    No LLM — just deterministic text so we can focus on the interrupt mechanics.
    """
    print(f"\n📝 [generate_proposal] Drafting proposal about: '{state['topic']}'")
    draft = f"PROPOSAL: We should invest $5M in a '{state['topic']}' initiative."
    print(f"   Draft: {draft}")
    return {"draft": draft}


def approval_gate(state: ProposalState) -> Command:
    """
    Node 2: THE INTERRUPT NODE.
    Pauses graph execution and waits for a human to approve or reject.

    Returns Command(goto=...) to route based on the human's decision.
    """
    print("\n🛑 [approval_gate] Reached the approval gate. About to pause...")

    # THIS IS THE KEY LINE. Everything below only runs AFTER the resume.
    decision = interrupt({
        "question": "Approve this proposal?",
        "draft": state["draft"],
        "options": "Reply 'y' to approve, 'n' to reject",
    })

    # This code runs ONLY AFTER Command(resume=<value>) is provided.
    # `decision` will be whatever the resumer passed.
    print(f"\n✅ [approval_gate] Resumed! Decision received: '{decision}'")

    if str(decision).lower().strip() in {"y", "yes", "true", "approve"}:
        return Command(update={"decision": "approved"}, goto="publish")
    else:
        return Command(update={"decision": "rejected"}, goto="cancel")


def publish_proposal(state: ProposalState) -> dict:
    """Node 3a: What happens on approval."""
    print(f"\n🚀 [publish_proposal] Publishing: {state['draft']}")
    return {"final_status": "PUBLISHED — proposal moved to next stage"}


def cancel_proposal(state: ProposalState) -> dict:
    """Node 3b: What happens on rejection."""
    print(f"\n🗑️  [cancel_proposal] Cancelling: {state['draft']}")
    return {"final_status": "CANCELLED — proposal rejected by reviewer"}

# ============================================================
# Build Graph
# ============================================================

def build_graph(checkpointer):
    builder = StateGraph(ProposalState)
    builder.add_node("generate_proposal", generate_proposal)
    builder.add_node("approval_gate", approval_gate)
    builder.add_node("publish", publish_proposal)
    builder.add_node("cancel", cancel_proposal)

    builder.add_edge(START, "generate_proposal")
    builder.add_edge("generate_proposal", "approval_gate")
    # approval_gate uses Command(goto=...) so no edges FROM it to publish/cancel
    # (edges would create ambiguity — Command(goto=) does the routing)
    builder.add_edge("publish", END)
    builder.add_edge("cancel", END)

    return builder.compile(checkpointer=checkpointer)

# ============================================================
# CLI Runner
# ============================================================

def run_new_analysis(graph, thread_id: str, topic: str) -> None:
    """Run a new proposal through the graph, handling any interrupts."""
    print("\n" + "=" * 60)
    print(f"🎬 Starting new proposal | thread_id: {thread_id}")
    print("=" * 60)

    config = {"configurable": {"thread_id": thread_id}}
    initial_input = {"topic": topic}

    # First run — should hit the interrupt
    stream = graph.stream_events(initial_input, config=config, version="v3")
    _ = stream.output  # drain the stream, triggering execution

    if not stream.interrupted:
        # Graph completed without interrupting — shouldn't happen in this toy
        print("⚠️  Graph completed without interrupting.")
        print(f"Final state: {stream.output}")
        return

    # Graph is paused. Show interrupt payload, ask user, resume.
    print("\n" + "🛑" * 30)
    print("GRAPH IS PAUSED — awaiting human input")
    print("🛑" * 30)

    interrupt_payload = stream.interrupts[0].value
    print(f"\n📬 Interrupt payload:")
    for k, v in interrupt_payload.items():
        print(f"   {k}: {v}")

    # Get human input
    print()
    answer = input("👤 Your response (y/n): ").strip()

    # Resume with the answer
    print(f"\n▶️  Resuming graph with answer: '{answer}'...")
    resumed = graph.stream_events(Command(resume=answer), config=config, version="v3")
    final_state = resumed.output

    print("\n" + "=" * 60)
    print("🏁 FINAL STATE")
    print("=" * 60)
    for k, v in final_state.items():
        print(f"   {k}: {v}")


def resume_existing(graph, thread_id: str) -> None:
    """Resume a previously-paused proposal (for cross-restart test)."""
    print("\n" + "=" * 60)
    print(f"↩️  Resuming paused thread: {thread_id}")
    print("=" * 60)

    config = {"configurable": {"thread_id": thread_id}}

    # Check current state — is it actually paused at an interrupt?
    snapshot = graph.get_state(config)
    if not snapshot.next:
        print("⚠️  Thread is not paused (no next tasks). Final state was:")
        for k, v in snapshot.values.items():
            print(f"   {k}: {v}")
        return

    print(f"📌 Currently paused at node(s): {snapshot.next}")
    print(f"📊 State so far:")
    for k, v in snapshot.values.items():
        print(f"   {k}: {v}")

    # Show the interrupt payload from the saved state
    # (In v3, tasks[0].interrupts[0].value gives us the pending question)
    if snapshot.tasks:
        for task in snapshot.tasks:
            if hasattr(task, "interrupts") and task.interrupts:
                print(f"\n📬 Pending interrupt:")
                for k, v in task.interrupts[0].value.items():
                    print(f"   {k}: {v}")

    print()
    answer = input("👤 Your response (y/n): ").strip()

    print(f"\n▶️  Resuming with answer: '{answer}'...")
    resumed = graph.stream_events(Command(resume=answer), config=config, version="v3")
    final_state = resumed.output

    print("\n" + "=" * 60)
    print("🏁 FINAL STATE")
    print("=" * 60)
    for k, v in final_state.items():
        print(f"   {k}: {v}")

# ============================================================
# Main — 3 tests
# ============================================================

def main():
    print("=" * 60)
    print("🚀 Part 8.2 — Toy Interrupt Graph")
    print("=" * 60)

    # Persistent checkpointer so we can test cross-restart resume
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    checkpointer = SqliteSaver(conn=conn)
    graph = build_graph(checkpointer)

    # Show what modes are available
    print("\nModes:")
    print("  1. New proposal — approve  (thread: demo-approve)")
    print("  2. New proposal — reject   (thread: demo-reject)")
    print("  3. Cross-restart test      (thread: demo-restart)")
    print("     Step 1: pauses the graph, exit script")
    print("     Step 2: rerun and select this mode again to resume")
    print("  4. Resume existing thread  (specify thread_id)")

    choice = input("\nChoose mode (1/2/3/4): ").strip()

    if choice == "1":
        run_new_analysis(graph, "demo-approve", "AI-powered coffee ordering")
    elif choice == "2":
        run_new_analysis(graph, "demo-reject", "Blockchain for napkins")
    elif choice == "3":
        # Check if the restart thread is already paused (we're in step 2)
        config = {"configurable": {"thread_id": "demo-restart"}}
        snapshot = graph.get_state(config)
        if snapshot.next:
            print("\n🔄 Detected paused thread 'demo-restart' from a previous run.")
            print("   Resuming it now (proves cross-restart persistence)...")
            resume_existing(graph, "demo-restart")
        else:
            print("\n🆕 No paused thread found. Starting fresh...")
            print("   ⚠️  After the interrupt appears, PRESS CTRL+C to exit")
            print("       WITHOUT answering. Then rerun this script and pick option 3.")
            print()
            run_new_analysis(graph, "demo-restart", "Quantum grocery delivery")
    elif choice == "4":
        thread_id = input("Enter thread_id to resume: ").strip()
        resume_existing(graph, thread_id)
    else:
        print("Invalid choice.")
        sys.exit(1)


if __name__ == "__main__":
    main()