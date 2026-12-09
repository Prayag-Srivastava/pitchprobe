"""
Console runner: streams a run (updates + custom tool events + narrative tokens)
and drives the approval gate from the terminal, including report editing.

This is the console stand-in for the WebSocket UI. A server would do the same
loop but forward each chunk to the client and take the resume value from it.
"""

from __future__ import annotations

import json
from typing import Any, Callable, Optional

from langgraph.types import Command

from pitchprobe.graph.synthesizer import NARRATIVE_TAG

NODE_ICONS = {
    "validate": "🔍", "supervisor": "🧠", "market_specialist": "📊", "risk_specialist": "⚠️ ",
    "team_specialist": "👥", "approval_gate": "🛑", "synthesizer": "📝",
}
AGENT_ICONS = {"market": "📊", "risk": "⚠️ ", "team": "👥"}


def render_custom_event(event: dict) -> None:
    etype, agent = event.get("event", "?"), event.get("agent", "?")
    icon = AGENT_ICONS.get(agent, "🔧")
    if etype == "discovery_started":
        print(f"  {icon} [{agent}] 📚 Checking available pitch decks...")
    elif etype == "discovery_complete":
        decks = event.get("decks_found") or []
        print(f"     ↳ Found decks: {', '.join(decks)}" if decks else "     ↳ No decks loaded")
    elif etype == "rag_search_started":
        print(f"  {icon} [{agent}] 🔍 Deck search: '{event.get('query')}' in '{event.get('deck')}'")
    elif etype == "rag_search_complete":
        score = event.get("top_score")
        print(f"     ↳ Got {event.get('chunks_found', 0)} chunks" + (f" (top score: {score:.2f})" if score is not None else ""))
    elif etype == "web_search_started":
        print(f"  {icon} [{agent}] 🌐 Web search: '{event.get('query')}'")
    elif etype == "web_search_complete":
        print(f"     ↳ Got {event.get('results_count', '?')} results")
    else:
        print(f"  {icon} [{agent}] {etype}: {event}")


def render_node_complete(node: str, update: Any) -> None:
    if node == "__interrupt__":
        return
    print(f"\n{NODE_ICONS.get(node, '•')} ✓ Node finished: {node}")
    update = update or {}
    if node == "validate":
        print(f"     → {update.get('validation_message')}")
    elif node == "supervisor":
        print(f"     → Specialists chosen: {', '.join(update.get('specialists_to_run', []))}")
    elif node.endswith("_specialist"):
        for entry in update.get("specialist_reports") or []:
            conf = getattr(entry["report"], "confidence", "n/a (failed)")
            print(f"     → {entry['name']} report delivered (confidence: {conf})")
    elif node == "approval_gate":
        print(f"     → Reviewer action: {update.get('review_action')}")


def stream_once(graph, graph_input, config: dict) -> Optional[dict]:
    """Stream until the run ends or pauses. Returns the interrupt payload if paused."""
    in_narrative, chunks = False, 0
    for chunk in graph.stream(graph_input, config=config,
                              stream_mode=["updates", "messages", "custom"], version="v2"):
        ctype = chunk["type"]
        if ctype == "custom":
            render_custom_event(chunk["data"])
        elif ctype == "updates":
            for node, update in chunk["data"].items():
                render_node_complete(node, update)
        elif ctype == "messages":
            msg, meta = chunk["data"]
            if NARRATIVE_TAG in ((meta or {}).get("tags") or []) and getattr(msg, "content", None):
                if not in_narrative:
                    print("\n\n📖 LIVE NARRATIVE BRIEFING:\n" + "─" * 72)
                    in_narrative = True
                print(msg.content, end="", flush=True)
                chunks += 1
    if in_narrative:
        print("\n" + "─" * 72 + f"\n(narrative streamed in {chunks} chunks)")
    return pending_interrupt(graph, config)


def pending_interrupt(graph, config: dict) -> Optional[dict]:
    snapshot = graph.get_state(config)
    for task in snapshot.tasks:
        if getattr(task, "interrupts", None):
            return task.interrupts[0].value
    return None


def print_interrupt(payload: dict) -> None:
    print("\n\n" + "🛑" * 30 + "\nGRAPH PAUSED: AWAITING VC REVIEW\n" + "🛑" * 30)
    if payload.get("error"):
        print(f"\n❗ Your last response was not accepted: {payload['error']}")
    print(f"\n   {payload.get('question')}\n   Startup: {payload.get('startup_name')}\n\n   Specialist summaries:")
    for s in payload.get("specialist_summaries", []):
        print(f"     • {s}")


def ask_review(payload: dict, ask: Callable[[str], str] = input) -> Any:
    """Interactive prompt. Returns a resume value for the approval gate."""
    print_interrupt(payload)
    print("\n   [Enter] approve · type instructions · 'edit' to change a report · 'show <agent>' · 'reject'")
    while True:
        text = ask("👤 Your response: ").strip()
        if text.lower().startswith("show"):
            agent = text[4:].strip()
            report = payload.get("reports", {}).get(agent)
            print(json.dumps(report, indent=2) if report is not None else f"   No report named {agent!r}.")
            continue
        if text.lower() != "edit":
            return text
        edits: dict = {}
        while True:
            agent = ask("   Agent to edit (market/risk/team, blank to finish): ").strip()
            if not agent:
                break
            field = ask("   Field name: ").strip()
            raw = ask("   New value (JSON, e.g. \"$12B\" or [\"a\",\"b\"]): ").strip()
            try:
                value = json.loads(raw)
            except json.JSONDecodeError:
                value = raw  # treat as a plain string
            edits.setdefault(agent, {})[field] = value
        if not edits:
            continue
        instructions = ask("   Optional synthesis instructions (blank for none): ").strip()
        return {"action": "edit", "edits": edits, "instructions": instructions or None}


def run_interactive(graph, thread_id: str, startup_name: Optional[str] = None,
                    ask: Callable[[str], str] = input) -> dict:
    """Start (or, with startup_name=None, resume) a run and handle every interrupt."""
    config = {"configurable": {"thread_id": thread_id}}
    graph_input: Any = {"startup_name": startup_name} if startup_name is not None else None
    if graph_input is None:
        payload = pending_interrupt(graph, config)
        if payload is None:
            print("Thread is not paused.")
            return graph.get_state(config).values
        graph_input = Command(resume=ask_review(payload, ask))
    while True:
        payload = stream_once(graph, graph_input, config)
        if payload is None:
            break
        graph_input = Command(resume=ask_review(payload, ask))
    values = graph.get_state(config).values
    print("\n\n" + "=" * 60 + "\n🏁 ANALYSIS COMPLETE\n" + "=" * 60)
    print(values.get("final_summary") or "⚠️  No final summary produced.")
    return values
