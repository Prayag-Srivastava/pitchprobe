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


def ensure_utf8_console() -> None:
    """
    Windows: when output is redirected (file, pipe, some IDE consoles) Python falls
    back to the ANSI code page and the emoji below raise UnicodeEncodeError.
    Switch stdout/stderr to UTF-8, replacing anything that still can't be shown.
    """
    import sys

    for stream in (sys.stdout, sys.stderr):
        try:
            if (stream.encoding or "").lower().replace("-", "") != "utf8":
                stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass

NODE_ICONS = {
    "validate": "🔍", "supervisor": "🧠", "market_specialist": "📊", "risk_specialist": "⚠️ ",
    "team_specialist": "👥", "approval_gate": "🛑", "synthesizer": "📝",
    "fact_check": "🔎", "critic": "🧐", "debate": "⚔️ ", "editor": "✏️ ",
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
    elif etype == "review_started":
        print(f"  🔎 [{agent}] reviewing (round {event.get('round', 0) + 1})...")
    elif etype == "review_complete" and agent == "fact_check":
        print(f"     ↳ claims: {event.get('counts')} · reliability {event.get('reliability')}")
    elif etype == "review_complete" and agent == "critic":
        revise = event.get("revise") or []
        print(f"     ↳ quality {event.get('quality')}/10"
              + (f" · sending back: {', '.join(revise)}" if revise else "")
              + (f" · contested: {len(event.get('contested') or [])}" if event.get("contested") else ""))
    elif etype == "debate_started":
        topics, skipped = event.get("topics", []), event.get("skipped") or []
        head = f"Debating {len(topics)} of {len(topics) + len(skipped)} contested points" if skipped else "Debating"
        print(f"  ⚔️  {head}: {'; '.join(topics)}")
        if skipped:
            print(f"     (not debated, PITCHPROBE_MAX_DEBATES={len(topics)}: {'; '.join(skipped)})")
    elif etype == "debate_verdict":
        print(f"     ↳ {event.get('topic')}: {event.get('winner')} wins. {event.get('verdict')}")
    elif etype == "model_fallback":
        print(f"  🔁 [{agent}] {event.get('from_model')}: {event.get('reason')}, switched to {event.get('to_model')}")
    elif etype == "review_skipped":
        print(f"  ⏭️  [{agent}] skipped ({event.get('reason')})")
    elif etype == "editor_complete":
        print(f"  ✏️  Editor softened {event.get('softened')} claim(s), fixed {event.get('fixes')} inconsistency(ies)")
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
        if str(update.get("supervisor_reasoning", "")).startswith("Supervisor failed"):
            print(f"     ⚠️  {update['supervisor_reasoning']}")
    elif node.endswith("_specialist"):
        for err in update.get("review_errors") or []:
            print(f"     ⚠️  {err}")
        for entry in update.get("specialist_reports") or []:
            report = entry["report"]
            if isinstance(report, str):
                print(f"     ✗ {entry['name']} FAILED: {report}")
            else:
                print(f"     → {entry['name']} report delivered (confidence: {getattr(report, 'confidence', '?')})")
    elif node == "approval_gate":
        print(f"     → Reviewer action: {update.get('review_action')}")
    elif node == "critic" and update.get("revision_feedback"):
        for agent, fb in update["revision_feedback"].items():
            print(f"     → {agent} must revise: {fb}")


class RunStopped(KeyboardInterrupt):
    """Ctrl+C during a run. The checkpoint up to the last finished step is kept."""


def iter_stream(graph, graph_input, config: dict, poll_seconds: float = 0.2, **stream_kwargs):
    """
    graph.stream(), but Ctrl+C always reaches the console.

    The run executes in a daemon thread and this generator waits on a queue
    with a short timeout. Waiting that way stays interruptible on Windows, where
    a main thread blocked on LangGraph's worker threads (parallel specialists,
    HTTP calls, retry back-off) may not see Ctrl+C until they all finish.
    ``durability="sync"`` saves each step's checkpoint before the next starts,
    so stopping mid-run never loses a finished step.
    """
    import contextvars
    import queue
    import threading

    q: "queue.Queue[tuple[str, Any]]" = queue.Queue()
    stream_kwargs.setdefault("durability", "sync")

    def worker():
        try:
            for chunk in graph.stream(graph_input, config=config, **stream_kwargs):
                q.put(("chunk", chunk))
            q.put(("done", None))
        except BaseException as exc:  # noqa: BLE001 - re-raised in the caller's thread
            q.put(("error", exc))

    ctx = contextvars.copy_context()  # keeps the CostTracker / tracing context
    threading.Thread(target=ctx.run, args=(worker,), daemon=True, name="pitchprobe-run").start()
    try:
        while True:
            try:
                kind, item = q.get(timeout=poll_seconds)
            except queue.Empty:
                continue
            if kind == "chunk":
                yield item
            elif kind == "error":
                raise item
            else:
                return
    except KeyboardInterrupt as exc:
        raise RunStopped() from exc


def stop_message(thread_id: str) -> str:
    return (
        "\n\n⏹  Stopped (Ctrl+C). Every finished step is saved in the checkpoint.\n"
        f"   Resume later with thread_id '{thread_id}' (option 4 in part8_3, or "
        f"run_interactive(graph, '{thread_id}')).\n"
        "   An LLM call that was still running is discarded and will run again on resume."
    )


def stream_once(graph, graph_input, config: dict) -> Optional[dict]:
    """Stream until the run ends or pauses. Returns the interrupt payload if paused."""
    in_narrative, chunks = False, 0
    for chunk in iter_stream(graph, graph_input, config,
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
    review = payload.get("review") or {}
    if review.get("fact_check"):
        fc = review["fact_check"]
        print(f"\n   Fact-check: reliability {fc['reliability']} · {fc['counts']}")
        for f in fc.get("flagged", [])[:5]:
            print(f"     ✗ {f}")
    if review.get("critic"):
        print(f"   Critic quality: {review['critic']['quality']}/10 · revision rounds: {review.get('review_rounds', 0)}")
    for err in review.get("errors", []):
        print(f"   ⚠️  {err}")
    for d in review.get("debates", []):
        print(f"   Debate: {d['topic']} → {d['winner']}: {d['verdict']}")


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
                    ask: Callable[[str], str] = input, budget_usd: Optional[float] = None,
                    exit_on_stop: bool = True) -> dict:
    """
    Start (or, with startup_name=None, resume) a run and handle every interrupt.

    Every LLM call is counted by a CostTracker (Part 9) and the run is tagged for
    LangSmith (Part 10); tracing itself is on only when LANGSMITH_TRACING=true.

    Ctrl+C at any point (while agents run, or at the approval prompt) stops the
    run and prints how to resume. With ``exit_on_stop`` the process exits right
    away (code 130) instead of waiting for in-flight HTTP calls in worker threads;
    otherwise ``RunStopped`` is raised.
    """
    try:
        return _run_interactive(graph, thread_id, startup_name, ask, budget_usd)
    except (KeyboardInterrupt, EOFError):
        print(stop_message(thread_id), flush=True)
        if not exit_on_stop:
            raise RunStopped()
        import os
        import sys

        sys.stdout.flush()
        sys.stderr.flush()
        # LangGraph's worker threads are non-daemon; a normal exit would wait for
        # their HTTP calls and retries. Checkpoints are already committed.
        os._exit(130)


def _run_interactive(graph, thread_id: str, startup_name: Optional[str],
                     ask: Callable[[str], str], budget_usd: Optional[float]) -> dict:
    from pitchprobe.middleware.cost import CostTracker
    from pitchprobe.observability.tracing import run_config

    ensure_utf8_console()
    tracker = CostTracker(budget_usd=budget_usd)
    label = startup_name or graph.get_state({"configurable": {"thread_id": thread_id}}).values.get(
        "startup_name", thread_id)
    config = run_config(label, thread_id, tracker=tracker)
    graph_input: Any = {"startup_name": startup_name} if startup_name is not None else None
    if graph_input is None:
        payload = pending_interrupt(graph, config)
        snapshot = graph.get_state(config)
        if payload is not None:
            graph_input = Command(resume=ask_review(payload, ask))
        elif snapshot.next:
            # Stopped mid-run (Ctrl+C): continue from the last saved step.
            print(f"↩️  Resuming '{thread_id}' from its checkpoint (next: {', '.join(snapshot.next)})")
            graph_input = None
        else:
            print("Thread is not paused." if snapshot.values else f"No saved run with thread_id '{thread_id}'.")
            return snapshot.values
    with tracker:
        while True:
            payload = stream_once(graph, graph_input, config)
            if payload is None:
                break
            graph_input = Command(resume=ask_review(payload, ask))
    values = graph.get_state(config).values
    print("\n\n" + "=" * 60 + "\n🏁 ANALYSIS COMPLETE\n" + "=" * 60)
    print(values.get("final_memo") or values.get("final_summary") or "⚠️  No final summary produced.")
    usage = tracker.summary()
    print(f"\n💰 {usage['total_tokens']:,} tokens · ${usage['total_cost_usd']:.4f} "
          f"across {sum(m['calls'] for m in usage['by_model'].values())} LLM calls")
    if usage.get("by_agent"):
        print("\nTokens per agent:\n" + tracker.table())
    if values.get("review_errors"):
        print("⚠️  Review steps that degraded: " + "; ".join(values["review_errors"]))
    return {**values, "usage": usage}


def run_to_end(graph, graph_input, config: dict) -> dict:
    """graph.invoke() replacement for scripts: same result, but Ctrl+C stops it at once."""
    last: dict = {}
    for chunk in iter_stream(graph, graph_input, config, stream_mode="values"):
        last = chunk
    return last


def exit_on_ctrl_c(thread_id: str) -> None:
    """Print the resume hint and exit now (worker threads would otherwise delay the exit)."""
    import os
    import sys

    print(stop_message(thread_id), flush=True)
    sys.stderr.flush()
    os._exit(130)
