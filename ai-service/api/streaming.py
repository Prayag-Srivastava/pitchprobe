"""
Translate a LangGraph run into a flat stream of JSON events (Part 6 -> Part 12).

Event types (shared contract with the Express worker and the Next.js UI):
  run_started      {thread_id}
  node_started     {node}
  node_completed   {node, update}
  agent_token      {node, text}          LLM tokens from specialist agents ("thoughts")
  narrative_token  {text}                synthesizer narrative (tag: synth-narrative)
  tool_event       {...custom payload}   get_stream_writer() events from tools
  interrupt        {payload}             graph paused, waiting for approval
  completed        {status, final_report, final_summary, health}  (see health.py)
  error            {message}
"""

from __future__ import annotations

import logging
import threading
from typing import Any, Iterator

from .health import _RATE_LIMIT, assess_run
from .serialization import to_jsonable

log = logging.getLogger("pitchprobe.api")

_running: set[str] = set()
_running_lock = threading.Lock()


class ThreadBusy(RuntimeError):
    pass


def _message_text(msg: Any) -> str:
    content = getattr(msg, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):  # content blocks
        return "".join(b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text")
    return ""


def pending_interrupt(snapshot) -> Any | None:
    interrupts = getattr(snapshot, "interrupts", None) or ()
    if interrupts:
        return interrupts[0].value
    for task in snapshot.tasks or ():
        if getattr(task, "interrupts", None):
            return task.interrupts[0].value
    return None


def describe_state(graph, thread_id: str) -> dict:
    """Status of a thread, derived from its latest checkpoint."""
    config = {"configurable": {"thread_id": thread_id}}
    snapshot = graph.get_state(config)
    values = snapshot.values or {}
    if not values:
        return {"thread_id": thread_id, "status": "not_found"}
    intr = pending_interrupt(snapshot)
    if intr is not None:
        status = "awaiting_approval"
    elif snapshot.next:
        status = "running" if thread_id in _running else "stalled"
    elif values.get("is_valid") is False:
        status = "invalid"
    else:
        status = "completed"
    health = assess_run(values) if status == "completed" else None
    return {
        "thread_id": thread_id,
        "status": status,
        "next": list(snapshot.next or ()),
        "interrupt": to_jsonable(intr),
        "startup_name": values.get("startup_name"),
        "validation_message": values.get("validation_message"),
        "specialist_reports": to_jsonable(values.get("specialist_reports") or []),
        "final_report": to_jsonable(values.get("final_report")),
        # The Editor's memo is the finished report when the review loop ran;
        # final_summary stays the field the backend/UI read, so put the memo there.
        "final_summary": values.get("final_memo") or values.get("final_summary"),
        "final_memo": values.get("final_memo"),
        "review": _review(values),
        "health": health,
    }


def _review(values: dict) -> Any:
    if not values.get("fact_check") and not values.get("critique"):
        return None
    try:
        from pitchprobe.graph.review import review_summary

        return to_jsonable(review_summary(values))
    except Exception:  # never break status reads over a summary
        return None


def stream_run(graph, thread_id: str, graph_input: Any) -> Iterator[dict]:
    """Synchronous generator; the FastAPI layer iterates it in a worker thread."""
    with _running_lock:
        if thread_id in _running:
            raise ThreadBusy(thread_id)
        _running.add(thread_id)
    config: dict = {"configurable": {"thread_id": thread_id}, "recursion_limit": 60}
    tracker = None
    try:
        from pitchprobe.middleware.cost import CostTracker

        tracker = CostTracker()
        config["callbacks"] = [tracker]
    except ImportError:  # legacy layout
        pass
    try:
        yield {"type": "run_started", "thread_id": thread_id}
        for chunk in graph.stream(
            graph_input,
            config=config,
            stream_mode=["updates", "messages", "custom", "tasks"],
            version="v2",
        ):
            ctype, data = chunk["type"], chunk["data"]
            if ctype == "tasks":
                # task start events have "input"; task results have "result"
                if "input" in data and data.get("name"):
                    yield {"type": "node_started", "node": data["name"]}
            elif ctype == "updates":
                for node, update in (data or {}).items():
                    if node == "__interrupt__":
                        continue  # reported once below from get_state
                    yield {"type": "node_completed", "node": node, "update": to_jsonable(update)}
            elif ctype == "messages":
                msg, meta = data
                meta = meta or {}
                tags = meta.get("tags") or []
                if "nostream" in tags:
                    continue
                text = _message_text(msg)
                if not text:
                    continue
                if "synth-narrative" in tags:
                    yield {"type": "narrative_token", "text": text}
                else:
                    yield {"type": "agent_token", "node": meta.get("langgraph_node"), "text": text}
            elif ctype == "custom":
                payload = to_jsonable(data)
                yield {"type": "tool_event", **(payload if isinstance(payload, dict) else {"data": payload})}

        if tracker is not None and tracker.by_agent:
            log.info("Run %s tokens per agent:\n%s", thread_id, tracker.table())
        state = describe_state(graph, thread_id)
        if state["status"] == "awaiting_approval":
            yield {"type": "interrupt", "payload": state["interrupt"]}
        else:
            yield {
                "type": "completed",
                "status": state["status"],
                "final_report": state.get("final_report"),
                "final_summary": state.get("final_summary"),
                "final_memo": state.get("final_memo"),
                "review": state.get("review"),
                "validation_message": state.get("validation_message"),
                "usage": tracker.summary() if tracker is not None else None,
                "health": state.get("health"),
            }
    except Exception as exc:  # surfaced to the client instead of a broken stream
        log.exception("Run %s failed", thread_id)
        message = f"{type(exc).__name__}: {exc}"
        yield {"type": "error", "message": message, "rate_limited": bool(_RATE_LIMIT.search(message))}
    finally:
        with _running_lock:
            _running.discard(thread_id)
