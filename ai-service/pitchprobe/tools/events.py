"""
Custom stream events.

Tools call ``emit({...})``. Inside a LangGraph run the event goes to the
"custom" stream mode (what the WebSocket layer forwards to the UI). Outside a
graph, for example when an agent is invoked on its own, it is printed instead.
"""

from __future__ import annotations


def emit(event: dict) -> None:
    try:
        from langgraph.config import get_stream_writer

        get_stream_writer()(event)
    except Exception:
        print(f"   [event:{event.get('event', '?')}] {event}")
