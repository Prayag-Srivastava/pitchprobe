"""
Q&A chat over a finished analysis (Part 7 memory, served over HTTP).

Each analysis thread gets a sibling chat thread "<thread_id>:chat" in the same
checkpointer, so conversation history survives restarts.
"""

from __future__ import annotations

import threading
from typing import Annotated, Iterator, TypedDict

from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage, trim_messages
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from .settings import settings

_chat_graph = None
_lock = threading.Lock()

CHAT_SYSTEM_PROMPT = """You are PitchProbe's analyst assistant. A VC is asking follow-up
questions about a due-diligence report your agents produced. Answer from the report
below. If the report does not cover something, say so plainly instead of guessing,
and suggest what to investigate next.

=== REPORT ===
{report}
"""


class ChatState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    report_context: str


def _build_chat_graph(checkpointer, llm=None):
    if llm is None:
        provider, _, name = settings.chat_model.partition(":")
        if not name:  # bare model name
            provider, name = "", settings.chat_model
        try:  # shared factory: rate limiter + reasoning-model token floor
            from pitchprobe.llm import get_chat_model

            llm = get_chat_model("chat", model=name, provider=provider or None)
        except ImportError:
            from langchain.chat_models import init_chat_model

            llm = init_chat_model(settings.chat_model, temperature=0.3, max_tokens=4096)
    llm = llm.with_config({"tags": ["chat-answer"]})

    def respond(state: ChatState) -> dict:
        history = trim_messages(
            state["messages"],
            strategy="last",
            token_counter=len,  # count messages, not tokens: cheap and provider-agnostic
            max_tokens=settings.chat_history_window,
            start_on="human",
        )
        system = SystemMessage(CHAT_SYSTEM_PROMPT.format(report=state.get("report_context") or "(no report)"))
        return {"messages": [llm.invoke([system, *history])]}

    builder = StateGraph(ChatState)
    builder.add_node("respond", respond)
    builder.add_edge(START, "respond")
    builder.add_edge("respond", END)
    return builder.compile(checkpointer=checkpointer)


def get_chat_graph(checkpointer, llm=None):
    global _chat_graph
    with _lock:
        if _chat_graph is None or llm is not None:
            _chat_graph = _build_chat_graph(checkpointer, llm)
    return _chat_graph


def chat_thread_id(thread_id: str) -> str:
    return f"{thread_id}:chat"


def stream_chat(chat_graph, thread_id: str, message: str, report_context: str) -> Iterator[dict]:
    config = {"configurable": {"thread_id": chat_thread_id(thread_id)}}
    answer = []
    try:
        for msg, meta in chat_graph.stream(
            {"messages": [HumanMessage(message)], "report_context": report_context},
            config=config,
            stream_mode="messages",
        ):
            text = msg.content if isinstance(msg.content, str) else ""
            if text and "chat-answer" in ((meta or {}).get("tags") or []):
                answer.append(text)
                yield {"type": "chat_token", "text": text}
        yield {"type": "chat_completed", "answer": "".join(answer)}
    except Exception as exc:
        yield {"type": "error", "message": f"{type(exc).__name__}: {exc}"}


def chat_history(chat_graph, thread_id: str) -> list[dict]:
    snap = chat_graph.get_state({"configurable": {"thread_id": chat_thread_id(thread_id)}})
    msgs = (snap.values or {}).get("messages", [])
    return [{"role": "user" if m.type == "human" else "assistant", "content": m.content} for m in msgs]
