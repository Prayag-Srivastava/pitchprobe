"""
Part 7.5 — Chat With Long-Term User Memory
===========================================
Extends Part 7.4 with a LangGraph Store for cross-session user memory:
- User preferences (response style, focus areas) persist forever
- Analysis history is tracked per user across all sessions and processes
- SqliteStore lives in the same DB file as SqliteSaver — one file, two tables

Demonstrates:
- Store + Checkpointer coexistence
- Runtime[Context] pattern for injecting per-invocation identity (user_id)
- Cross-thread AND cross-session memory (not just cross-thread within a process)
- Namespace design for multi-tenant data

Prerequisites:
- Run `part7_3_write_analysis.py` first to populate the DB with Airbnb + Stripe.
"""

from __future__ import annotations

from pitchprobe import config  # model name comes from .env (PITCHPROBE_MODEL)

import os
import sqlite3
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Annotated, Optional, TypedDict

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.runtime import Runtime
from langgraph.store.sqlite import SqliteStore

from part6_6_full_streaming_pitchprobe import build_graph as build_analysis_graph

load_dotenv()

# ============================================================
# Configuration
# ============================================================

DB_PATH = "pitchprobe_checkpoints.db"

CHAT_LLM = init_chat_model(
    config.DEFAULT_MODEL,
    model_provider=config.DEFAULT_PROVIDER,
    temperature=0.4,
    max_tokens=config.max_tokens_for(1024),
)

# ============================================================
# Runtime Context (identity — separate from state)
# ============================================================

@dataclass
class Context:
    """
    Per-invocation context injected via graph.invoke(context=Context(...)).

    Distinct from state:
    - State: what this conversation contains (messages, analysis, etc.)
    - Context: WHO is talking (identity) — never checkpointed
    """
    user_id: str

# ============================================================
# State Schema (same as 7.4)
# ============================================================

class ChatState(TypedDict):
    messages: Annotated[list, add_messages]
    analysis_thread_id: str
    analysis_context: str

# ============================================================
# Store Helpers — Preferences
# ============================================================

def prefs_namespace(user_id: str) -> tuple:
    return (user_id, "preferences")


def load_preferences(store: SqliteStore, user_id: str) -> dict:
    """Load all preferences for a user as a flat dict."""
    items = store.search(prefs_namespace(user_id))
    prefs = {}
    for item in items:
        # We store each preference as a separate item, keyed by preference name
        # value is like {"value": "concise"}
        prefs[item.key] = item.value.get("value", "")
    return prefs


def save_preference(store: SqliteStore, user_id: str, key: str, value: str) -> None:
    """Save/update a single preference."""
    store.put(
        prefs_namespace(user_id),
        key,
        {"value": value, "updated_at": datetime.now(timezone.utc).isoformat()},
    )

# ============================================================
# Store Helpers — Analysis History
# ============================================================

def history_namespace(user_id: str) -> tuple:
    return (user_id, "analyses_history")


def load_analyses_history(store: SqliteStore, user_id: str) -> list[dict]:
    """Load all analyses this user has ever run, sorted newest first."""
    items = store.search(history_namespace(user_id))
    entries = [item.value for item in items]
    # Sort by analyzed_at desc
    entries.sort(key=lambda e: e.get("analyzed_at", ""), reverse=True)
    return entries


def record_analysis(store: SqliteStore, user_id: str, thread_id: str, startup_name: str, recommendation: str) -> None:
    """Record that this user has an analysis in the checkpointer."""
    store.put(
        history_namespace(user_id),
        thread_id,  # thread_id is a natural unique key
        {
            "thread_id": thread_id,
            "startup_name": startup_name,
            "recommendation": recommendation,
            "analyzed_at": datetime.now(timezone.utc).isoformat(),
        },
    )


def bootstrap_analyses_history(store: SqliteStore, analysis_graph, user_id: str) -> int:
    """
    Idempotent: for every analysis in the checkpointer that doesn't yet have
    a store entry for this user, add one.

    Returns count of NEW entries created.
    """
    # Discover analyses in checkpointer
    seen_threads = set()
    for ct in analysis_graph.checkpointer.list(None):
        seen_threads.add(ct.config["configurable"]["thread_id"])

    # Existing store entries for this user
    existing_keys = {item.key for item in store.search(history_namespace(user_id))}

    new_count = 0
    for thread_id in seen_threads:
        if thread_id in existing_keys:
            continue

        # Get full state to extract report metadata
        snapshot = analysis_graph.get_state({"configurable": {"thread_id": thread_id}})
        if not snapshot.values:
            continue

        final_report = snapshot.values.get("final_report")
        if final_report is None:
            continue

        record_analysis(
            store,
            user_id,
            thread_id,
            final_report.startup_name,
            final_report.investment_recommendation,
        )
        new_count += 1

    return new_count

# ============================================================
# Analysis Loading (same as 7.4)
# ============================================================

def format_analysis_for_chat(final_report) -> str:
    lines = [
        f"# Investment Analysis: {final_report.startup_name}",
        "",
        f"## Recommendation: {final_report.investment_recommendation.upper()}",
        f"**Confidence:** {final_report.confidence_in_recommendation}",
        "",
        "## Executive Summary",
        final_report.executive_summary,
        "",
        "## Key Strengths",
    ]
    for i, s in enumerate(final_report.key_strengths, 1):
        lines.append(f"{i}. {s}")

    lines.extend(["", "## Key Concerns"])
    for i, c in enumerate(final_report.key_concerns, 1):
        lines.append(f"{i}. {c}")

    if final_report.red_flags:
        lines.extend(["", "## 🚩 Red Flags"])
        for i, rf in enumerate(final_report.red_flags, 1):
            lines.append(f"{i}. {rf}")

    if final_report.cross_cutting_insights:
        lines.extend(["", "## Cross-Cutting Insights"])
        for i, ci in enumerate(final_report.cross_cutting_insights, 1):
            lines.append(f"{i}. {ci}")

    if final_report.due_diligence_next_steps:
        lines.extend(["", "## Due Diligence Next Steps"])
        for i, dd in enumerate(final_report.due_diligence_next_steps, 1):
            lines.append(f"{i}. {dd}")

    lines.extend(["", "## Overall Reasoning", final_report.overall_reasoning])
    return "\n".join(lines)


def load_analysis_context(analysis_graph, analysis_thread_id: str) -> Optional[str]:
    config = {"configurable": {"thread_id": analysis_thread_id}}
    snapshot = analysis_graph.get_state(config)
    if not snapshot.values:
        return None
    final_report = snapshot.values.get("final_report")
    if final_report is None:
        return None
    return format_analysis_for_chat(final_report)

# ============================================================
# Chat Node — NOW WITH Runtime[Context]
# ============================================================

CHAT_SYSTEM_PROMPT_TEMPLATE = """You are a senior investment analyst assistant helping a VC \
review a startup analysis.

{preferences_section}

You have access to a completed multi-agent analysis report below.

Your job:
- Answer questions clearly, grounded in the report
- Quote specific facts from the report when relevant
- If the user asks something the report doesn't cover, say so — do NOT invent facts
- Be conversational but professional

---

# ANALYSIS REPORT

{analysis_context}

---

Answer based on the report above. Do not use outside knowledge unless explicitly asked \
to speculate — and flag speculation clearly.
"""


def format_preferences_section(prefs: dict) -> str:
    """Build the preferences block for the system prompt, or empty if no prefs."""
    if not prefs:
        return ""

    lines = ["## USER PREFERENCES (respect these in every answer)"]
    for k, v in prefs.items():
        lines.append(f"- **{k}**: {v}")
    lines.append("")
    return "\n".join(lines)


def chat_node(state: ChatState, runtime: Runtime[Context]) -> dict:
    """
    Chat node with Runtime[Context] — first real use of this pattern.

    - Reads user_id from runtime.context
    - Reads preferences from runtime.store (cross-thread memory)
    - Injects preferences into system prompt
    - Calls LLM with full conversation history
    """
    user_id = runtime.context.user_id

    # Load user preferences from long-term memory
    prefs = load_preferences(runtime.store, user_id)
    prefs_section = format_preferences_section(prefs)

    system_prompt = CHAT_SYSTEM_PROMPT_TEMPLATE.format(
        preferences_section=prefs_section,
        analysis_context=state["analysis_context"],
    )

    messages_for_llm = [SystemMessage(content=system_prompt)] + state["messages"]
    response = CHAT_LLM.with_config({"tags": ["chat-response"]}).invoke(messages_for_llm)

    return {"messages": [response]}

# ============================================================
# Build Chat Graph — with both checkpointer AND store
# ============================================================

def build_chat_graph(checkpointer, store):
    builder = StateGraph(ChatState, context_schema=Context)
    builder.add_node("chat_node", chat_node)
    builder.add_edge(START, "chat_node")
    builder.add_edge("chat_node", END)
    return builder.compile(checkpointer=checkpointer, store=store)

# ============================================================
# CLI: Discovery + Interactive Loop
# ============================================================

def discover_analyses(analysis_graph) -> list[tuple[str, str]]:
    seen = set()
    for ct in analysis_graph.checkpointer.list(None):
        seen.add(ct.config["configurable"]["thread_id"])

    analyses = []
    for thread_id in seen:
        snapshot = analysis_graph.get_state({"configurable": {"thread_id": thread_id}})
        if not snapshot.values:
            continue
        fr = snapshot.values.get("final_report")
        if fr is None:
            continue
        analyses.append((thread_id, fr.startup_name))

    analyses.sort(key=lambda x: x[1])
    return analyses


def discover_chat_sessions(chat_graph, analysis_thread_id: str, user_id: str) -> list[str]:
    seen = set()
    for ct in chat_graph.checkpointer.list(None):
        tid = ct.config["configurable"]["thread_id"]
        if tid.startswith(f"chat-{user_id}-"):
            seen.add(tid)

    sessions = []
    for tid in seen:
        snapshot = chat_graph.get_state({"configurable": {"thread_id": tid}})
        if not snapshot.values:
            continue
        if snapshot.values.get("analysis_thread_id") != analysis_thread_id:
            continue
        sessions.append(tid)

    sessions.sort()
    return sessions


def prompt_choice(prompt: str, options: list[str]) -> int:
    for i, opt in enumerate(options, 1):
        print(f"  {i}. {opt}")
    while True:
        raw = input(f"{prompt} ").strip()
        if raw.isdigit() and 1 <= int(raw) <= len(options):
            return int(raw) - 1
        print(f"⚠️  Please enter a number between 1 and {len(options)}.")


def stream_chat_response(chat_graph, user_input: str, config: dict, context: Context, analysis_context: str, analysis_thread_id: str) -> int:
    input_state = {
        "messages": [HumanMessage(content=user_input)],
        "analysis_context": analysis_context,
        "analysis_thread_id": analysis_thread_id,
    }

    print("\n🤖 ", end="", flush=True)
    token_count = 0

    for chunk_type, chunk_data in chat_graph.stream(
        input_state,
        config=config,
        context=context,
        stream_mode=["messages", "updates"],
    ):
        if chunk_type == "messages":
            token, metadata = chunk_data
            if "chat-response" in metadata.get("tags", []):
                if hasattr(token, "text") and token.text:
                    print(token.text, end="", flush=True)
                    token_count += 1

    print()
    return token_count


def show_history(chat_graph, config: dict) -> None:
    snapshot = chat_graph.get_state(config)
    if not snapshot.values or not snapshot.values.get("messages"):
        print("📭 No conversation history yet.")
        return

    messages = snapshot.values["messages"]
    print(f"\n📜 Conversation History ({len(messages)} messages):")
    print("=" * 60)
    for i, msg in enumerate(messages, 1):
        role = "👤 You" if isinstance(msg, HumanMessage) else "🤖 Assistant"
        content = msg.content[:200] + ("..." if len(msg.content) > 200 else "")
        print(f"\n[{i}] {role}:")
        print(f"    {content}")
    print("\n" + "=" * 60)


def show_analyses_history(store: SqliteStore, user_id: str) -> None:
    entries = load_analyses_history(store, user_id)
    if not entries:
        print("📭 No analyses in your history yet.")
        return

    print(f"\n📊 Your analysis history ({len(entries)} total):")
    print("=" * 60)
    for i, e in enumerate(entries, 1):
        date = e.get("analyzed_at", "")[:10]  # just the date
        print(f"  {i}. {e['startup_name']:15s} - {e['recommendation']:25s} - {date}")
        print(f"     thread_id: {e['thread_id']}")
    print("=" * 60)


def show_prefs(store: SqliteStore, user_id: str) -> None:
    prefs = load_preferences(store, user_id)
    if not prefs:
        print("📭 No preferences saved yet.")
        print("   Try: /prefs set style concise")
        return

    print(f"\n⚙️  Your preferences:")
    for k, v in prefs.items():
        print(f"   {k}: {v}")


def handle_prefs_command(store: SqliteStore, user_id: str, args: list[str]) -> None:
    if not args:
        show_prefs(store, user_id)
        return

    if args[0] == "set" and len(args) >= 3:
        key = args[1]
        value = " ".join(args[2:])
        save_preference(store, user_id, key, value)
        print(f"✅ Preference saved: {key} = {value}")
        return

    if args[0] == "clear" and len(args) == 2:
        store.delete(prefs_namespace(user_id), args[1])
        print(f"✅ Cleared preference: {args[1]}")
        return

    print("❌ Usage: /prefs                       (show all)")
    print("         /prefs set <key> <value>     (save)")
    print("         /prefs clear <key>           (remove)")

# ============================================================
# Main
# ============================================================

def main() -> None:
    print("=" * 60)
    print("🚀 PitchProbe — Chat With Long-Term Memory (Part 7.5)")
    print("=" * 60)

    if not os.path.exists(DB_PATH):
        print(f"\n❌ Database not found: {DB_PATH}")
        print("   Run `part7_3_write_analysis.py` first.")
        sys.exit(1)


    # Checkpointer connection: default isolation (SqliteSaver handles this internally)
    checkpointer_conn = sqlite3.connect(DB_PATH, check_same_thread=False)

    # Store connection: isolation_level=None puts sqlite3 in "explicit transaction" mode
    # so SqliteStore can manage its own BEGIN/COMMIT without conflict.
    # Without this, Python's sqlite3 auto-starts implicit transactions and SqliteStore's
    # explicit BEGIN raises "cannot start a transaction within a transaction".
    store_conn = sqlite3.connect(DB_PATH, check_same_thread=False, isolation_level=None)

    serde = JsonPlusSerializer(pickle_fallback=True)
    checkpointer = SqliteSaver(conn=checkpointer_conn, serde=serde)

    store = SqliteStore(conn=store_conn)
    store.setup()

    print("\n🔌 Connecting to analysis graph...")
    analysis_graph = build_analysis_graph(checkpointer=checkpointer)
    chat_graph = build_chat_graph(checkpointer=checkpointer, store=store)

    # Ask for user identity
    print("\n👤 Who are you?")
    user_id = input("   Enter your user_id (e.g. 'sarah'): ").strip() or "default_user"
    context = Context(user_id=user_id)

    # Load preferences and history for this user
    prefs = load_preferences(store, user_id)
    if prefs:
        print(f"\n📚 Welcome back, {user_id}! Your preferences:")
        for k, v in prefs.items():
            print(f"   ✓ {k}: {v}")
    else:
        print(f"\n👋 Hello {user_id} (no saved preferences yet).")

    # Bootstrap: sync checkpointer analyses into store history
    new_entries = bootstrap_analyses_history(store, analysis_graph, user_id)
    if new_entries > 0:
        print(f"\n🔄 Added {new_entries} analyses to your history from the checkpointer.")

    history = load_analyses_history(store, user_id)
    print(f"📊 Analyses in your history: {len(history)}")

    # Discover analyses to chat about
    analyses = discover_analyses(analysis_graph)
    if not analyses:
        print("\n❌ No completed analyses found. Run `part7_3_write_analysis.py` first.")
        sys.exit(1)

    labels = [f"{name}  (thread: {tid})" for tid, name in analyses]
    idx = prompt_choice("\nWhich analysis do you want to chat about?", labels)
    analysis_thread_id, startup_name = analyses[idx]

    print(f"\n📖 Loading analysis for '{startup_name}'...")
    t0 = time.time()
    analysis_context = load_analysis_context(analysis_graph, analysis_thread_id)
    print(f"✅ Loaded in {time.time() - t0:.3f}s")

    if analysis_context is None:
        print("❌ Failed to load analysis context.")
        sys.exit(1)

    # Choose or create chat session
    existing = discover_chat_sessions(chat_graph, analysis_thread_id, user_id)
    print(f"\n💬 Chat sessions for '{startup_name}':")
    session_options = ["✨ Start a new chat session"] + [f"↩️  Resume: {s}" for s in existing]
    sidx = prompt_choice("Choose:", session_options)

    if sidx == 0:
        chat_thread_id = f"chat-{user_id}-{analysis_thread_id}-session{len(existing) + 1}"
        print(f"\n🆕 New session: {chat_thread_id}")
    else:
        chat_thread_id = existing[sidx - 1]
        print(f"\n↩️  Resuming: {chat_thread_id}")
        snapshot = chat_graph.get_state({"configurable": {"thread_id": chat_thread_id}})
        if snapshot.values and snapshot.values.get("messages"):
            print(f"   💾 {len(snapshot.values['messages'])} prior messages loaded.")

    chat_config = {"configurable": {"thread_id": chat_thread_id}}

    print("\n" + "=" * 60)
    print(f"💬 Chatting about: {startup_name}  (as: {user_id})")
    print("=" * 60)
    print("Commands:")
    print("  /prefs                   show preferences")
    print("  /prefs set <k> <v>       save a preference")
    print("  /prefs clear <k>         remove a preference")
    print("  /analyses                show your analysis history")
    print("  /history                 show this chat's messages")
    print("  /quit                    exit (auto-saved)")
    print()

    while True:
        try:
            user_input = input("👤 You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\n👋 Goodbye! Your chat is saved.")
            break

        if not user_input:
            continue

        # Command routing
        if user_input.lower() in {"/quit", "/exit", "quit", "exit"}:
            print("\n👋 Goodbye! Your chat is saved.")
            break

        if user_input.lower() == "/history":
            show_history(chat_graph, chat_config)
            continue

        if user_input.lower() == "/analyses":
            show_analyses_history(store, user_id)
            continue

        if user_input.lower().startswith("/prefs"):
            parts = user_input.split()
            handle_prefs_command(store, user_id, parts[1:])
            continue

        # Regular chat turn
        try:
            token_count = stream_chat_response(
                chat_graph, user_input, chat_config, context,
                analysis_context, analysis_thread_id,
            )
            if token_count == 0:
                print("⚠️  No response tokens streamed.")
        except Exception as e:
            print(f"\n❌ Error: {e}")

    final = chat_graph.get_state(chat_config)
    if final.values:
        n = len(final.values.get("messages", []))
        print(f"\n📊 Session summary: {n} total messages saved to '{chat_thread_id}'")


if __name__ == "__main__":
    main()