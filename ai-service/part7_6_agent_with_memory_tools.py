"""
Part 7.6 — Agent-Driven Memory with create_agent() + ToolRuntime
=================================================================
Demonstrates the agent-driven memory pattern:
- create_agent(store=...) — store passed at agent construction
- ToolRuntime[Context] — tools access store + user_id at execution time
- Agent AUTONOMOUSLY decides when to save and recall — no forced injection

Contrast with Part 7.5:
- 7.5: Forced injection — chat_node reads store EVERY turn, injects into prompt
- 7.6: Agent-driven — agent CHOOSES to call save/recall tools when relevant

Both patterns valid. Real production uses both:
- 7.5 style for MUST-APPLY prefs (style, language)
- 7.6 style for SITUATIONAL memory (past decisions, historical context)
"""

from __future__ import annotations

from pitchprobe import config  # model name comes from .env (PITCHPROBE_MODEL)

import os
import sqlite3
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.tools import ToolRuntime, tool
from langgraph.store.sqlite import SqliteStore

load_dotenv()

# ============================================================
# Config
# ============================================================

DB_PATH = "pitchprobe_checkpoints.db"

# ============================================================
# Runtime Context — identity injection
# ============================================================

@dataclass
class Context:
    """
    Per-invocation identity. Passed via agent.invoke(context=...).
    ToolRuntime[Context] gives tools access to this at execution time.
    """
    user_id: str

# ============================================================
# Memory Tools — the agent decides when to call these
# ============================================================

@tool
def save_investor_preference(preference: str, runtime: ToolRuntime[Context]) -> str:
    """
    Save an investment preference that the user has mentioned.

    Call this tool whenever the user shares a preference, criterion, or requirement
    about the kinds of startups they invest in — for example:
    - Sector/industry preferences ("I only invest in B2B SaaS")
    - Stage preferences ("Seed only, no growth")
    - Team requirements ("Prior exits required")
    - Deal size ("Checks between $500K and $2M")
    - Geographic focus ("US-based only")

    Args:
        preference: The exact preference the user stated, verbatim if possible.
    """
    assert runtime.store is not None
    user_id = runtime.context.user_id

    namespace = ("investors", user_id, "preferences")
    key = str(uuid.uuid4())
    runtime.store.put(
        namespace,
        key,
        {
            "preference": preference,
            "saved_at": datetime.now(timezone.utc).isoformat(),
        },
    )
    return f"✓ Saved preference: '{preference}'"


@tool
def recall_investor_preferences(runtime: ToolRuntime[Context]) -> str:
    """
    Recall ALL previously saved investment preferences for the current user.

    Call this tool at the START of any conversation where you need to know the user's
    investment criteria — for example, when they ask you to evaluate a startup for fit,
    give investment advice, or compare opportunities.

    Returns a numbered list of the user's saved preferences.
    """
    assert runtime.store is not None
    user_id = runtime.context.user_id

    namespace = ("investors", user_id, "preferences")
    items = runtime.store.search(namespace)

    if not items:
        return "No saved preferences for this user yet."

    lines = [f"Saved preferences for {user_id}:"]
    for i, item in enumerate(items, 1):
        pref = item.value.get("preference", "")
        lines.append(f"  {i}. {pref}")
    return "\n".join(lines)

# ============================================================
# Build Agent with Store
# ============================================================

SYSTEM_PROMPT = """You are an investment assistant helping a VC evaluate startups.

You have access to two memory tools:
- save_investor_preference: use this whenever the user shares a preference or criterion
- recall_investor_preferences: use this when you need to know the user's investment criteria

MEMORY PROTOCOL:
1. If the user shares any preference (sector, stage, team, deal size, etc.), immediately \
call save_investor_preference to persist it.
2. If the user asks you to evaluate a startup, give advice, or compare opportunities, \
FIRST call recall_investor_preferences to load their criteria before answering.
3. If the user asks a question that doesn't relate to preferences or evaluation, \
answer directly without invoking memory tools.

Be conversational and helpful.
"""


def build_agent(store):
    """Build the memory-enabled agent."""
    llm = init_chat_model(
        config.DEFAULT_MODEL,
        model_provider=config.DEFAULT_PROVIDER,
        temperature=0.2,
        max_tokens=config.max_tokens_for(1024),
    )

    return create_agent(
        model=llm,
        tools=[save_investor_preference, recall_investor_preferences],
        system_prompt=SYSTEM_PROMPT,
        store=store,               # ← NEW: pass store to create_agent
        context_schema=Context,    # ← NEW: declare Context schema so agent injects it
        name="memory_agent",
    )

# ============================================================
# Helpers
# ============================================================

def print_conversation_result(result, title: str):
    """Extract and print the agent's final answer + which tools it called."""
    print(f"\n{'=' * 60}")
    print(f"📞 {title}")
    print("=" * 60)

    # Print tool calls made
    tool_calls_made = []
    for msg in result["messages"]:
        if hasattr(msg, "tool_calls") and msg.tool_calls:
            for tc in msg.tool_calls:
                tool_calls_made.append(tc["name"])

    if tool_calls_made:
        print(f"🔧 Tools invoked: {', '.join(tool_calls_made)}")
    else:
        print("🔧 Tools invoked: NONE (agent answered from memory/reasoning only)")

    # Print final AI response
    final_ai = None
    for msg in reversed(result["messages"]):
        if msg.__class__.__name__ == "AIMessage" and not msg.tool_calls:
            final_ai = msg
            break

    if final_ai:
        print(f"\n🤖 Agent response:\n{final_ai.content}")
    print("=" * 60)


def show_stored_prefs(store, user_id: str):
    """Debug: show what's actually in the store for this user."""
    namespace = ("investors", user_id, "preferences")
    items = store.search(namespace)
    print(f"\n💾 Store contents for {user_id} (namespace={namespace}):")
    if not items:
        print("   (empty)")
    for item in items:
        print(f"   - {item.key[:8]}...: {item.value['preference']}")

# ============================================================
# Main — demo the pattern
# ============================================================

def main():
    print("=" * 60)
    print("🚀 Part 7.6 — Agent-Driven Memory Demo")
    print("=" * 60)

    # Set up persistent store (same DB, isolated tables)
    store_conn = sqlite3.connect(DB_PATH, check_same_thread=False, isolation_level=None)
    store = SqliteStore(conn=store_conn)
    store.setup()

    print("\n🔧 Building agent with SqliteStore attached...")
    agent = build_agent(store)
    user_id = "sarah_vc"
    ctx = Context(user_id=user_id)

    # Clean slate for a clean demo — remove any prior prefs from previous runs
    print(f"\n🧹 Clearing any prior preferences for {user_id}...")
    namespace = ("investors", user_id, "preferences")
    for item in store.search(namespace):
        store.delete(namespace, item.key)
    show_stored_prefs(store, user_id)

    # ============================================================
    # Conversation 1 — user shares preferences, agent should SAVE
    # ============================================================
    print("\n\n" + "🎬" * 30)
    print("CONVERSATION 1 — Sarah shares her investment preferences")
    print("🎬" * 30)

    convo1_input = (
        "Hi! I want to tell you about how I invest. I only fund B2B SaaS startups "
        "with at least $2M in ARR, and I strongly prefer founders who have had a prior exit. "
        "I write checks between $500K and $2M, and I only invest in US-based companies."
    )

    print(f"\n👤 User: {convo1_input}")

    result1 = agent.invoke(
        {"messages": [{"role": "user", "content": convo1_input}]},
        context=ctx,
    )
    print_conversation_result(result1, "Conversation 1 result")
    show_stored_prefs(store, user_id)

    # ============================================================
    # Conversation 2 — completely fresh, user asks for fit assessment
    # Agent should RECALL preferences before answering.
    # ============================================================
    print("\n\n" + "🎬" * 30)
    print("CONVERSATION 2 — Sarah asks about a startup (agent has NO message history)")
    print("🎬" * 30)

    convo2_input = (
        "I'm looking at a startup called Vanta. It's a B2B SaaS in security compliance, "
        "based in San Francisco, with about $10M ARR. The founders are Christina Cacioppo "
        "and Erik Goldman — Christina previously worked at Dropbox and Union Square Ventures. "
        "Does this fit my investment thesis?"
    )

    print(f"\n👤 User: {convo2_input}")

    # NOTE: fresh invoke — no message history from convo1 is passed.
    # The agent MUST call recall_investor_preferences to get context.
    result2 = agent.invoke(
        {"messages": [{"role": "user", "content": convo2_input}]},
        context=ctx,
    )
    print_conversation_result(result2, "Conversation 2 result")

    # ============================================================
    # Conversation 3 — off-topic question, agent should NOT call memory tools
    # ============================================================
    print("\n\n" + "🎬" * 30)
    print("CONVERSATION 3 — Off-topic question (agent should skip memory)")
    print("🎬" * 30)

    convo3_input = "What's the difference between ARR and MRR?"
    print(f"\n👤 User: {convo3_input}")

    result3 = agent.invoke(
        {"messages": [{"role": "user", "content": convo3_input}]},
        context=ctx,
    )
    print_conversation_result(result3, "Conversation 3 result")

    # ============================================================
    # Summary
    # ============================================================
    print("\n\n" + "=" * 60)
    print("📊 DEMO SUMMARY")
    print("=" * 60)
    print(f"User: {user_id}")
    print("\nExpected pattern:")
    print("  Convo 1: 🔧 save_investor_preference (1-4 times, one per pref)")
    print("  Convo 2: 🔧 recall_investor_preferences THEN reasoning")
    print("  Convo 3: 🔧 NONE (or maybe just answer directly)")
    show_stored_prefs(store, user_id)


if __name__ == "__main__":
    main()