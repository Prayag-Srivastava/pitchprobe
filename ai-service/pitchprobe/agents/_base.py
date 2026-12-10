"""
Shared builder for the deck + web specialist agents (market, risk, team).

All three follow the same pattern: discover decks, search the matching deck,
validate on the web, return a structured report. Only the schema, the focus
of the prompt and the tool descriptions differ, so those are the arguments.

Deck names are never written into the system prompt. When they were (the old
Part 5.6 prompt), the model (Llama 3.3 at the time) assumed it already had the deck content and skipped
the tools, so the agent must discover decks through the tool.
"""

from __future__ import annotations

from typing import Optional, Type

from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy
from pydantic import BaseModel

from pitchprobe.integrations.mcp_client import get_mcp_tools
from pitchprobe.llm import get_chat_model
from pitchprobe.middleware import default_middleware
from pitchprobe.tools.deck_tools import make_deck_tools
from pitchprobe.tools.web import make_web_search_tool


def deck_workflow(report_name: str, deck_examples: str, web_purpose: str, no_deck_purpose: str) -> str:
    return (
        "Pitch decks may be loaded in the system. You do NOT know which ones.\n\n"
        "MANDATORY WORKFLOW:\n"
        "1. FIRST call list_available_pitch_decks() to discover loaded decks.\n"
        "   You MUST call this tool. Do not assume what is loaded.\n"
        "2. If the target startup matches a loaded deck name:\n"
        f"   - Call search_pitch_deck() at LEAST 3 times with different topic queries\n"
        f"     (e.g., {deck_examples})\n"
        f"   - Then call search_web() at LEAST 2 times for {web_purpose}\n"
        "   - Set deck_available=True\n"
        "3. If no matching deck is found:\n"
        f"   - Call search_web() at LEAST 3 times for {no_deck_purpose}\n"
        "   - Set deck_available=False and confidence no higher than 'medium'\n"
        f"4. ONLY AFTER calling the above tools, produce the {report_name}.\n"
    )


def build_specialist(
    *,
    agent_key: str,
    agent_name: str,
    schema: Type[BaseModel],
    system_prompt: str,
    deck_query_examples: str,
    web_description: str,
    model_name: Optional[str] = None,
    model_provider: Optional[str] = None,
    temperature: float = 0.2,
):
    model = get_chat_model(
        "specialist", agent=agent_key, model=model_name, provider=model_provider, temperature=temperature
    )
    tools = [
        *make_deck_tools(agent_key, deck_query_examples),
        make_web_search_tool(agent_key, web_description),
        *get_mcp_tools(agent_key),  # Part 11: external MCP tools, () unless configured
    ]
    return create_agent(
        model=model,
        tools=tools,
        system_prompt=system_prompt,
        response_format=ToolStrategy(schema),  # structured answer as a tool call (Groq rejects JSON mode + tools)
        name=agent_name,
        # Part 9 stack: retries, call limits, token budget, dynamic model selection,
        # tool-output sanitizer, PII redaction, source grounding.
        middleware=default_middleware(),
    )
