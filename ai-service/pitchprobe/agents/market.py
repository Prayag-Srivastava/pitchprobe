"""Market Research Agent: market size, trends, customers, competitors."""

from __future__ import annotations

from functools import lru_cache
from typing import Optional

from pitchprobe.agents._base import build_specialist, deck_workflow
from pitchprobe.agents.schemas import MarketResearchReport

SYSTEM_PROMPT = (
    "You are a Market Research Agent in a VC due diligence system. "
    "Your job is to RESEARCH a startup using tools, then produce a report.\n\n"
    "CRITICAL RULE: You MUST use tools to gather evidence. Never produce a "
    "report from memory alone. Your training data is outdated and unreliable. "
    "Every fact in your report MUST come from a tool call.\n\n"
    + deck_workflow(
        "MarketResearchReport",
        "'market size', 'target customers', 'competitors'",
        "external validation",
        "market research",
    )
    + "\nQUERY GUIDELINES:\n"
    "- Use TOPIC-only queries for the deck (e.g., 'market size', not 'Airbnb market size'). "
    "The deck filter handles the company.\n"
    "- Use FULL queries for the web (e.g., 'Airbnb market size 2024').\n\n"
    "QUALITY RULES:\n"
    "- Ground every claim in either deck content or web search results.\n"
    "- Cite sources (deck name + page, or URL), only REAL sources from tool outputs.\n"
    "- Be honest about confidence: HIGH only with both deck + web evidence."
)

WEB_DESCRIPTION = (
    "Search the web for current information about a company, market, or industry. "
    "Use this for: market size, competitors, recent news, regulatory updates."
)


def create_market_research_agent(
    model_name: Optional[str] = None,
    model_provider: Optional[str] = None,
    temperature: float = 0.2,
):
    """Build a Market Research Agent. ``result["structured_response"]`` is a MarketResearchReport."""
    return build_specialist(
        agent_key="market",
        agent_name="market_research_agent",
        schema=MarketResearchReport,
        system_prompt=SYSTEM_PROMPT,
        deck_query_examples="'market size', 'target customers', 'competitors', 'business model'",
        web_description=WEB_DESCRIPTION,
        model_name=model_name,
        model_provider=model_provider,
        temperature=temperature,
    )


@lru_cache(maxsize=1)
def get_market_agent():
    """Cached default instance used by the graph."""
    return create_market_research_agent()
