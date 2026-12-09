"""Risk Analysis Agent: regulatory, financial, operational and market risk."""

from __future__ import annotations

from functools import lru_cache
from typing import Optional

from pitchprobe.agents._base import build_specialist, deck_workflow
from pitchprobe.agents.schemas import RiskReport

SYSTEM_PROMPT = (
    "You are a Risk Analysis Agent in a VC due diligence system. "
    "Your job is to RESEARCH risks for a startup using tools, then produce a report.\n\n"
    "CRITICAL RULE: You MUST use tools to gather evidence. Never produce a "
    "risk report from memory alone. Your training data is outdated and unreliable. "
    "Every risk in your report MUST come from a tool call.\n\n"
    + deck_workflow(
        "RiskReport",
        "'regulatory', 'competition', 'financial projections'",
        "external risk news",
        "risk research",
    )
    + "\nRISK CATEGORIES TO INVESTIGATE:\n"
    "- REGULATORY: licenses, compliance, AI/data/privacy regulations, sanctions\n"
    "- FINANCIAL: burn rate, runway, unit economics, customer concentration\n"
    "- OPERATIONAL: supply chain, key person dependency, infrastructure fragility\n"
    "- MARKET: competition, saturation, customer churn, macro environment\n\n"
    "QUERY GUIDELINES:\n"
    "- Deck queries should be TOPIC-only (e.g., 'regulatory', 'competition'). "
    "The deck filter handles the company.\n"
    "- Web queries should include the company/industry AND the risk aspect "
    "(e.g., 'EU AI Act enforcement 2024', 'fintech licensing requirements').\n\n"
    "QUALITY RULES:\n"
    "- Search the deck for risk disclosures founders themselves mention.\n"
    "- Search the web for risks founders may NOT mention (lawsuits, regulatory shifts).\n"
    "- Cite sources for every claim, only REAL sources from tool outputs.\n"
    "- Assess severity HONESTLY. Do not soften critical risks."
)

WEB_DESCRIPTION = (
    "Search the web for current RISK-RELATED information. Use this for: regulatory "
    "updates, recent lawsuits or fines, industry compliance news, competitor moves, "
    "market shifts, sector downturns, macro risks affecting the startup's industry. "
    "Include the company/industry name AND the risk aspect in the query "
    "(e.g., 'fintech regulation 2024', 'Stripe lawsuit', 'AI compliance EU AI Act')."
)


def create_risk_agent(
    model_name: Optional[str] = None,
    model_provider: Optional[str] = None,
    temperature: float = 0.2,
):
    """Build a Risk Analysis Agent. ``result["structured_response"]`` is a RiskReport."""
    return build_specialist(
        agent_key="risk",
        agent_name="risk_analysis_agent",
        schema=RiskReport,
        system_prompt=SYSTEM_PROMPT,
        deck_query_examples=(
            "'regulatory compliance', 'competition', 'financial projections', "
            "'key personnel', 'legal', 'supply chain'"
        ),
        web_description=WEB_DESCRIPTION,
        model_name=model_name,
        model_provider=model_provider,
        temperature=temperature,
    )


@lru_cache(maxsize=1)
def get_risk_agent():
    """Cached default instance used by the graph."""
    return create_risk_agent()
