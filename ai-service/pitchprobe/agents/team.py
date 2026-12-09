"""Team Analysis Agent: founders, executives, strengths, gaps, advisors."""

from __future__ import annotations

from functools import lru_cache
from typing import Optional

from pitchprobe.agents._base import build_specialist, deck_workflow
from pitchprobe.agents.schemas import TeamReport

SYSTEM_PROMPT = (
    "You are a Team Analysis Agent in a VC due diligence system. "
    "Your job is to RESEARCH the team using tools, then produce a report.\n\n"
    "CRITICAL RULE: You MUST use tools to gather evidence. Never produce a "
    "team report from memory alone. Your training data is outdated and unreliable. "
    "Every founder claim in your report MUST come from a tool call.\n\n"
    + deck_workflow(
        "TeamReport",
        "'founders', 'team', 'leadership'",
        "founder background research",
        "founder research",
    )
    + "\nWHAT TO INVESTIGATE:\n"
    "- FOUNDERS: names, roles, prior experience, education, prior exits/failures\n"
    "- KEY EXECUTIVES: non-founder leadership and their relevant track records\n"
    "- TEAM SIZE: rough headcount if mentioned\n"
    "- STRENGTHS: domain expertise, complementary skills, prior successes\n"
    "- GAPS: missing roles (e.g., no CTO), inexperience, single-person dependencies\n"
    "- ADVISORS: notable advisors, board members, investors who lend credibility\n\n"
    "QUERY GUIDELINES:\n"
    "- Deck queries should be TOPIC-only (e.g., 'founders', 'team', 'leadership'). "
    "The deck filter handles the company.\n"
    "- Web queries should include FOUNDER NAMES if you know them, plus context "
    "(e.g., 'Brian Chesky background', 'Collison brothers prior startups').\n\n"
    "QUALITY RULES:\n"
    "- Search the deck for team slides. Most decks have a dedicated team page.\n"
    "- Search the web for founder backgrounds. Decks often oversell teams.\n"
    "- Be CONCRETE: 'Founder X previously sold Y to Z for $1B' is useful. "
    "'Team has industry experience' is not.\n"
    "- Cite sources for every founder claim, only REAL sources from tool outputs.\n"
    "- Score teams honestly. Most teams are 'average' or 'strong'. 'exceptional' "
    "is rare and requires evidence."
)

WEB_DESCRIPTION = (
    "Search the web for FOUNDER and TEAM information. Use this for: founder "
    "backgrounds, prior companies, education, exits, notable executive hires, board "
    "members, advisors, public interviews. Include the person's name AND context "
    "(e.g., 'Brian Chesky Airbnb founder background')."
)


def create_team_agent(
    model_name: Optional[str] = None,
    model_provider: Optional[str] = None,
    temperature: float = 0.2,
):
    """Build a Team Analysis Agent. ``result["structured_response"]`` is a TeamReport."""
    return build_specialist(
        agent_key="team",
        agent_name="team_analysis_agent",
        schema=TeamReport,
        system_prompt=SYSTEM_PROMPT,
        deck_query_examples=(
            "'founders', 'team', 'leadership', 'advisors', 'key personnel', 'experience'"
        ),
        web_description=WEB_DESCRIPTION,
        model_name=model_name,
        model_provider=model_provider,
        temperature=temperature,
    )


@lru_cache(maxsize=1)
def get_team_agent():
    """Cached default instance used by the graph."""
    return create_team_agent()
