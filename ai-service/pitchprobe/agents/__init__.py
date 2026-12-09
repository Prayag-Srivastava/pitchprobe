"""Specialist agents and their report schemas (built lazily via factories)."""

from pitchprobe.agents.market import create_market_research_agent, get_market_agent
from pitchprobe.agents.registry import SPECIALISTS, SpecialistSpec
from pitchprobe.agents.risk import create_risk_agent, get_risk_agent
from pitchprobe.agents.schemas import (
    FinalInvestmentReport,
    FounderProfile,
    MarketResearchReport,
    RiskReport,
    SupervisorDecision,
    TeamReport,
)
from pitchprobe.agents.team import create_team_agent, get_team_agent

__all__ = [
    "SPECIALISTS", "SpecialistSpec",
    "create_market_research_agent", "create_risk_agent", "create_team_agent",
    "get_market_agent", "get_risk_agent", "get_team_agent",
    "FinalInvestmentReport", "FounderProfile", "MarketResearchReport",
    "RiskReport", "SupervisorDecision", "TeamReport",
]
