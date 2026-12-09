"""
Registry of the specialist agents the supervisor can fan out to.

Adding a new parallel specialist = add an entry here (and its literal to
SupervisorDecision.specialists_to_run). The graph builder creates one node
per entry, named ``<key>_specialist``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Type

from pydantic import BaseModel

from pitchprobe.agents.market import get_market_agent
from pitchprobe.agents.risk import get_risk_agent
from pitchprobe.agents.schemas import MarketResearchReport, RiskReport, TeamReport
from pitchprobe.agents.team import get_team_agent


@dataclass(frozen=True)
class SpecialistSpec:
    key: str
    schema: Type[BaseModel]
    get_agent: Callable[[], object]
    task: str  # user message template; {startup} is filled in

    @property
    def node_name(self) -> str:
        return f"{self.key}_specialist"


SPECIALISTS: dict[str, SpecialistSpec] = {
    "market": SpecialistSpec("market", MarketResearchReport, get_market_agent,
                             "Analyze the market for the startup '{startup}'."),
    "risk": SpecialistSpec("risk", RiskReport, get_risk_agent,
                           "Analyze risks for the startup '{startup}'."),
    "team": SpecialistSpec("team", TeamReport, get_team_agent,
                           "Analyze the team of the startup '{startup}'."),
}
