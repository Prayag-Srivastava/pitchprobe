"""Legacy shim. The Market Research Agent now lives in ``pitchprobe.agents.market``."""

from pitchprobe.agents.market import create_market_research_agent, get_market_agent  # noqa: F401
from pitchprobe.agents.schemas import MarketResearchReport  # noqa: F401
