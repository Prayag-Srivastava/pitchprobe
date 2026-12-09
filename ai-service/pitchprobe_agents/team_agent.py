"""Legacy shim. The Team Analysis Agent now lives in ``pitchprobe.agents.team``."""

from pitchprobe.agents.schemas import FounderProfile, TeamReport  # noqa: F401
from pitchprobe.agents.team import create_team_agent, get_team_agent  # noqa: F401
