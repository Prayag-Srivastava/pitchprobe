"""
Legacy shim. The Risk Analysis Agent now lives in ``pitchprobe.agents.risk``.

(This file used to hold two copies of the agent pasted together; the second,
older copy won at import time and put deck names back in the prompt.)
"""

from pitchprobe.agents.risk import create_risk_agent, get_risk_agent  # noqa: F401
from pitchprobe.agents.schemas import RiskReport  # noqa: F401
