"""Tools shared by the PitchProbe agents (no side effects on import)."""

from pitchprobe.tools.events import emit
from pitchprobe.tools.deck_tools import make_deck_tools
from pitchprobe.tools.web import make_web_search_tool

__all__ = ["emit", "make_deck_tools", "make_web_search_tool"]
