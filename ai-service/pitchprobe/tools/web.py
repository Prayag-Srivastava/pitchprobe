"""Tavily web search tool, created per agent so events carry the agent name."""

from __future__ import annotations

from functools import lru_cache

from langchain_core.tools import BaseTool, StructuredTool

from pitchprobe import config
from pitchprobe.tools.events import emit


@lru_cache(maxsize=1)
def _tavily():
    from langchain_tavily import TavilySearch

    return TavilySearch(max_results=config.WEB_SEARCH_MAX_RESULTS, topic="general")


def make_web_search_tool(agent: str, description: str) -> BaseTool:
    def search_web(query: str) -> str:
        emit({"event": "web_search_started", "agent": agent, "tool": "search_web", "query": query})
        results = _tavily().invoke({"query": query})
        count = len(results.get("results", [])) if isinstance(results, dict) else 0
        emit({
            "event": "web_search_complete", "agent": agent, "tool": "search_web",
            "query": query, "results_count": count,
        })
        return str(results)

    return StructuredTool.from_function(func=search_web, name="search_web", description=description)
