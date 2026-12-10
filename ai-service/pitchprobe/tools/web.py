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


def compact_results(results, max_results: int | None = None, max_chars: int | None = None) -> str:
    """
    Keep the top results and only what an agent needs from each (title, url, the
    first part of the text). Raw Tavily output repeats the query, scores and long
    page dumps, which used to be most of a specialist's input tokens.
    """
    max_results = config.WEB_SEARCH_MAX_RESULTS if max_results is None else max_results
    max_chars = config.WEB_RESULT_MAX_CHARS if max_chars is None else max_chars
    if not isinstance(results, dict):
        text = str(results)
        return text if len(text) <= max_chars * max_results else text[: max_chars * max_results] + " ..."
    lines = []
    for i, r in enumerate((results.get("results") or [])[:max_results], 1):
        content = " ".join(str(r.get("content") or "").split())
        if len(content) > max_chars:
            content = content[:max_chars].rsplit(" ", 1)[0] + " ..."
        lines.append(f"[{i}] {r.get('title') or ''}\nurl: {r.get('url') or ''}\n{content}")
    if results.get("answer"):
        lines.insert(0, f"Summary: {results['answer']}")
    return "\n\n".join(lines) or "No results."


def make_web_search_tool(agent: str, description: str) -> BaseTool:
    def search_web(query: str) -> str:
        emit({"event": "web_search_started", "agent": agent, "tool": "search_web", "query": query})
        results = _tavily().invoke({"query": query})
        count = min(len(results.get("results", [])), config.WEB_SEARCH_MAX_RESULTS) if isinstance(results, dict) else 0
        emit({
            "event": "web_search_complete", "agent": agent, "tool": "search_web",
            "query": query, "results_count": count,
        })
        return compact_results(results)

    return StructuredTool.from_function(func=search_web, name="search_web", description=description)
