"""
Pitch deck tools (discovery + document-aware search), shared by all specialists.

``make_deck_tools(agent, query_examples)`` builds the two tools for one agent.
The agent name is stamped on every stream event, so a UI can show which
specialist is searching during a parallel run, and the query examples bias
the LLM toward the topics that specialist cares about.
"""

from __future__ import annotations

from langchain_core.tools import BaseTool, StructuredTool

from pitchprobe.tools import retrieval
from pitchprobe.tools.events import emit


def _format_chunks(results) -> str:
    out = []
    for doc, score in results:
        page = doc.metadata.get("page", "?")
        page_label = page + 1 if isinstance(page, int) else page
        out.append(f"[Page {page_label}, relevance score: {score:.2f}]\n{doc.page_content}")
    return "\n\n---\n\n".join(out)


def make_deck_tools(agent: str, query_examples: str) -> list[BaseTool]:
    def list_available_pitch_decks() -> str:
        emit({"event": "discovery_started", "agent": agent, "tool": "list_available_pitch_decks"})
        decks = retrieval.get_available_decks()
        emit({
            "event": "discovery_complete", "agent": agent,
            "tool": "list_available_pitch_decks", "decks_found": decks,
        })
        if not decks:
            return "No pitch decks are currently loaded in the system."
        return f"Available pitch decks: {', '.join(decks)}"

    def search_pitch_deck(query: str, deck_name: str) -> str:
        emit({
            "event": "rag_search_started", "agent": agent,
            "tool": "search_pitch_deck", "query": query, "deck": deck_name,
        })
        results = retrieval.search_deck(query=query, deck_name=deck_name, k=5)
        emit({
            "event": "rag_search_complete", "agent": agent, "tool": "search_pitch_deck",
            "query": query, "deck": deck_name, "chunks_found": len(results),
            "top_score": results[0][1] if results else None,
        })
        if not results:
            return (
                f"No content in deck '{deck_name}' is sufficiently relevant to the query "
                f"'{query}'. The deck does not contain this information."
            )
        return _format_chunks(results)

    discovery = StructuredTool.from_function(
        func=list_available_pitch_decks,
        name="list_available_pitch_decks",
        description=(
            "Discovery tool: list all pitch decks currently loaded in the system. "
            "USE THIS FIRST before attempting to search a deck. Returns the exact "
            "deck names you must pass to search_pitch_deck."
        ),
    )
    search = StructuredTool.from_function(
        func=search_pitch_deck,
        name="search_pitch_deck",
        description=(
            "Search a SPECIFIC pitch deck for information matching the query. "
            f"`query` is a TOPIC only, e.g. {query_examples}. Do NOT include the "
            "company name in the query. `deck_name` must be an EXACT name returned "
            "by list_available_pitch_decks. Returns matching chunks with page numbers, "
            "or a message saying the deck has no relevant content."
        ),
    )
    return [discovery, search]
