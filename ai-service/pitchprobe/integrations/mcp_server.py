"""
PitchProbe as an MCP server (Part 11)
=====================================
Exposes PitchProbe's tools over the Model Context Protocol, so any MCP client
(Claude Desktop, Cursor, VS Code, LangGraph agents, another PitchProbe) can
use them.

Tools
-----
  list_pitch_decks()                  decks loaded in the Chroma store
  search_pitch_deck(query, deck)      scoped RAG search with page numbers
  check_citations(claim, sources)     does a URL / deck page back the claim?
  execute_python(code)                sandboxed arithmetic (TAM, CAGR, runway)
  search_web(query)                   Tavily search (only if TAVILY_API_KEY is set)
  analyze_startup(startup_name)       full six-agent analysis, gate auto-approved, (only with --with-analysis)

Plus a ``due_diligence_checklist`` prompt and a ``pitchprobe://decks`` resource.

Run it
------
    python -m pitchprobe.integrations.mcp_server                      # stdio
    python -m pitchprobe.integrations.mcp_server --transport streamable-http --port 8765
    python -m pitchprobe.integrations.mcp_server --with-analysis      # adds analyze_startup

Claude Desktop / Cursor config (stdio)::

    {"mcpServers": {"pitchprobe": {
        "command": "python",
        "args": ["-m", "pitchprobe.integrations.mcp_server"],
        "cwd": "/path/to/pitchprobe/ai-service"}}}

stdio carries the protocol on stdout, so every tool body runs with stdout
redirected to stderr (the shared ``emit`` helper prints outside a graph).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import uuid
from typing import Optional

from mcp.server.fastmcp import FastMCP

from pitchprobe.tools import retrieval
from pitchprobe.tools.citation_checker import check_citation
from pitchprobe.tools.code_executor import UnsafeCodeError, run_python

INSTRUCTIONS = (
    "PitchProbe due-diligence tools. Call list_pitch_decks before search_pitch_deck and pass "
    "an exact deck name. Use execute_python to recompute any number instead of doing mental "
    "math, and check_citations before trusting a cited source."
)


def _quiet():
    """Keep stray prints off stdout (the stdio transport's protocol channel)."""
    return contextlib.redirect_stdout(sys.stderr)


def _format_chunks(results) -> str:
    out = []
    for doc, score in results:
        page = doc.metadata.get("page", "?")
        page_label = page + 1 if isinstance(page, int) else page
        out.append(f"[Page {page_label}, distance {score:.2f}]\n{doc.page_content}")
    return "\n\n---\n\n".join(out)


def _run_analysis(startup_name: str, instructions: Optional[str] = None) -> dict:
    """
    Run the whole graph and return the final report. The approval gate is
    answered automatically: approve, or steer the Writer with ``instructions``.
    """
    from langgraph.types import Command

    from pitchprobe.agents._review_common import report_to_dict
    from pitchprobe.graph import build_graph

    graph = build_graph()  # in-memory checkpointer, needed to resume the gate
    cfg = {"configurable": {"thread_id": f"mcp-{uuid.uuid4().hex[:12]}"}}
    answer = {"action": "instructions", "instructions": instructions} if instructions else {"action": "approve"}
    state = graph.invoke({"startup_name": startup_name}, cfg)
    for _ in range(3):  # the gate re-interrupts only on an invalid answer
        if not graph.get_state(cfg).interrupts:
            break
        state = graph.invoke(Command(resume=answer), cfg)
    if state.get("is_valid") is False:
        return {"status": "invalid_input", "error": state.get("validation_message", "")}
    report = state.get("edited_report") or state.get("final_report")
    if report is None:
        return {"status": "no_report", "errors": state.get("review_errors", [])}
    return {
        "status": "ok",
        "startup": startup_name,
        "memo_markdown": state.get("final_memo", ""),
        "report": report_to_dict(report),
    }


def build_server(*, with_analysis: bool = False, with_web: Optional[bool] = None, **settings) -> FastMCP:
    """
    Build the FastMCP server. ``settings`` go to FastMCP (host, port, ...).
    ``with_web`` defaults to True when TAVILY_API_KEY is set.
    """
    mcp = FastMCP("pitchprobe", instructions=INSTRUCTIONS, **settings)

    @mcp.tool()
    def list_pitch_decks() -> str:
        """List the pitch decks loaded in PitchProbe. Use the exact names with search_pitch_deck."""
        with _quiet():
            decks = retrieval.get_available_decks()
        return f"Available pitch decks: {', '.join(decks)}" if decks else "No pitch decks are loaded."

    @mcp.tool()
    def search_pitch_deck(query: str, deck_name: str, k: int = 5) -> str:
        """
        Search ONE pitch deck. `query` is a topic such as 'market size' or 'team'
        (no company name). `deck_name` must come from list_pitch_decks.
        Returns matching chunks with page numbers.
        """
        with _quiet():
            results = retrieval.search_deck(query=query, deck_name=deck_name, k=max(1, min(k, 10)))
        if not results:
            return f"No sufficiently relevant content for '{query}' in deck '{deck_name}'."
        return _format_chunks(results)

    @mcp.tool()
    def check_citations(claim: str, sources: list[str]) -> str:
        """
        Check whether cited SOURCES (URLs or deck references like 'Airbnb p.4')
        support a CLAIM. One line per source: supports / partial / no_support / broken.
        """
        if not sources:
            return "No sources given: the claim is uncited."
        with _quiet():
            return "\n".join(check_citation(s, claim).to_text() for s in sources[:5])

    @mcp.tool()
    def execute_python(code: str) -> str:
        """
        Run a short pure-Python calculation (market-size math, CAGR, runway, unit
        economics). Only math, statistics, decimal, fractions and datetime may be
        imported. print() results or end with an expression.
        """
        try:
            return run_python(code)
        except UnsafeCodeError as e:
            return f"Rejected: {e}"

    @mcp.resource("pitchprobe://decks", mime_type="application/json")
    def decks_resource() -> str:
        """Names of the pitch decks in the vector store."""
        with _quiet():
            return json.dumps({"decks": retrieval.get_available_decks()})

    @mcp.prompt()
    def due_diligence_checklist(startup_name: str) -> str:
        """A step-by-step due-diligence prompt that uses the PitchProbe tools."""
        return (
            f"Run a quick due-diligence pass on {startup_name}.\n"
            "1. Call list_pitch_decks; if a matching deck exists, search it for market size, "
            "traction, team and business model.\n"
            "2. Corroborate the three most important numbers with search_web (if available).\n"
            "3. Recompute any derived figures with execute_python.\n"
            "4. Run check_citations on every source you rely on.\n"
            "5. Finish with: thesis, top risks, open questions, and a confidence level."
        )

    if with_web is None:
        with_web = bool(os.getenv("TAVILY_API_KEY"))
    if with_web:
        @mcp.tool()
        def search_web(query: str) -> str:
            """Search the web (Tavily) for current facts about a company, market or industry."""
            from pitchprobe.tools.web import _tavily

            with _quiet():
                return str(_tavily().invoke({"query": query}))

    if with_analysis:
        @mcp.tool()
        def analyze_startup(startup_name: str, instructions: str = "") -> str:
            """
            Run the full PitchProbe pipeline (supervisor, market/risk/team specialists,
            fact-check, critic, debate, writer, editor) and return the final report as
            JSON. Slow (minutes) and uses LLM credits. The human approval gate is
            auto-approved; `instructions` (optional) steer the final write-up instead.
            """
            with _quiet():
                try:
                    result = _run_analysis(startup_name, instructions or None)
                except Exception as e:  # surface as a tool error the client can show
                    result = {"status": "error", "error": f"{type(e).__name__}: {e}"}
            return json.dumps(result, default=str, indent=2)

    return mcp


def main(argv: Optional[list[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Serve PitchProbe tools over MCP")
    ap.add_argument("--transport", choices=["stdio", "streamable-http", "sse"], default="stdio")
    ap.add_argument("--host", default=os.getenv("PITCHPROBE_MCP_HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.getenv("PITCHPROBE_MCP_PORT", "8765")))
    ap.add_argument("--with-analysis", action="store_true",
                    help="also expose analyze_startup (runs the full graph, needs API keys)")
    ap.add_argument("--log-level", default=os.getenv("PITCHPROBE_MCP_LOG_LEVEL", "WARNING"))
    ap.add_argument("--no-web", action="store_true", help="never expose search_web")
    args = ap.parse_args(argv)

    server = build_server(
        with_analysis=args.with_analysis,
        with_web=False if args.no_web else None,
        host=args.host, port=args.port, log_level=args.log_level.upper(),
    )
    server.run(transport=args.transport)


if __name__ == "__main__":
    main()
