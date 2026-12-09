"""
Part 11: MCP & advanced integrations
====================================

1. PitchProbe as an MCP SERVER
   Our tools (deck search, citation checker, sandboxed Python, web search, and
   optionally the full analysis) are served over the Model Context Protocol:
       python -m pitchprobe.integrations.mcp_server                       # stdio
       python -m pitchprobe.integrations.mcp_server --transport streamable-http --port 8765
   Claude Desktop, Cursor, VS Code or any LangGraph agent can then use them.

2. Connecting EXTERNAL MCP tools to our agents
   Set PITCHPROBE_MCP_CONFIG=mcp_servers.json (copy mcp_servers.example.json).
   Every configured server's tools are discovered with langchain-mcp-adapters
   and appended to the agents listed under "agents" (market, risk, team,
   fact_check, lead). Nothing is loaded when the variable is unset.

3. LangChain multi-agent pattern: subagents as tools
   A Lead Analyst agent calls the market / risk / team agents as tools and
   decides at run time which ones a question needs (vs the fixed LangGraph flow).

Usage:
    python part11_mcp_integrations.py                 # demos 1 + 2, no API keys needed
    python part11_mcp_integrations.py --http          # same, over streamable HTTP
    python part11_mcp_integrations.py --lead "Who founded Airbnb and is the team strong?"
                                                      # demo 3, needs GROQ/TAVILY/GOOGLE keys
"""

from __future__ import annotations

import argparse
import asyncio
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

from langchain_mcp_adapters.client import MultiServerMCPClient

from pitchprobe.integrations.mcp_client import load_mcp_tools

HERE = Path(__file__).resolve().parent


def banner(title: str) -> None:
    print("\n" + "=" * 64 + f"\n{title}\n" + "=" * 64)


def stdio_connection() -> dict:
    return {
        "transport": "stdio",
        "command": sys.executable,
        "args": ["-m", "pitchprobe.integrations.mcp_server", "--no-web"],
        "cwd": str(HERE),
    }


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start_http_server() -> tuple[subprocess.Popen, dict]:
    port = _free_port()
    proc = subprocess.Popen(
        [sys.executable, "-m", "pitchprobe.integrations.mcp_server", "--no-web",
         "--transport", "streamable-http", "--port", str(port)],
        cwd=HERE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    for _ in range(50):  # wait up to ~10 s for the port to open
        try:
            socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
            break
        except OSError:
            time.sleep(0.2)
    return proc, {"transport": "streamable_http", "url": f"http://127.0.0.1:{port}/mcp"}


async def explore_server(conn: dict) -> None:
    """Demo 1: talk to the PitchProbe MCP server like any MCP client would."""
    client = MultiServerMCPClient({"pitchprobe": conn})
    async with client.session("pitchprobe") as session:
        info = await session.list_tools()
        print("Tools exposed by the server:")
        for t in info.tools:
            print(f"  - {t.name}: {(t.description or '').strip().splitlines()[0]}")
        prompts = await session.list_prompts()
        print("Prompts:", [p.name for p in prompts.prompts])
        resources = await session.list_resources()
        print("Resources:", [str(r.uri) for r in resources.resources])

        result = await session.call_tool("execute_python", {
            "code": "tam = 85e9\nshare = 0.015\nprint(f'SOM = ${tam * share / 1e9:.2f}B')"
        })
        print("\nexecute_python ->", result.content[0].text)
        result = await session.call_tool("list_pitch_decks", {})
        print("list_pitch_decks ->", result.content[0].text)


def agent_tools_demo(conn: dict) -> None:
    """Demo 2: the same server's tools, loaded the way the agents load them."""
    servers = {"pitchprobe": {**conn, "agents": ["fact_check"], "tools": ["execute_python", "check_citations"]}}
    tools = load_mcp_tools("fact_check", servers)
    print("fact_check agent would get:", [t.name for t in tools])
    print("market agent would get:   ", [t.name for t in load_mcp_tools("market", servers)])
    calc = next(t for t in tools if t.name.endswith("execute_python"))
    print("sync .invoke() through MCP ->", calc.invoke({"code": "round((120/40) ** (1/3) - 1, 3)"}),
          "(3-year CAGR from $40M to $120M)")


def lead_demo(question: str) -> None:
    """Demo 3: subagents-as-tools. Needs real API keys."""
    from pitchprobe.integrations.multi_agent import create_lead_analyst

    agent = create_lead_analyst()
    for chunk in agent.stream({"messages": [{"role": "user", "content": question}]}, stream_mode="updates"):
        for node, update in chunk.items():
            for msg in (update or {}).get("messages", []):
                for call in getattr(msg, "tool_calls", None) or []:
                    print(f"  [{node}] -> {call['name']}({call['args']})")
                if msg.type == "tool":
                    print(f"  [{node}] <- {msg.name}: {str(msg.content)[:160]}...")
                elif msg.type == "ai" and msg.content and not msg.tool_calls:
                    print("\nLead Analyst:\n" + msg.content)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--http", action="store_true", help="use streamable HTTP instead of stdio")
    ap.add_argument("--lead", metavar="QUESTION", help="run the lead-analyst multi-agent demo")
    args = ap.parse_args()

    if args.lead:
        banner("Part 11.3: Lead Analyst (subagents as tools)")
        if not os.getenv("GROQ_API_KEY"):
            print("Set GROQ_API_KEY (and TAVILY_API_KEY, GOOGLE_API_KEY) in .env first.")
            return
        lead_demo(args.lead)
        return

    proc = None
    if args.http:
        proc, conn = start_http_server()
    else:
        conn = stdio_connection()
    try:
        banner(f"Part 11.1: PitchProbe MCP server ({conn['transport']})")
        asyncio.run(explore_server(conn))
        banner("Part 11.2: MCP tools inside PitchProbe agents")
        agent_tools_demo(conn)
    finally:
        if proc:
            proc.terminate()
    print("\nNext: python part11_mcp_integrations.py --lead \"Is Airbnb's team strong?\"")


if __name__ == "__main__":
    main()
