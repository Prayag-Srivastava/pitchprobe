"""
External MCP tools for the PitchProbe agents (Part 11)
======================================================
Any Model Context Protocol server (a filesystem server, a Crunchbase / SEC
filings wrapper, a company-internal knowledge base, another PitchProbe...)
can hand extra tools to the agents. Nothing changes in the agent code: the
tools are discovered at build time and appended to the agent's tool list.

MCP is OFF unless configured. With no config the app never imports
``langchain_mcp_adapters`` and runs exactly as before.

Configuration
-------------
Point ``PITCHPROBE_MCP_CONFIG`` at a JSON file (see mcp_servers.example.json),
or put the same JSON inline in ``PITCHPROBE_MCP_SERVERS``::

    {
      "servers": {
        "filings": {
          "transport": "streamable_http",
          "url": "http://localhost:8765/mcp",
          "agents": ["market", "risk", "fact_check"],   # optional, default: all
          "tools": ["search_filings"]                    # optional allow-list
        },
        "files": {
          "transport": "stdio",
          "command": "npx",
          "args": ["-y", "@modelcontextprotocol/server-filesystem", "./data"]
        }
      }
    }

Everything except ``agents`` and ``tools`` is passed to
``langchain_mcp_adapters.client.MultiServerMCPClient`` unchanged, so any
transport it supports works (stdio, sse, streamable_http, websocket).
``${VAR}`` in string values is expanded from the environment, which keeps
API keys out of the JSON file.

Safety
------
* Tool names are prefixed with the server name (``filings_search_filings``)
  so an external tool can never shadow a built-in one like ``search_web``.
* MCP tool output goes through the same Part 9 middleware as every other
  tool (ToolOutputSanitizerMiddleware strips prompt-injection attempts).
* A server that is down or misconfigured is logged and skipped. It never
  stops an analysis.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import logging
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

from langchain_core.tools import BaseTool, StructuredTool

from pitchprobe import config

log = logging.getLogger("pitchprobe.mcp")

# Keys PitchProbe reads itself; the rest of a server entry goes to the MCP client.
_PITCHPROBE_KEYS = {"agents", "tools", "enabled"}
_ENV_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


class MCPConfigError(ValueError):
    pass


# ------------------------------------------------------------------ config

def _expand_env(value: Any) -> Any:
    if isinstance(value, str):
        return _ENV_RE.sub(lambda m: os.getenv(m.group(1), ""), value)
    if isinstance(value, list):
        return [_expand_env(v) for v in value]
    if isinstance(value, dict):
        return {k: _expand_env(v) for k, v in value.items()}
    return value


def load_mcp_config(raw: Optional[str] = None, path: Optional[str] = None) -> dict[str, dict]:
    """
    Return ``{server_name: entry}``. Reads, in order: the ``raw`` / ``path``
    arguments, ``PITCHPROBE_MCP_SERVERS`` (inline JSON), ``PITCHPROBE_MCP_CONFIG``
    (file path). Returns {} when nothing is configured.
    """
    raw = raw if raw is not None else config.MCP_SERVERS_JSON
    path = path if path is not None else config.MCP_CONFIG_PATH
    if not raw and path:
        p = Path(path)
        if not p.is_file():
            raise MCPConfigError(f"MCP config file not found: {p}")
        raw = p.read_text(encoding="utf-8")
    if not raw or not raw.strip():
        return {}
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        raise MCPConfigError(f"MCP config is not valid JSON: {e}") from e

    # Accept both {"servers": {...}} and the Claude-Desktop style {"mcpServers": {...}}.
    servers = data.get("servers", data.get("mcpServers", data)) if isinstance(data, dict) else None
    if not isinstance(servers, dict):
        raise MCPConfigError("MCP config must be an object of {server_name: settings}")

    out: dict[str, dict] = {}
    for name, entry in servers.items():
        if not isinstance(entry, dict):
            raise MCPConfigError(f"MCP server '{name}' must be an object")
        if entry.get("enabled", True) is False:
            continue
        entry = _expand_env(dict(entry))
        if "transport" not in entry:  # Claude-Desktop style entries omit it
            entry["transport"] = "stdio" if "command" in entry else "streamable_http"
        out[name] = entry
    return out


def connections_for(servers: dict[str, dict], agent: Optional[str] = None) -> dict[str, dict]:
    """Client connection dicts for the servers this agent may use."""
    conns = {}
    for name, entry in servers.items():
        allowed = entry.get("agents")
        if agent is not None and allowed and agent not in allowed:
            continue
        conns[name] = {k: v for k, v in entry.items() if k not in _PITCHPROBE_KEYS}
    return conns


# ------------------------------------------------------------------ async -> sync

def run_sync(coro):
    """
    Run a coroutine from sync code. The agents are invoked synchronously inside
    graph nodes; if an event loop is already running in this thread (e.g. a
    notebook) the coroutine runs on a worker thread instead.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def _flatten(result: Any) -> Any:
    """
    MCP results come back as content blocks. Text-only results become one string,
    which every chat provider accepts as tool-message content (Groq rejects lists).
    """
    if isinstance(result, list) and result and all(
        isinstance(b, dict) and b.get("type") == "text" for b in result
    ):
        return "\n".join(b.get("text", "") for b in result)
    return result


def make_sync_compatible(tool: BaseTool) -> BaseTool:
    """
    MCP adapter tools are async-only. Wrap one so ``.invoke`` works too.
    Each call opens a short-lived MCP session, so it is safe across event loops.
    """
    if getattr(tool, "func", None) is not None:
        return tool

    async def _acall(**kwargs):
        return _flatten(await tool.ainvoke(kwargs))

    def _call(**kwargs):
        return _flatten(run_sync(tool.ainvoke(kwargs)))

    return StructuredTool(
        name=tool.name,
        description=tool.description,
        args_schema=tool.args_schema,
        func=_call,
        coroutine=_acall,
        metadata={**(tool.metadata or {}), "source": "mcp"},
    )


# ------------------------------------------------------------------ public API

async def aload_mcp_tools(
    agent: Optional[str] = None, servers: Optional[dict[str, dict]] = None
) -> list[BaseTool]:
    """Discover tools from every configured server this agent may use."""
    servers = load_mcp_config() if servers is None else servers
    conns = connections_for(servers, agent)
    if not conns:
        return []

    from langchain_mcp_adapters.client import MultiServerMCPClient

    tools: list[BaseTool] = []
    # One client per server, so one broken server does not hide the others.
    for name, conn in conns.items():
        try:
            client = MultiServerMCPClient({name: conn}, tool_name_prefix=True)
            server_tools = await client.get_tools(server_name=name)
        except Exception as e:  # unreachable server, bad command, auth error...
            log.warning("MCP server '%s' skipped: %s: %s", name, type(e).__name__, e)
            continue
        allow = servers[name].get("tools")
        if allow:
            wanted = {f"{name}_{t}" for t in allow} | set(allow)
            server_tools = [t for t in server_tools if t.name in wanted]
        tools.extend(server_tools)
    return tools


def load_mcp_tools(agent: Optional[str] = None, servers: Optional[dict[str, dict]] = None) -> list[BaseTool]:
    """Sync version of :func:`aload_mcp_tools`; tools also support ``.invoke``."""
    return [make_sync_compatible(t) for t in run_sync(aload_mcp_tools(agent, servers))]


@lru_cache(maxsize=None)
def get_mcp_tools(agent: Optional[str] = None) -> tuple[BaseTool, ...]:
    """
    Cached entry point used by the agent builders. Returns () when MCP is not
    configured or the config is broken, so agents always build.
    """
    try:
        servers = load_mcp_config()
    except MCPConfigError as e:
        log.warning("MCP disabled: %s", e)
        return ()
    if not servers:
        return ()
    try:
        tools = load_mcp_tools(agent, servers)
    except ImportError:
        log.warning("MCP servers are configured but langchain-mcp-adapters is not installed")
        return ()
    if tools:
        log.info("MCP: %d external tool(s) for %s: %s", len(tools), agent or "all agents",
                 ", ".join(t.name for t in tools))
    return tuple(tools)
