"""Part 11: PitchProbe MCP server + external MCP tools for the agents (no API keys)."""

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("mcp")
pytest.importorskip("langchain_mcp_adapters")

from langchain.agents import create_agent
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage

from pitchprobe.integrations import mcp_client
from pitchprobe.integrations.mcp_client import (
    MCPConfigError, connections_for, get_mcp_tools, load_mcp_config, load_mcp_tools,
)
from pitchprobe.integrations.mcp_server import build_server

SERVICE_DIR = str(Path(__file__).resolve().parents[1])


def stdio_entry(**extra):
    """A config entry that launches PitchProbe's own MCP server over stdio."""
    return {
        "transport": "stdio",
        "command": sys.executable,
        "args": ["-m", "pitchprobe.integrations.mcp_server", "--no-web"],
        "cwd": SERVICE_DIR,
        **extra,
    }


def _text(result) -> str:
    """FastMCP.call_tool returns content blocks (optionally with structured output)."""
    blocks = result[0] if isinstance(result, tuple) else result
    return "".join(getattr(b, "text", "") for b in blocks)


# ------------------------------------------------------------------ config

def test_no_config_means_no_mcp(monkeypatch):
    monkeypatch.setattr(mcp_client.config, "MCP_SERVERS_JSON", "")
    monkeypatch.setattr(mcp_client.config, "MCP_CONFIG_PATH", "")
    get_mcp_tools.cache_clear()
    assert load_mcp_config() == {}
    assert get_mcp_tools("market") == ()


def test_config_formats_env_expansion_and_disabled(monkeypatch):
    monkeypatch.setenv("FILINGS_TOKEN", "s3cret")
    raw = json.dumps({"mcpServers": {
        "filings": {"url": "http://x/mcp", "headers": {"Authorization": "Bearer ${FILINGS_TOKEN}"}},
        "files": {"command": "npx", "args": ["server"]},
        "off": {"command": "nope", "enabled": False},
    }})
    servers = load_mcp_config(raw=raw, path="")
    assert set(servers) == {"filings", "files"}
    assert servers["filings"]["transport"] == "streamable_http"
    assert servers["filings"]["headers"]["Authorization"] == "Bearer s3cret"
    assert servers["files"]["transport"] == "stdio"


def test_config_from_file(tmp_path):
    f = tmp_path / "mcp.json"
    f.write_text(json.dumps({"servers": {"a": {"transport": "sse", "url": "http://a"}}}))
    assert load_mcp_config(raw="", path=str(f))["a"]["url"] == "http://a"
    with pytest.raises(MCPConfigError):
        load_mcp_config(raw="", path=str(tmp_path / "missing.json"))
    with pytest.raises(MCPConfigError):
        load_mcp_config(raw="{not json", path="")


def test_broken_config_does_not_break_agents(monkeypatch):
    monkeypatch.setattr(mcp_client.config, "MCP_SERVERS_JSON", "{oops")
    get_mcp_tools.cache_clear()
    assert get_mcp_tools("risk") == ()
    get_mcp_tools.cache_clear()


def test_connections_filtered_per_agent():
    servers = {
        "a": {"transport": "stdio", "command": "x", "agents": ["market"], "tools": ["t"]},
        "b": {"transport": "sse", "url": "http://b"},
    }
    assert set(connections_for(servers, "market")) == {"a", "b"}
    assert set(connections_for(servers, "risk")) == {"b"}
    assert "agents" not in connections_for(servers, "market")["a"]
    assert "tools" not in connections_for(servers, "market")["a"]


# ------------------------------------------------------------------ server

def test_server_lists_tools_prompt_and_resource():
    server = build_server(with_web=False)
    names = {t.name for t in asyncio.run(server.list_tools())}
    assert names == {"list_pitch_decks", "search_pitch_deck", "check_citations", "execute_python"}
    assert [p.name for p in asyncio.run(server.list_prompts())] == ["due_diligence_checklist"]
    assert [str(r.uri) for r in asyncio.run(server.list_resources())] == ["pitchprobe://decks"]

    full = build_server(with_web=True, with_analysis=True)
    names = {t.name for t in asyncio.run(full.list_tools())}
    assert {"search_web", "analyze_startup"} <= names


def test_server_tools_run_in_process(monkeypatch):
    # Import at call time: test_graph_flow purges pitchprobe.* from sys.modules.
    from pitchprobe.integrations import mcp_server

    monkeypatch.setattr(mcp_server.retrieval, "get_available_decks", lambda: ["Airbnb", "Stripe"])
    server = mcp_server.build_server(with_web=False)
    assert "Airbnb, Stripe" in _text(asyncio.run(server.call_tool("list_pitch_decks", {})))
    assert _text(asyncio.run(server.call_tool("execute_python", {"code": "2**10"}))) == "1024"
    assert "Rejected" in _text(asyncio.run(server.call_tool("execute_python", {"code": "open('x')"})))
    assert "uncited" in _text(asyncio.run(server.call_tool("check_citations", {"claim": "c", "sources": []})))


def test_analyze_startup_auto_approves(monkeypatch):
    """analyze_startup answers the approval gate and returns the edited report."""
    from pitchprobe.integrations import mcp_server

    calls = []

    class FakeGraph:
        def __init__(self):
            self.pending = True

        def invoke(self, inp, cfg):
            calls.append(inp)
            if isinstance(inp, dict):
                return {"startup_name": inp["startup_name"]}
            self.pending = False
            return {"edited_report": {"headline": "Invest"}, "final_memo": "# Memo"}

        def get_state(self, cfg):
            return type("S", (), {"interrupts": (object(),) if self.pending else ()})()

    monkeypatch.setattr("pitchprobe.graph.build_graph", lambda *a, **k: FakeGraph())
    out = mcp_server._run_analysis("Acme", "focus on burn")
    assert out == {"status": "ok", "startup": "Acme", "memo_markdown": "# Memo",
                   "report": {"headline": "Invest"}}
    assert calls[1].resume == {"action": "instructions", "instructions": "focus on burn"}


# ------------------------------------------------------------------ client <-> server over stdio

@pytest.fixture(scope="module")
def stdio_tools():
    return load_mcp_tools(servers={"pitchprobe": stdio_entry()})


def test_stdio_roundtrip_prefixed_and_sync(stdio_tools):
    by_name = {t.name: t for t in stdio_tools}
    assert set(by_name) == {
        "pitchprobe_list_pitch_decks", "pitchprobe_search_pitch_deck",
        "pitchprobe_check_citations", "pitchprobe_execute_python",
    }
    # Adapter tools are async-only; ours are wrapped so the sync agents can call them.
    out = by_name["pitchprobe_execute_python"].invoke({"code": "round(50e9 * 0.02 / 1e6)"})
    assert out == "1000"
    assert "1000" in str(asyncio.run(by_name["pitchprobe_execute_python"].ainvoke({"code": "1000"})))


def test_tool_allowlist_agent_scope_and_dead_server():
    servers = {
        "pitchprobe": stdio_entry(agents=["fact_check"], tools=["execute_python"]),
        "dead": {"transport": "stdio", "command": sys.executable, "args": ["-c", "raise SystemExit(1)"]},
    }
    tools = load_mcp_tools("fact_check", servers)
    assert [t.name for t in tools] == ["pitchprobe_execute_python"]  # dead server skipped
    assert load_mcp_tools("market", {"pitchprobe": servers["pitchprobe"]}) == []


class ToolFake(FakeMessagesListChatModel):
    def bind_tools(self, tools: Any, **kwargs: Any):
        return self


def test_create_agent_calls_mcp_tool(stdio_tools):
    model = ToolFake(responses=[
        AIMessage(content="", tool_calls=[{"name": "pitchprobe_execute_python",
                                           "args": {"code": "print(12 * 12)"}, "id": "c1"}]),
        AIMessage(content="It is 144."),
    ])
    agent = create_agent(model=model, tools=list(stdio_tools))
    out = agent.invoke({"messages": [{"role": "user", "content": "12 squared?"}]})
    tool_msg = next(m for m in out["messages"] if m.type == "tool")
    assert "144" in str(tool_msg.content)


def test_specialist_builder_appends_mcp_tools(monkeypatch):
    from langchain_core.tools import tool

    from pitchprobe.agents import _base

    @tool
    def ext_lookup(q: str) -> str:
        """External lookup."""
        return q

    captured = {}
    monkeypatch.setattr(_base, "get_mcp_tools", lambda agent: (ext_lookup,) if agent == "market" else ())
    monkeypatch.setattr(_base, "create_agent", lambda **kw: captured.update(kw) or "agent")
    from pitchprobe.agents.market import create_market_research_agent

    create_market_research_agent()
    names = [t.name for t in captured["tools"]]
    assert names == ["list_available_pitch_decks", "search_pitch_deck", "search_web", "ext_lookup"]
