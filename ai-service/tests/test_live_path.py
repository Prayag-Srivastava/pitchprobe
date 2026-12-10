"""
Runs the whole graph through the REAL live code path (ChatGroq clients, bind_tools,
with_structured_output, create_agent + the Part 9 middleware, a real CostTracker in
the run config, streaming) against a local mock of the Groq API. This is the path
the offline fakes skipped, where the live run crashed with
"TypeError: unhashable type: 'CostTracker'".
"""

import pytest

import mock_groq


@pytest.fixture
def live_path(monkeypatch):
    server, url = mock_groq.start()
    mock_groq.Handler.reset()
    monkeypatch.setenv("GROQ_BASE_URL", url)
    monkeypatch.setenv("GROQ_API_KEY", "gsk_mock")
    monkeypatch.setenv("PITCHPROBE_RPS", "100")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")

    from pitchprobe import llm
    from pitchprobe.agents import critic, debate, editor
    from pitchprobe.middleware import rate_limit
    from pitchprobe.agents import market, risk, team
    from pitchprobe.tools import retrieval, web

    # Agents are cached with their model client; each test has its own mock server.
    caches = (llm.get_chat_model, rate_limit.get_rate_limiter,
              market.get_market_agent, risk.get_risk_agent, team.get_team_agent)
    for cache in caches:
        cache.cache_clear()
    monkeypatch.setattr(critic, "_llm", None)
    monkeypatch.setattr(editor, "_llm", None)
    monkeypatch.setattr(debate, "_models", {})

    class FakeTavily:
        def invoke(self, q):
            return {"results": [{"url": "https://example.com/evidence", "content": "evidence 2024"}]}

    monkeypatch.setattr(web, "_tavily", lambda: FakeTavily())
    monkeypatch.setattr(retrieval, "get_available_decks", lambda: [])
    yield
    server.shutdown()
    for cache in caches:
        cache.cache_clear()


def test_full_run_with_real_clients_and_cost_tracker(live_path, capsys):
    from pitchprobe.graph import build_graph
    from pitchprobe.graph.runner import run_interactive

    out = run_interactive(build_graph(), "live-path", "Airbnb", ask=lambda _p: "")
    printed = capsys.readouterr().out

    assert "unhashable" not in printed and "FAILED" not in printed
    assert out["review_errors"] == []
    reports = {e["name"]: e["report"] for e in out["specialist_reports"]}
    assert reports and all(not isinstance(r, str) for r in reports.values())
    assert out["final_memo"].startswith("# Airbnb")
    # Groq rejects response_format (JSON mode) together with tools, so agents must
    # return structured output through a tool call (ToolStrategy).
    assert not any(r.get("tools") and r.get("response_format") for r in mock_groq.Handler.requests)
    # Agents are spread across Groq models so each model's daily quota is used.
    from pitchprobe import config

    used = {r["model"] for r in mock_groq.Handler.requests}
    assert used <= set(config.AGENT_MODEL_DEFAULTS.values()) and len(used) == 3, used
    assert all(r.get("reasoning_effort") in ("medium", "low") for r in mock_groq.Handler.requests)
    # Every LLM call went through the tracker.
    assert out["usage"]["total_tokens"] == 120 * len(mock_groq.Handler.requests) > 0


def test_specialist_failure_shows_the_real_error(live_path, monkeypatch, capsys):
    from pitchprobe.graph import build_graph
    from pitchprobe.graph.runner import run_interactive

    monkeypatch.setenv("GROQ_BASE_URL", "http://127.0.0.1:9")  # nothing listens here
    from pitchprobe import llm
    from pitchprobe.middleware import default_middleware as _dm  # noqa: F401
    llm.get_chat_model.cache_clear()

    import pitchprobe.middleware as mw
    from langchain.agents.middleware import ModelRetryMiddleware
    real = mw.default_middleware

    def fast_retry(**kw):  # keep the test quick: no retry backoff
        stack = real(**kw)
        return [ModelRetryMiddleware(max_retries=0, on_failure="error") if isinstance(m, ModelRetryMiddleware) else m
                for m in stack]

    monkeypatch.setattr("pitchprobe.agents._base.default_middleware", fast_retry)
    out = run_interactive(build_graph(with_review=False), "live-fail", "Airbnb", ask=lambda _p: "reject")
    printed = capsys.readouterr().out
    assert "market FAILED: [market agent error: APIConnectionError" in printed
    assert "Supervisor failed (APIConnectionError" in printed
