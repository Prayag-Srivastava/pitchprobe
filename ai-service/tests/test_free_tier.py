"""
Free-tier behaviour, all offline: per-agent models, waiting out per-minute 429s,
falling back to a second provider on a daily 429, token trimming and per-agent
token accounting. The "Gemini" fallback here is a ChatGroq client pointed at the
same local mock under another model name, so tool calling works end to end.
"""

import pytest

import mock_groq
from test_live_path import live_path  # noqa: F401  (fixture)

FAKE_FALLBACK = "gemini-fake-flash"


@pytest.fixture
def fallback_on(live_path, monkeypatch):  # noqa: F811
    import os

    from langchain_groq import ChatGroq

    from pitchprobe import config, fallback, token_limits

    monkeypatch.setattr(config, "FALLBACK_ENABLED", True)
    monkeypatch.setattr(config, "FALLBACK_MODEL", FAKE_FALLBACK)
    monkeypatch.setattr(token_limits, "_sleep", lambda s: None)  # don't really wait in tests
    fallback.set_fallback_factory(lambda max_tokens, temperature: ChatGroq(
        model=FAKE_FALLBACK, base_url=os.environ["GROQ_BASE_URL"], api_key="gsk_mock",
        max_tokens=max_tokens, max_retries=0))
    fallback.reset_exhausted()
    yield
    fallback.set_fallback_factory(None)
    fallback.reset_exhausted()


# ------------------------------------------------------------------ pure helpers

def test_agents_are_spread_across_groq_models(monkeypatch):
    from pitchprobe import config

    models = {config.agent_model(a) for a in config.AGENTS}
    assert models == {"openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.8-27b"}
    # Tool-calling agents stay on models with tool support on Groq.
    for agent in ("market", "risk", "team", "fact_check"):
        assert config.agent_model(agent) in models
    monkeypatch.setenv("PITCHPROBE_MODEL_TEAM", "openai/gpt-oss-120b")
    assert config.agent_model("team") == "openai/gpt-oss-120b"


def test_rate_limit_parsing():
    from pitchprobe import fallback as fb

    class E(Exception):
        status_code = 429

    daily = E("Rate limit reached ... on tokens per day (TPD): Limit 200000. Please try again in 7m12.5s.")
    minute = E("Rate limit reached ... on tokens per minute (TPM): Limit 8000. Please try again in 450ms.")
    assert fb.is_daily_limit(daily) and fb.retry_after_seconds(daily) == pytest.approx(432.5)
    assert not fb.is_daily_limit(minute) and fb.retry_after_seconds(minute) == pytest.approx(0.45)
    assert fb.short_reason(daily) == "daily limit reached"
    assert fb.translate_tool_choice({"type": "function", "function": {"name": "Report"}}) == "Report"


def test_web_results_are_cut_to_the_top_three():
    from pitchprobe.tools.web import compact_results

    raw = {"query": "q", "results": [
        {"title": f"t{i}", "url": f"https://e.com/{i}", "content": "word " * 2000, "score": 0.9}
        for i in range(5)]}
    text = compact_results(raw, max_results=3, max_chars=300)
    assert "https://e.com/2" in text and "https://e.com/3" not in text
    assert len(text) < 3 * 400 and "score" not in text


def test_cost_tracker_counts_tokens_per_agent():
    import uuid

    from langchain_core.messages import AIMessage
    from langchain_core.outputs import ChatGeneration, LLMResult

    from pitchprobe.middleware.cost import CostTracker

    t = CostTracker()
    for ns, model in (("market_specialist:1|model:2", "openai/gpt-oss-120b"), ("critic:9", "qwen/qwen3.8-27b"),
                      ("synthesizer:3", "openai/gpt-oss-120b")):
        rid = uuid.uuid4()
        t.on_chat_model_start({}, [[]], run_id=rid, metadata={"langgraph_checkpoint_ns": ns})
        msg = AIMessage(content="x", usage_metadata={"input_tokens": 100, "output_tokens": 10, "total_tokens": 110},
                        response_metadata={"model_name": model})
        t.on_llm_end(LLMResult(generations=[[ChatGeneration(message=msg)]]), run_id=rid)
    by_agent = t.summary()["by_agent"]
    assert set(by_agent) == {"market", "critic", "writer"}
    assert by_agent["critic"]["models"] == ["qwen/qwen3.8-27b"] and by_agent["market"]["input"] == 100
    assert "market" in t.table()


# ------------------------------------------------------------------ live path (mock Groq)

def test_per_minute_429_waits_and_retries_the_same_model(fallback_on):
    from pitchprobe.llm import get_chat_model

    mock_groq.Handler.minute_limited = {"openai/gpt-oss-20b": 1}
    out = get_chat_model("specialist", model="openai/gpt-oss-20b").invoke("hello")
    assert out.content
    assert [r["model"] for r in mock_groq.Handler.requests] == ["openai/gpt-oss-20b"] * 2  # no fallback


def test_daily_429_falls_back_and_skips_the_exhausted_model(fallback_on, capsys):
    from pitchprobe import fallback
    from pitchprobe.llm import get_chat_model

    mock_groq.Handler.daily_limited = {"openai/gpt-oss-20b"}
    model = get_chat_model("specialist", model="openai/gpt-oss-20b")
    assert model.invoke("hello").content
    assert fallback.is_exhausted("openai/gpt-oss-20b")
    assert "switched to " + FAKE_FALLBACK in capsys.readouterr().out
    n = len(mock_groq.Handler.requests)
    assert model.invoke("again").content
    # The second call goes straight to the fallback (and the 413 alternative), not to the exhausted model.
    assert "openai/gpt-oss-20b" not in [r["model"] for r in mock_groq.Handler.requests[n:]]


def test_fallback_keeps_tools_and_forced_tool_choice(fallback_on):
    from pydantic import BaseModel

    from pitchprobe import config
    from pitchprobe.llm import get_chat_model

    class Verdict(BaseModel):
        winner: str

    mock_groq.Handler.daily_limited = {config.SMALL_MODEL, config.BIG_MODEL}
    out = get_chat_model("specialist", model=config.SMALL_MODEL).with_structured_output(
        Verdict, method="function_calling").invoke("decide")
    assert isinstance(out, Verdict)
    last = mock_groq.Handler.requests[-1]
    assert last["model"] == FAKE_FALLBACK and last["tools"][0]["function"]["name"] == "Verdict"


def test_full_run_survives_a_used_up_daily_quota(fallback_on):
    """The run that failed live: gpt-oss-20b out of daily tokens mid-run. Now it completes."""
    from pitchprobe.graph import build_graph
    from pitchprobe.graph.runner import run_interactive

    mock_groq.Handler.daily_limited = {"openai/gpt-oss-20b"}
    out = run_interactive(build_graph(), "free-tier", "Airbnb", ask=lambda _p: "")
    assert out["review_errors"] == []
    assert all(not isinstance(e["report"], str) for e in out["specialist_reports"])
    assert out["final_memo"].startswith("# Airbnb")
    assert FAKE_FALLBACK in out["usage"]["by_model"]
    # supervisor and editor run on gpt-oss-20b by default, so they fell back.
    assert out["usage"]["by_agent"]["supervisor"]["models"] == [FAKE_FALLBACK]
    assert out["usage"]["by_agent"]["editor"]["models"] == [FAKE_FALLBACK]


def test_fallback_event_reaches_the_api_stream(fallback_on):
    from langgraph.checkpoint.memory import InMemorySaver

    from api.streaming import stream_run
    from pitchprobe.graph import build_graph

    mock_groq.Handler.daily_limited = {"openai/gpt-oss-20b"}
    graph = build_graph(checkpointer=InMemorySaver(), with_approval=False)
    events = list(stream_run(graph, "api-fallback", {"startup_name": "Airbnb"}))
    fallbacks = [e for e in events if e.get("type") == "tool_event" and e.get("event") == "model_fallback"]
    assert fallbacks and all(e["from_model"] == "openai/gpt-oss-20b" for e in fallbacks)
    assert {"supervisor", "editor"} <= {e["agent"] for e in fallbacks}
    assert len(fallbacks) == len({(e["agent"], e["from_model"]) for e in fallbacks})  # once per agent
    assert events[-1]["type"] == "completed"
    assert events[-1]["usage"]["by_agent"]


def test_model_not_on_the_account_switches_to_another_groq_model(fallback_on):
    """If the account can't use qwen (plan, retired), its agents move to gpt-oss for good, not to Gemini."""
    from pitchprobe import config, fallback
    from pitchprobe.agents._review_common import get_review_model

    mock_groq.Handler.unavailable = {"qwen/qwen3.8-27b"}
    model = get_review_model("critic")
    assert model.model_name == "qwen/qwen3.8-27b"
    assert model.invoke("score this").content
    assert fallback.is_unavailable("qwen/qwen3.8-27b")
    assert mock_groq.Handler.requests[-1]["model"] == config.SMALL_MODEL
    n = len(mock_groq.Handler.requests)
    assert model.invoke("again").content
    assert [r["model"] for r in mock_groq.Handler.requests[n:]] == [config.SMALL_MODEL]  # qwen not retried


def test_full_run_without_qwen_access(fallback_on):
    from pitchprobe.graph import build_graph
    from pitchprobe.graph.runner import run_interactive

    mock_groq.Handler.unavailable = {"qwen/qwen3.8-27b"}
    out = run_interactive(build_graph(), "no-qwen", "Airbnb", ask=lambda _p: "")
    assert out["review_errors"] == [] and out["final_memo"].startswith("# Airbnb")
    assert "qwen/qwen3.8-27b" not in out["usage"]["by_model"] and FAKE_FALLBACK not in out["usage"]["by_model"]


# ------------------------------------------------------------------ malformed tool calls (debate judge, live)

def test_malformed_tool_call_falls_back(fallback_on):
    from pydantic import BaseModel

    from pitchprobe import config
    from pitchprobe.fallback import short_reason
    from pitchprobe.llm import get_chat_model

    class Verdict(BaseModel):
        winner: str

    mock_groq.Handler.bad_tool_args = {config.SMALL_MODEL}
    out = get_chat_model("specialist", model=config.SMALL_MODEL).with_structured_output(
        Verdict, method="function_calling").invoke("decide")
    assert isinstance(out, Verdict)
    assert mock_groq.Handler.requests[-1]["model"] == FAKE_FALLBACK
    assert short_reason(Exception("tool call validation failed: parameters for tool X did not match schema")) \
        == "malformed tool call"


def test_malformed_tool_call_mid_stream_falls_back(fallback_on):
    """Groq opens the stream, sends an empty chunk, then fails: the fallback still answers."""
    from pydantic import BaseModel

    from pitchprobe import config
    from pitchprobe.llm import get_chat_model

    class Verdict(BaseModel):
        winner: str

    mock_groq.Handler.bad_tool_args = {config.SMALL_MODEL}
    llm = get_chat_model("specialist", model=config.SMALL_MODEL).with_structured_output(
        Verdict, method="function_calling")
    chunks = list(llm.stream("decide"))
    assert chunks and isinstance(chunks[-1], Verdict)
    assert mock_groq.Handler.requests[0].get("stream") and mock_groq.Handler.requests[-1]["model"] == FAKE_FALLBACK


def test_debate_judge_survives_malformed_verdicts(fallback_on):
    from pitchprobe import config
    from pitchprobe.agents import debate

    debate._models.clear()
    mock_groq.Handler.bad_tool_args = {config.agent_model("judge")}
    try:
        out = debate.run_debates("Acme", {"market": {"tam": "$5B"}}, ["Is TAM credible?"])
    finally:
        debate._models.clear()
    assert len(out) == 1 and out[0].winner in ("bull", "bear", "draw")
    assert any(r["model"] == FAKE_FALLBACK for r in mock_groq.Handler.requests)
