from langchain.agents.middleware import ModelRequest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, LLMResult

from pitchprobe.middleware.cost import CostTracker, TokenBudgetMiddleware, current_tracker
from pitchprobe.middleware.model_selection import BudgetAwareModelMiddleware, model_for_role


def _ai(model, i, o):
    return AIMessage(content="x", response_metadata={"model_name": model},
                     usage_metadata={"input_tokens": i, "output_tokens": o, "total_tokens": i + o})


def test_cost_tracker_prices_usage():
    t = CostTracker()
    t.on_llm_end(LLMResult(generations=[[ChatGeneration(message=_ai("openai/gpt-oss-120b", 1_000_000, 1_000_000))]]))
    t.on_llm_end(LLMResult(generations=[[ChatGeneration(message=_ai("openai/gpt-oss-20b", 1_000_000, 0))]]))
    assert t.total_tokens == 3_000_000
    assert abs(t.total_cost - (0.33 + 0.71 + 0.17)) < 1e-9
    assert t.summary()["by_model"]["openai/gpt-oss-120b"]["calls"] == 1


def test_price_override_env(monkeypatch):
    monkeypatch.setenv("PITCHPROBE_PRICE_OPENAI_GPT_OSS_120B", "1,2")
    t = CostTracker()
    t.record("openai/gpt-oss-120b", 1_000_000, 1_000_000)
    assert t.total_cost == 3.0


def test_tracker_context_var():
    assert current_tracker() is None
    with CostTracker(budget_usd=1.0) as t:
        assert current_tracker() is t
    assert current_tracker() is None


def test_token_budget_middleware_jumps_to_end():
    mw = TokenBudgetMiddleware(max_tokens=100)
    assert mw.before_model({"messages": [_ai("m", 10, 10)]}, None) is None
    out = mw.before_model({"messages": [_ai("m", 80, 40)]}, None)
    assert out["jump_to"] == "end"


def test_budget_aware_model_downgrades_when_near_budget():
    big = GenericFakeChatModel(messages=iter([AIMessage(content="big")]))
    small = GenericFakeChatModel(messages=iter([AIMessage(content="small")]))
    mw = BudgetAwareModelMiddleware(small_model_factory=lambda: small, downgrade_at=0.5)
    req = ModelRequest(model=big, messages=[HumanMessage(content="hi")])
    seen = []

    with CostTracker(budget_usd=1.0) as t:
        mw.wrap_model_call(req, lambda r: seen.append(r.model))
        t.record("openai/gpt-oss-120b", 2_000_000, 0)  # $0.66 > 50% budget
        mw.wrap_model_call(req, lambda r: seen.append(r.model))
    assert seen == [big, small] and mw.downgrades == 1


def test_model_for_role_env_override_and_reasoning(monkeypatch):
    from pitchprobe import config

    spec = model_for_role("critic")
    assert spec["model"] == config.agent_model("critic") == "qwen/qwen3.8-27b"
    assert spec["reasoning_effort"] == ("low" if config.ECONOMY_MODE else "medium")  # verdict agent
    assert model_for_role("editor")["reasoning_effort"] == "medium"
    monkeypatch.setenv("PITCHPROBE_MODEL_CRITIC", "some-plain-model")
    spec = model_for_role("critic")
    assert spec["model"] == "some-plain-model" and "reasoning_effort" not in spec


def test_no_retired_model_defaults():
    """Groq retired the Llama 3.x models on 2026-08-16; defaults must not point at them."""
    from pitchprobe import config
    from pitchprobe.middleware import model_selection

    for name in (config.DEFAULT_MODEL, config.BIG_MODEL, config.SMALL_MODEL,
                 *(r["model"] for r in model_selection.ROLE_DEFAULTS.values() if "model" in r),
                 *config.AGENT_MODEL_DEFAULTS.values()):
        assert "llama-3" not in name, name


def test_reasoning_model_gets_token_floor_and_effort(monkeypatch):
    """gpt-oss reasoning tokens count against max_tokens; tiny limits must be raised."""
    from pitchprobe import config, llm

    from pitchprobe import token_limits

    captured = {}
    monkeypatch.setattr(llm, "init_chat_model", lambda name, **kw: captured.update(name=name, **kw) or object())
    monkeypatch.setattr(token_limits, "TokenLimitedChatGroq",
                        lambda model, **kw: captured.update(name=model, **kw) or object())
    llm.get_chat_model.cache_clear()
    try:
        llm.get_chat_model("supervisor")  # role default max_tokens=512
        assert captured["name"] == "openai/gpt-oss-120b"
        assert captured["fallback_model"] == config.SMALL_MODEL
        assert captured["max_tokens"] >= config.REASONING_MIN_TOKENS
        assert captured["reasoning_effort"] == "medium"
        captured.clear()
        llm.get_chat_model("supervisor", model="plain-model")
        assert captured["max_tokens"] == 512 and "reasoning_effort" not in captured
    finally:
        llm.get_chat_model.cache_clear()


def test_cost_tracker_is_hashable_and_survives_config_merge():
    """Regression: @dataclass made CostTracker unhashable, and LangChain merges
    callback handlers with set(), so every bound model call raised TypeError."""
    from langchain_core.runnables import RunnableLambda

    t = CostTracker()
    assert hash(t) == hash(t) and len({t, t}) == 1
    model = GenericFakeChatModel(messages=iter([_ai("openai/gpt-oss-120b", 10, 5)]))
    bound = model.with_config(tags=["nostream"])          # like the supervisor/synth LLMs
    outer = RunnableLambda(lambda x: bound.invoke(x))      # a node calling a model inside a run
    with t:
        out = outer.invoke("hi", config={"callbacks": [t]})
    assert out.content == "x" and t.total_tokens == 15


def test_two_trackers_are_distinct_handlers():
    a, b = CostTracker(), CostTracker()
    assert a != b and len({a, b}) == 2
