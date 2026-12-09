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
    t.on_llm_end(LLMResult(generations=[[ChatGeneration(message=_ai("llama-3.3-70b-versatile", 1_000_000, 1_000_000))]]))
    t.on_llm_end(LLMResult(generations=[[ChatGeneration(message=_ai("llama-3.1-8b-instant", 1_000_000, 0))]]))
    assert t.total_tokens == 3_000_000
    assert abs(t.total_cost - (0.59 + 0.79 + 0.05)) < 1e-9
    assert t.summary()["by_model"]["llama-3.3-70b-versatile"]["calls"] == 1


def test_price_override_env(monkeypatch):
    monkeypatch.setenv("PITCHPROBE_PRICE_LLAMA_3_3_70B_VERSATILE", "1,2")
    t = CostTracker()
    t.record("llama-3.3-70b-versatile", 1_000_000, 1_000_000)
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
        t.record("llama-3.3-70b-versatile", 1_000_000, 0)  # $0.59 > 50% budget
        mw.wrap_model_call(req, lambda r: seen.append(r.model))
    assert seen == [big, small] and mw.downgrades == 1


def test_model_for_role_env_override_and_reasoning(monkeypatch):
    assert model_for_role("critic")["model"] == "llama-3.3-70b-versatile"
    monkeypatch.setenv("PITCHPROBE_MODEL_CRITIC", "openai/gpt-oss-120b")
    spec = model_for_role("critic")
    assert spec["model"] == "openai/gpt-oss-120b" and spec["reasoning_effort"] == "medium"


def test_cost_tracker_is_hashable_and_survives_config_merge():
    """Regression: @dataclass made CostTracker unhashable, and LangChain merges
    callback handlers with set(), so every bound model call raised TypeError."""
    from langchain_core.runnables import RunnableLambda

    t = CostTracker()
    assert hash(t) == hash(t) and len({t, t}) == 1
    model = GenericFakeChatModel(messages=iter([_ai("llama-3.3-70b-versatile", 10, 5)]))
    bound = model.with_config(tags=["nostream"])          # like the supervisor/synth LLMs
    outer = RunnableLambda(lambda x: bound.invoke(x))      # a node calling a model inside a run
    with t:
        out = outer.invoke("hi", config={"callbacks": [t]})
    assert out.content == "x" and t.total_tokens == 15


def test_two_trackers_are_distinct_handlers():
    a, b = CostTracker(), CostTracker()
    assert a != b and len({a, b}) == 2
