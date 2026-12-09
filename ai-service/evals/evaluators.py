"""
Evaluators for PitchProbe runs (Part 10).

Each evaluator takes (outputs, example) and returns {"key", "score", "comment"}.
`outputs` is the final graph state; `example` is one entry of dataset.json.
They are plain functions so they run locally and also plug into
langsmith.evaluate() through `as_langsmith_evaluator`.
"""

from __future__ import annotations

from typing import Any, Callable

REQUIRED_SECTIONS = ["## Summary", "## Recommendation", "## Concerns", "## Sources & verification"]
VALID_RECS = {"strong_invest", "invest_with_caution", "neutral", "weak_pass", "strong_pass"}


def _rec(outputs: dict) -> str | None:
    fr = outputs.get("final_report")
    if fr is None:
        return None
    return fr.get("investment_recommendation") if isinstance(fr, dict) else getattr(fr, "investment_recommendation", None)


def recommendation_in_band(outputs: dict, example: dict) -> dict:
    rec = _rec(outputs)
    ok = rec in set(example["acceptable_recommendations"])
    return {"key": "recommendation_in_band", "score": int(ok),
            "comment": f"got {rec}, acceptable {example['acceptable_recommendations']}"}


def structured_output_valid(outputs: dict, example: dict) -> dict:
    ok = _rec(outputs) in VALID_RECS and bool(outputs.get("fact_check")) and bool(outputs.get("critique"))
    return {"key": "structured_output_valid", "score": int(ok), "comment": ""}


def memo_has_sections(outputs: dict, example: dict) -> dict:
    memo = outputs.get("final_memo") or ""
    missing = [s for s in REQUIRED_SECTIONS if s not in memo]
    return {"key": "memo_has_sections", "score": 1 - len(missing) / len(REQUIRED_SECTIONS),
            "comment": f"missing {missing}" if missing else ""}


def mentions_key_facts(outputs: dict, example: dict) -> dict:
    memo = (outputs.get("final_memo") or "").lower()
    terms = example.get("must_mention", [])
    hit = [t for t in terms if t.lower() in memo]
    return {"key": "mentions_key_facts", "score": len(hit) / len(terms) if terms else 1.0,
            "comment": f"missing {sorted(set(terms) - set(hit))}" if len(hit) < len(terms) else ""}


def fact_check_support_rate(outputs: dict, example: dict) -> dict:
    claims = (outputs.get("fact_check") or {}).get("claims", [])
    if not claims:
        return {"key": "fact_check_support_rate", "score": 0.0, "comment": "no claims checked"}
    supported = sum(c["verdict"] == "supported" for c in claims)
    contradicted = sum(c["verdict"] == "contradicted" for c in claims)
    return {"key": "fact_check_support_rate", "score": round(supported / len(claims), 3),
            "comment": f"{supported}/{len(claims)} supported, {contradicted} contradicted"}


def contradicted_claims_removed(outputs: dict, example: dict) -> dict:
    """The editor must not repeat a contradicted claim verbatim in the memo body."""
    claims = (outputs.get("fact_check") or {}).get("claims", [])
    memo = outputs.get("final_memo") or ""
    body = memo.split("## Sources & verification")[0].lower()
    bad = [c["claim"] for c in claims if c["verdict"] == "contradicted" and c["claim"].lower() in body]
    return {"key": "contradicted_claims_removed", "score": int(not bad),
            "comment": f"still in memo: {bad}" if bad else ""}


def cost_under_budget(outputs: dict, example: dict, budget_usd: float = 0.25) -> dict:
    cost = (outputs.get("usage") or {}).get("total_cost_usd")
    if cost is None:
        return {"key": "cost_under_budget", "score": None, "comment": "no usage recorded"}
    return {"key": "cost_under_budget", "score": int(cost <= budget_usd), "comment": f"${cost:.4f}"}


ALL_EVALUATORS: list[Callable[[dict, dict], dict]] = [
    structured_output_valid, recommendation_in_band, memo_has_sections, mentions_key_facts,
    fact_check_support_rate, contradicted_claims_removed, cost_under_budget,
]


JUDGE_PROMPT = """Grade this investment memo from 1 to 5 on each of: evidence (claims are
sourced and hedged when uncertain), reasoning (recommendation follows from strengths and
concerns), and usefulness (a partner could act on it). Return the three integers."""


def llm_judge(outputs: dict, example: dict, llm=None) -> dict:
    """LLM-as-judge memo quality (0..1). Optional: costs one big-model call per example."""
    from pydantic import BaseModel, Field

    class Grade(BaseModel):
        evidence: int = Field(ge=1, le=5)
        reasoning: int = Field(ge=1, le=5)
        usefulness: int = Field(ge=1, le=5)

    if llm is None:
        from pitchprobe.agents._review_common import get_review_model

        llm = get_review_model("judge").with_structured_output(Grade)
    g = llm.invoke([{"role": "system", "content": JUDGE_PROMPT},
                    {"role": "user", "content": outputs.get("final_memo") or "(empty)"}])
    score = (g.evidence + g.reasoning + g.usefulness - 3) / 12
    return {"key": "llm_judge", "score": round(score, 3),
            "comment": f"evidence={g.evidence} reasoning={g.reasoning} usefulness={g.usefulness}"}


def as_langsmith_evaluator(fn: Callable[[dict, dict], dict]):
    """Adapt (outputs, example) -> LangSmith's (outputs, reference_outputs) signature."""
    def _ev(outputs: dict, reference_outputs: dict) -> dict:
        return fn(outputs, reference_outputs)

    _ev.__name__ = fn.__name__
    return _ev


def score_run(outputs: dict, example: dict, evaluators=None) -> dict[str, Any]:
    return {r["key"]: r for r in (fn(outputs, example) for fn in (evaluators or ALL_EVALUATORS))}
