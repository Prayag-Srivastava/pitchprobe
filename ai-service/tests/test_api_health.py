from pydantic import BaseModel

from api.health import assess_run


class R(BaseModel):
    x: int = 1


RL = "[market agent error: RateLimitError: Error code: 429 - Rate limit reached for model on tokens per minute (TPM)]"


def test_all_specialists_failed_on_rate_limit():
    h = assess_run({
        "specialist_reports": [{"name": "market", "report": RL},
                               {"name": "risk", "report": "[risk agent error: RateLimitError: 429]"}],
        "final_report": R(), "final_summary": "memo",
    })
    assert h["outcome"] == "failed"
    assert h["rate_limited"] is True
    assert h["failed_agents"] == ["market", "risk"]
    assert "rate limit" in h["reason"]


def test_partial_failure_is_degraded():
    h = assess_run({
        "specialist_reports": [{"name": "market", "report": R()}, {"name": "team", "report": "[team agent failed to produce a report: x]"}],
        "final_report": R(), "final_summary": "memo",
    })
    assert h["outcome"] == "degraded" and h["failed_agents"] == ["team"] and not h["rate_limited"]


def test_review_errors_degrade():
    h = assess_run({"specialist_reports": [{"name": "market", "report": {"a": 1}}], "final_report": {"b": 2},
                    "review_errors": ["critic (round 1): APIError: boom"]})
    assert h["outcome"] == "degraded"


def test_synthesis_failure_and_ok_and_reject():
    base = {"specialist_reports": [{"name": "market", "report": R()}]}
    assert assess_run({**base, "final_report": None, "final_summary": "[Synthesis failed for X: 413 Request too large]"})["outcome"] == "failed"
    assert assess_run({**base, "final_report": R(), "final_summary": "ok"})["outcome"] == "ok"
    assert assess_run({**base, "review_action": "reject", "final_summary": "Analysis rejected"})["outcome"] == "rejected"
