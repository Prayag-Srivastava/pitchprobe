from evals.evaluators import score_run

EXAMPLE = {"startup_name": "Theranos", "acceptable_recommendations": ["weak_pass", "strong_pass"],
           "must_mention": ["fraud"]}

GOOD = {
    "final_report": {"investment_recommendation": "strong_pass"},
    "fact_check": {"claims": [
        {"claim": "raised $700M", "verdict": "supported"},
        {"claim": "tests run on a drop of blood", "verdict": "contradicted"},
    ]},
    "critique": {"overall_quality": 7},
    "final_memo": "# Theranos\n## Summary\nFraud.\n## Recommendation\nPass\n## Concerns\nx\n"
                  "## Sources & verification\n- tests run on a drop of blood",
    "usage": {"total_cost_usd": 0.05},
}


def test_good_run_scores_full():
    s = score_run(GOOD, EXAMPLE)
    assert s["recommendation_in_band"]["score"] == 1
    assert s["memo_has_sections"]["score"] == 1
    assert s["mentions_key_facts"]["score"] == 1
    assert s["fact_check_support_rate"]["score"] == 0.5
    assert s["contradicted_claims_removed"]["score"] == 1  # only in the appendix
    assert s["cost_under_budget"]["score"] == 1


def test_bad_run():
    bad = {**GOOD, "final_report": {"investment_recommendation": "strong_invest"},
           "final_memo": "## Summary\nTests run on a drop of blood, great.", "usage": {"total_cost_usd": 3}}
    s = score_run(bad, EXAMPLE)
    assert s["recommendation_in_band"]["score"] == 0
    assert s["contradicted_claims_removed"]["score"] == 0
    assert s["memo_has_sections"]["score"] == 0.25
    assert s["cost_under_budget"]["score"] == 0
