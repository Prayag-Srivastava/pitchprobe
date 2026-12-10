"""
Regressions from the first complete live run (Airbnb, gpt-oss on the Groq free tier):

* risk revision died with Groq 413 "Request too large ... TPM: Limit 8000, Requested 8094"
* fact_check ended without its structured answer ("the model returned no final answer")
* the failed revision replaced the risk report with an error string
* memo: "$137 B market projected to grow to $137 B", "Softened claims: None" while
  citations were unverified, 3 contested points but only 2 debated with no note
"""

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

import mock_groq
from pitchprobe import token_limits
from test_live_path import live_path  # noqa: F401  (fixture)


@pytest.fixture(autouse=True)
def _fresh_limits():
    token_limits.reset_learned()
    yield
    token_limits.reset_learned()
    mock_groq.Handler.reset()


# ------------------------------------------------------------------ fitting

def _history(n_tools: int, size: int):
    msgs = [SystemMessage(content="system prompt"), HumanMessage(content="Analyze risks for Airbnb.")]
    for i in range(n_tools):
        msgs.append(AIMessage(content="", tool_calls=[{"id": f"c{i}", "name": "search_web", "args": {"q": i}}]))
        msgs.append(ToolMessage(content=f"result {i} " + "x" * size, tool_call_id=f"c{i}"))
    return msgs


def test_fit_lowers_max_tokens_before_trimming():
    msgs = _history(2, 5600)  # ~3.6k tokens: fits once max_tokens is lowered
    out, kw, est = token_limits.fit_request(msgs, {}, model="openai/gpt-oss-120b", default_max_tokens=4096,
                                            limit=8000, reasoning=True)
    assert out == msgs  # nothing trimmed
    assert est + kw["max_tokens"] <= 8000 * token_limits.SAFETY
    assert kw["max_tokens"] < 4096


def test_fit_trims_oldest_tool_results_and_keeps_the_task():
    msgs = _history(6, 6000)  # ~11k tokens, far over the limit on its own
    out, kw, est = token_limits.fit_request(msgs, {}, model="openai/gpt-oss-120b", default_max_tokens=4096,
                                            limit=8000, reasoning=True)
    assert est + kw["max_tokens"] <= 8000 * token_limits.SAFETY
    assert kw["max_tokens"] >= token_limits.MIN_OUTPUT_REASONING
    assert kw["reasoning_effort"] == "low"
    assert out[1].content == "Analyze risks for Airbnb."           # task kept whole
    assert token_limits.TRIM_MARK in out[3].content                 # oldest tool result trimmed first
    assert [m.tool_call_id for m in out if isinstance(m, ToolMessage)] == [f"c{i}" for i in range(6)]


def test_learns_real_limit_and_estimate_error_from_the_413_text():
    err = Exception("Error code: 413 - Request too large for model `m` ... (TPM): Limit 6000, Requested 9000")
    assert token_limits.is_request_too_large(err)
    token_limits.learn_from_413("m", err, sent_max_tokens=4000, estimated_input=2500)
    assert token_limits.tpm_limit_for("m", 8000) == 6000
    assert token_limits.estimate_tokens([HumanMessage(content="x" * 3200)], model="m") >= 2000


# ------------------------------------------------------------------ live path (mock Groq)

def _run(graph_kw=None, thread="q"):
    from pitchprobe.graph import build_graph
    from pitchprobe.graph.runner import run_interactive

    return run_interactive(build_graph(**(graph_kw or {})), thread, "Airbnb", ask=lambda _p: "")


def test_full_run_stays_under_a_small_tpm_limit(live_path, capsys):  # noqa: F811
    # Below the 4096 reasoning floor + prompt, so every call needs fitting, and the
    # mock counts tokens more pessimistically than our estimate, so some calls get a
    # 413 first and must recover by learning from it.
    mock_groq.Handler.tpm_limit = 4500
    mock_groq.Handler.chars_per_token = 2.6
    out = _run(thread="tpm")
    printed = capsys.readouterr().out
    assert "413" not in printed and "FAILED" not in printed
    assert out["review_errors"] == []
    ok = [r for r in mock_groq.Handler.requests
          if mock_groq.Handler.input_tokens(r) + r["max_tokens"] <= 4500]
    assert len(ok) >= len(mock_groq.Handler.requests) - 10  # only first-attempt 413s went over
    assert all(not isinstance(e["report"], str) for e in out["specialist_reports"])


def test_413_falls_back_to_the_other_model(live_path):  # noqa: F811
    from pitchprobe import config
    from pitchprobe.llm import get_chat_model

    mock_groq.Handler.always_413 = {config.SMALL_MODEL}
    model = get_chat_model("specialist", model=config.SMALL_MODEL)
    assert model.invoke("hello").content
    assert [r["model"] for r in mock_groq.Handler.requests][-1] == config.BIG_MODEL


def test_fact_check_without_final_answer_is_forced_to_answer(live_path, capsys):  # noqa: F811
    mock_groq.Handler.no_final_answer = {"FactCheckReport"}
    out = _run(thread="fc-final")
    assert not any(e.startswith("fact_check") for e in out["review_errors"])
    assert out["fact_check"]["claims"]
    forced = [r for r in mock_groq.Handler.requests if isinstance(r.get("tool_choice"), dict)
              and r["tool_choice"]["function"]["name"] == "FactCheckReport"]
    assert forced


# ------------------------------------------------------------------ revisions keep the old report

def test_failed_revision_keeps_previous_report():
    from pitchprobe.agents.registry import SpecialistSpec
    from pitchprobe.agents.schemas import RiskReport
    from pitchprobe.graph.nodes import make_specialist_node

    class Boom:
        def invoke(self, _):
            raise RuntimeError("Error code: 413 - Request too large")

    node = make_specialist_node(SpecialistSpec("risk", RiskReport, lambda: Boom(), "Analyze {startup}"))
    first = node({"startup_name": "Airbnb"})
    assert isinstance(first["specialist_reports"][0]["report"], str)  # first run: error is the report
    revised = node({"startup_name": "Airbnb", "revision_feedback": {"risk": "add sources"}})
    assert "specialist_reports" not in revised
    assert revised["review_errors"][0].startswith("risk: revision failed, kept the previous report")


# ------------------------------------------------------------------ memo quality

def test_memo_lint_and_cleanup():
    from pitchprobe.agents.editor import clean_memo, memo_issues, review_edits_section
    from pitchprobe.agents.review_schemas import EditedReport, FactCheckReport

    bad = "Airbnb operates in a $137 B global market projected to grow to $137 B by 2032."
    assert memo_issues(bad) and not memo_issues("A $50B market projected to grow to $80B by 2030.")
    memo = clean_memo("# Summary\ntext\n\n# Softened claims\n- None – all claims are supported.\n\n# Next steps\nx")
    assert "Softened" not in memo and memo.startswith("## Summary") and "## Next steps" in memo

    fc = FactCheckReport(claims=[], overall_reliability="high", broken_citations=["deck p5", "https://a.b"])
    edited = EditedReport(headline="h", memo_markdown="m", softened_claims=[], consistency_fixes=[])
    section = review_edits_section(edited, fc)
    assert "did not hedge" in section and "2 claim(s) or citation(s) could not be verified" in section


def test_editor_fixes_same_figure_growth():
    from pitchprobe.agents.editor import run_editor
    from pitchprobe.agents.review_schemas import EditedReport

    replies = iter([
        EditedReport(headline="h", memo_markdown="# Summary\nA $137 B market projected to grow to $137 B by 2032.",
                     softened_claims=[], consistency_fixes=[]),
        EditedReport(headline="h", memo_markdown="## Summary\nA market projected to reach $137.4B by 2032.",
                     softened_claims=[], consistency_fixes=[]),
    ])

    class LLM:
        def invoke(self, _msgs, config=None):
            return next(replies)

    out = run_editor("Airbnb", {"x": 1}, "", None, [], llm=LLM())
    assert "grow to $137 B" not in out.memo_markdown and "$137.4B by 2032" in out.memo_markdown


def test_debate_reports_skipped_topics(monkeypatch, full_review):
    from pitchprobe.agents import debate as debate_mod
    from pitchprobe.graph import review

    events = []
    monkeypatch.setattr(review, "_emit", events.append)
    monkeypatch.setattr(debate_mod, "run_debates", lambda *a, **k: [])
    crit = {"overall_quality": 5, "agent_critiques": [], "contested_points": ["a", "b", "c"]}
    review.make_debate_node()({"startup_name": "X", "critique": crit})
    started = events[0]
    assert started["topics"] == ["a", "b"][:debate_mod.MAX_TOPICS] and started["skipped"] == ["c"]
