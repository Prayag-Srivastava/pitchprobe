import pytest

from conftest import FakeStructured, FakeText

from pitchprobe.agents.critic import format_fact_check, run_critic
from pitchprobe.agents.debate import run_debates
from pitchprobe.agents.editor import run_editor, verification_appendix
from pitchprobe.agents.review_schemas import (
    AgentCritique, ClaimCheck, CritiqueReport, DebateVerdict, EditedReport, FactCheckReport,
)
from pitchprobe.agents._review_common import normalize_reports

FC = FactCheckReport(
    claims=[
        ClaimCheck(claim="TAM is $85B", agent="market", verdict="contradicted",
                   evidence="Statista puts it at $40B", source="https://statista.com/x"),
        ClaimCheck(claim="CEO ex-Google", agent="team", verdict="supported", evidence="LinkedIn"),
    ],
    broken_citations=["https://dead.example"],
    overall_reliability="medium",
)


def test_normalize_reports_accepts_both_layouts():
    a = normalize_reports({"market": {"x": 1}})
    b = normalize_reports([{"name": "market", "report": {"x": 1}}])
    assert a == b == {"market": {"x": 1}}


def test_needs_revision_only_major_with_request():
    c = CritiqueReport(overall_quality=4, agent_critiques=[
        AgentCritique(agent="market", severity="major", revision_request="find TAM"),
        AgentCritique(agent="risk", severity="major"),
        AgentCritique(agent="team", severity="minor", revision_request="x"),
    ])
    assert c.needs_revision == ["market"]


def test_format_fact_check():
    txt = format_fact_check(FC)
    assert "CONTRADICTED: TAM is $85B" in txt and "dead.example" in txt


def test_critic_mentions_round_on_rerun():
    llm = FakeStructured(CritiqueReport(overall_quality=7))
    run_critic("Acme", {"market": {"a": 1}}, FC, review_round=1, llm=llm)
    system = llm.calls[0][0]["content"]
    assert "round 2" in system and "CONTRADICTED" in llm.calls[0][1]["content"]


def test_debate_bear_sees_bull_argument():
    bull, bear = FakeText("Bull case"), FakeText("Bear case")
    judge = FakeStructured(DebateVerdict(winner="bear", verdict="TAM overstated", confidence="medium"))
    out = run_debates("Acme", {"market": {}}, ["Is TAM credible?", "Moat?", "third"], FC,
                      bull=bull, bear=bear, judge=judge)
    assert len(out) == 2  # capped at MAX_TOPICS
    assert "Bull case" in bear.calls[0][1]["content"]
    assert out[0].winner == "bear" and out[0].bull_argument == "Bull case"


def test_editor_appends_deterministic_appendix():
    llm = FakeStructured(EditedReport(headline="Pass", memo_markdown="## Summary\nMeh.",
                                      softened_claims=["TAM"]))
    out = run_editor("Acme", {"investment_recommendation": "weak_pass"}, "narr", FC, [], llm=llm)
    assert out.memo_markdown.startswith("## Summary")
    assert "## Sources & verification" in out.memo_markdown
    assert "❌ **contradicted** (market): TAM is $85B ([source](https://statista.com/x))" in out.memo_markdown


def test_appendix_without_fact_check():
    assert "No claims were fact-checked" in verification_appendix(None)


class FlakyJudge:
    """Raises like Groq's tool-call validation for the first ``fails`` calls, then answers."""

    def __init__(self, fails, verdict=None):
        self.fails, self.verdict, self.calls = fails, verdict, 0

    def invoke(self, messages, config=None):
        self.calls += 1
        if self.calls <= self.fails:
            raise RuntimeError("tool call validation failed: parameters for tool DebateVerdict did not "
                               "match schema: errors: [missing properties: 'winner']")
        return self.verdict


def test_debate_judge_is_retried_once():
    judge = FlakyJudge(1, DebateVerdict(winner="bull", verdict="Moat holds", confidence="high"))
    out = run_debates("Acme", {"market": {}}, ["Moat?"], FC, bull=FakeText("B"), bear=FakeText("b"), judge=judge)
    assert judge.calls == 2 and out[0].winner == "bull"


def test_debate_without_a_ruling_keeps_the_arguments():
    judge = FlakyJudge(99)
    out = run_debates("Acme", {"market": {}}, ["Moat?"], FC, bull=FakeText("Bull case"), bear=FakeText("Bear case"),
                      judge=judge)
    assert judge.calls == 2
    assert out[0].winner == "draw" and out[0].verdict.startswith("No ruling") and out[0].bull_argument == "Bull case"


def test_one_failed_topic_does_not_sink_the_others():
    class BrokenOnce(FakeText):
        def invoke(self, messages, config=None):
            if not self.calls:
                self.calls.append(messages)
                raise RuntimeError("provider error 503")
            return super().invoke(messages, config)

    errors = []
    judge = FakeStructured(DebateVerdict(winner="bear", verdict="TAM overstated", confidence="medium"))
    out = run_debates("Acme", {"market": {}}, ["TAM?", "Moat?"], FC, bull=BrokenOnce("Bull"), bear=FakeText("Bear"),
                      judge=judge, errors=errors)
    assert [o.topic for o in out] == ["Moat?"]
    assert len(errors) == 1 and "TAM?" in errors[0]


def test_debate_raises_when_every_topic_fails():
    class Broken(FakeText):
        def invoke(self, messages, config=None):
            raise RuntimeError("down")

    with pytest.raises(RuntimeError):
        run_debates("Acme", {"market": {}}, ["TAM?"], FC, bull=Broken("x"), bear=FakeText("y"),
                    judge=FakeStructured(DebateVerdict(winner="draw", verdict="v", confidence="low")))
