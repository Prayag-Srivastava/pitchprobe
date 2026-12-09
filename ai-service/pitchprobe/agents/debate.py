"""
Debate Agent
============
For each contested point the Critic raised, run a short structured debate:

    Bull (argues FOR the investment thesis on this point)
    Bear (argues AGAINST, and gets to see the bull's case)
    Judge (structured verdict: winner, ruling, confidence)

Bull and bear calls are tagged "debate" so the frontend can stream them live
(stream_mode="messages", filter on metadata tags).
"""

from __future__ import annotations

import os
from typing import Any, Optional

from pitchprobe.agents._review_common import get_review_model, reports_as_text
from pitchprobe.agents.review_schemas import DebateOutcome, DebateVerdict, FactCheckReport

# Each topic costs three LLM calls (bull, bear, judge); raise it on a paid tier.
MAX_TOPICS = int(os.getenv("PITCHPROBE_MAX_DEBATES", "2"))

BULL_PROMPT = """You are the BULL in an investment committee debate. Argue that the answer to
the question favours investing. Use ONLY evidence from the reports and fact-check below.
Concede points the fact-check contradicts. 120 words max, no lists."""

BEAR_PROMPT = """You are the BEAR in an investment committee debate. Argue that the answer to
the question counts against investing. Use ONLY evidence from the reports and fact-check
below, and rebut the bull's strongest point directly. 120 words max, no lists."""

JUDGE_PROMPT = """You are the impartial chair of the investment committee. Decide which side
argued from better evidence (not which side you prefer). Penalise any argument that relies on
claims the fact-check marked contradicted or unverifiable. Pick 'draw' when evidence is thin."""

_models: dict[str, Any] = {}


def _model(role: str):
    if role not in _models:
        m = get_review_model("judge" if role == "judge" else "debate")
        _models[role] = (
            m.with_structured_output(DebateVerdict) if role == "judge"
            else m.with_config({"tags": ["debate", f"debate-{role}"]})
        )
    return _models[role]


def debate_topic(
    topic: str,
    evidence: str,
    bull=None,
    bear=None,
    judge=None,
    config=None,
) -> DebateOutcome:
    bull = bull or _model("bull")
    bear = bear or _model("bear")
    judge = judge or _model("judge")

    q = f"QUESTION: {topic}\n\n{evidence}"
    bull_arg = bull.invoke([{"role": "system", "content": BULL_PROMPT},
                            {"role": "user", "content": q}], config=config).content
    bear_arg = bear.invoke([{"role": "system", "content": BEAR_PROMPT},
                            {"role": "user", "content": f"{q}\n\nBULL'S ARGUMENT:\n{bull_arg}"}],
                           config=config).content
    v: DebateVerdict = judge.invoke([
        {"role": "system", "content": JUDGE_PROMPT},
        {"role": "user", "content": f"{q}\n\nBULL:\n{bull_arg}\n\nBEAR:\n{bear_arg}"},
    ], config=config)
    return DebateOutcome(topic=topic, bull_argument=str(bull_arg), bear_argument=str(bear_arg),
                         winner=v.winner, verdict=v.verdict, confidence=v.confidence)


def run_debates(
    startup_name: str,
    reports: Any,
    topics: list[str],
    fact_check: Optional[FactCheckReport] = None,
    config=None,
    **models,
) -> list[DebateOutcome]:
    from pitchprobe.agents.critic import format_fact_check

    evidence = reports_as_text(startup_name, reports, max_chars=8000) + \
        "\n\n# FACT-CHECK\n" + format_fact_check(fact_check)
    return [debate_topic(t, evidence, config=config, **models) for t in topics[:MAX_TOPICS]]
