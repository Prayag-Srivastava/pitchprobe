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

import logging
import os
from typing import Any, Optional

from pitchprobe.agents._review_common import get_review_model, reports_as_text
from pitchprobe.agents.review_schemas import DebateOutcome, DebateVerdict, FactCheckReport

log = logging.getLogger("pitchprobe.debate")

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
        if role == "judge":
            # The verdict is a tool call, not text worth streaming. Without streaming, a
            # malformed call ("tool call validation failed") fails before any output and
            # the model's provider fallback can answer instead.
            if "disable_streaming" in getattr(type(m), "model_fields", {}):
                m = m.model_copy(update={"disable_streaming": True})
            _models[role] = m.with_structured_output(DebateVerdict)
        else:
            _models[role] = m.with_config({"tags": ["debate", f"debate-{role}"]})
    return _models[role]


JUDGE_ATTEMPTS = 2
NO_RULING = "No ruling: the judge could not return a valid verdict, so both arguments stand for the reader to weigh."


def _judge(judge, messages, config) -> Optional[DebateVerdict]:
    """The judge's verdict, retried once; None when every attempt failed (e.g. a malformed tool call)."""
    for attempt in range(JUDGE_ATTEMPTS):
        try:
            v = judge.invoke(messages, config=config)
            if isinstance(v, dict):
                v = DebateVerdict.model_validate(v)
            if isinstance(v, DebateVerdict):
                return v
        except Exception as e:
            log.warning("Judge attempt %d/%d failed: %s: %s", attempt + 1, JUDGE_ATTEMPTS, type(e).__name__, e)
    return None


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
    v = _judge(judge, [
        {"role": "system", "content": JUDGE_PROMPT},
        {"role": "user", "content": f"{q}\n\nBULL:\n{bull_arg}\n\nBEAR:\n{bear_arg}"},
    ], config)
    if v is None:  # keep the arguments; a missing ruling is not worth losing the debate over
        v = DebateVerdict(winner="draw", verdict=NO_RULING, confidence="low")
    return DebateOutcome(topic=topic, bull_argument=str(bull_arg), bear_argument=str(bear_arg),
                         winner=v.winner, verdict=v.verdict, confidence=v.confidence)


def run_debates(
    startup_name: str,
    reports: Any,
    topics: list[str],
    fact_check: Optional[FactCheckReport] = None,
    config=None,
    errors: Optional[list[str]] = None,
    **models,
) -> list[DebateOutcome]:
    """
    Debate each topic. A topic that fails (bull or bear call) is skipped and noted in
    ``errors`` so the other debates still count; if every topic fails, the last error is raised.
    """
    from pitchprobe.agents.critic import format_fact_check

    evidence = reports_as_text(startup_name, reports, max_chars=8000) + \
        "\n\n# FACT-CHECK\n" + format_fact_check(fact_check)
    outcomes: list[DebateOutcome] = []
    last: Optional[Exception] = None
    for t in topics[:MAX_TOPICS]:
        try:
            outcomes.append(debate_topic(t, evidence, config=config, **models))
        except Exception as e:
            last = e
            log.warning("Debate on %r failed: %s: %s", t, type(e).__name__, e)
            if errors is not None:
                errors.append(f"debate ({t[:60]}): {type(e).__name__}: {e}")
    if last is not None and not outcomes:
        raise last
    return outcomes
