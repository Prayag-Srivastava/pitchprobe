"""
Review loop nodes (Fact-Check -> Critic -> [revise | Debate] -> ... -> Editor)
=============================================================================

    specialists ──► fact_check ──► critic ──┬─► (major issues, round < max) ──► specialists (revise)
                                            ├─► debate (contested points) ──► approval_gate
                                            └─► approval_gate
    approval_gate ──► synthesizer (Writer) ──► editor ──► END

State keys written here (all plain dicts so any checkpointer serde handles them):
    fact_check: dict          FactCheckReport.model_dump()
    critique: dict            CritiqueReport.model_dump()
    review_round: int         how many revision rounds have run
    revision_feedback: dict   {specialist: instruction} for the next re-run; {} when none
    debates: list[dict]       DebateOutcome.model_dump() per contested topic
    edited_report: dict       EditedReport.model_dump()
    final_memo: str           the publishable Markdown memo

Every node is fail-soft: an exception in a review agent degrades the review
(and is recorded in review_errors) instead of killing a paid-for analysis.
"""

from __future__ import annotations

import os
from typing import Any, Callable, Optional

from langgraph.types import Send

from pitchprobe.agents.review_schemas import (
    CritiqueReport,
    DebateOutcome,
    EditedReport,
    FactCheckReport,
)

MAX_REVIEW_ROUNDS = int(os.getenv("PITCHPROBE_MAX_REVIEW_ROUNDS", "1"))
SPECIALIST_NODE = "{}_specialist"
PREVIOUS_REPORT_CHARS = 3500


def economy() -> bool:
    """ECONOMY_MODE (pitchprobe/config.py), read at call time so tests can flip it."""
    from pitchprobe import config

    return config.ECONOMY_MODE


def _skip(agent: str, reason: str) -> None:
    _emit({"event": "review_skipped", "agent": agent, "reason": reason})


def _emit(event: dict) -> None:
    try:
        from pitchprobe.tools.events import emit  # type: ignore

        emit(event)
        return
    except ImportError:
        pass
    try:
        from langgraph.config import get_stream_writer

        get_stream_writer()(event)
    except Exception:
        pass


def _load(model_cls, value):
    if value is None or isinstance(value, model_cls):
        return value
    return model_cls.model_validate(value)


def _reports(state) -> Any:
    return state.get("specialist_reports") or {}


# ------------------------------------------------------------------ fact_check

def make_fact_check_node(agent_factory: Optional[Callable[[], Any]] = None):
    agent_holder: dict[str, Any] = {}

    def fact_check(state: dict) -> dict:
        from pitchprobe.agents.fact_check import create_fact_check_agent, run_fact_check

        from pitchprobe.agents._review_common import successful_reports

        if economy() and (state.get("review_round") or 0) >= 1 and state.get("fact_check"):
            # Economy mode: the revised reports keep the first fact-check instead of a
            # second full verification pass (the most token-hungry agent in the loop).
            _skip("fact_check", "economy mode: revised reports keep the first fact-check")
            return {}
        _emit({"event": "review_started", "agent": "fact_check", "round": state.get("review_round", 0)})
        if not successful_reports(_reports(state)):
            # Nothing to verify; don't spend LLM calls on error strings.
            report = FactCheckReport(claims=[], overall_reliability="low",
                                     numeric_issues=["skipped: no specialist produced a report"])
            _emit({"event": "review_complete", "agent": "fact_check", "counts": report.counts(),
                   "reliability": report.overall_reliability})
            return {"fact_check": report.model_dump(),
                    "review_errors": ["fact_check: skipped, every specialist failed (see their errors above)"]}
        try:
            if "agent" not in agent_holder:
                agent_holder["agent"] = (agent_factory or create_fact_check_agent)()
            report = run_fact_check(agent_holder["agent"], state["startup_name"], _reports(state))
            errors = []
        except Exception as e:  # fail-soft
            report = FactCheckReport(claims=[], overall_reliability="low",
                                     numeric_issues=[f"fact-check failed: {type(e).__name__}"])
            errors = [f"fact_check (round {(state.get('review_round') or 0) + 1}): {type(e).__name__}: {e}"]
        _emit({"event": "review_complete", "agent": "fact_check", "counts": report.counts(),
               "reliability": report.overall_reliability})
        out = {"fact_check": report.model_dump()}
        if errors:
            out["review_errors"] = errors
        return out

    return fact_check


# ------------------------------------------------------------------ critic

def make_critic_node(llm=None, max_rounds: int | None = None):
    max_rounds = MAX_REVIEW_ROUNDS if max_rounds is None else max_rounds

    def critic(state: dict) -> dict:
        from pitchprobe.agents.critic import run_critic

        from pitchprobe.agents._review_common import successful_reports

        rnd = state.get("review_round", 0) or 0
        if economy() and rnd >= 1 and state.get("critique"):
            # Economy mode: one revision round, and no second critique of the revision.
            _skip("critic", "economy mode: one revision round, no second review")
            return {"revision_feedback": {}}
        fc = _load(FactCheckReport, state.get("fact_check"))
        if not successful_reports(_reports(state)):
            crit = CritiqueReport(overall_quality=1, agent_critiques=[], contested_points=[])
            _emit({"event": "review_complete", "agent": "critic", "quality": 1, "revise": [], "contested": []})
            return {"critique": crit.model_dump(), "revision_feedback": {}, "review_round": rnd,
                    "review_errors": ["critic: skipped, every specialist failed"]}
        try:
            crit = run_critic(state["startup_name"], _reports(state), fc, review_round=rnd, llm=llm)
            errors = []
        except Exception as e:
            crit = CritiqueReport(overall_quality=5, agent_critiques=[], contested_points=[])
            errors = [f"critic (round {rnd + 1}): {type(e).__name__}: {e}"]

        from pitchprobe.agents._review_common import normalize_reports

        available = set(normalize_reports(_reports(state)))
        feedback: dict[str, str] = {}
        rounds = min(max_rounds, 1) if economy() else max_rounds
        if rnd < rounds:
            for c in crit.agent_critiques:
                if c.agent in crit.needs_revision and c.agent in available:
                    feedback[c.agent] = c.revision_request or ""

        _emit({"event": "review_complete", "agent": "critic", "quality": crit.overall_quality,
               "revise": sorted(feedback), "contested": crit.contested_points})
        out = {
            "critique": crit.model_dump(),
            "revision_feedback": feedback,
            "review_round": rnd + 1 if feedback else rnd,
        }
        if errors:
            out["review_errors"] = errors
        return out

    return critic


def make_route_after_critic(next_node: str = "approval_gate"):
    """critic -> specialists (revise) | debate | next_node."""

    def route_after_critic(state: dict):
        feedback = state.get("revision_feedback") or {}
        if feedback:
            return [
                Send(SPECIALIST_NODE.format(name), {
                    "startup_name": state["startup_name"],
                    "revision_feedback": feedback,
                    "revision_context": {name: revision_context(state, name)},
                })
                for name in feedback
            ]
        crit = _load(CritiqueReport, state.get("critique"))
        if crit and crit.contested_points and debate_needed(crit):
            return "debate"
        return next_node

    return route_after_critic


route_after_critic = make_route_after_critic()


def review_summary(state: dict) -> dict:
    """Compact, JSON-safe view of the review for the approval gate / API."""
    fc = _load(FactCheckReport, state.get("fact_check"))
    crit = _load(CritiqueReport, state.get("critique"))
    return {
        "fact_check": None if fc is None else {
            "reliability": fc.overall_reliability, "counts": fc.counts(),
            "flagged": [f"[{c.agent}] {c.verdict}: {c.claim}" for c in fc.claims
                        if c.verdict in ("contradicted", "unsupported")],
        },
        "critic": None if crit is None else {
            "quality": crit.overall_quality,
            "issues": {c.agent: c.issues[:3] for c in crit.agent_critiques if c.issues},
        },
        "review_rounds": state.get("review_round", 0),
        "debates": [
            {"topic": d["topic"], "winner": d["winner"], "verdict": d["verdict"]}
            for d in (state.get("debates") or [])
        ],
        "errors": state.get("review_errors") or [],
    }


def debate_needed(crit: CritiqueReport) -> bool:
    """Full mode: debate any contested point. Economy mode: only when the review is not clear-cut."""
    if not economy():
        return True
    from pitchprobe import config

    return crit.overall_quality < config.ECONOMY_DEBATE_BELOW


def revision_context(state: dict, specialist: str) -> str:
    """
    What a re-run needs and nothing more: its own last report and the critic's notes
    on it. The re-run starts a fresh conversation, so the earlier search results and
    the other agents' reports are not sent again.
    """
    import json

    from pitchprobe.agents._review_common import normalize_reports

    prev = normalize_reports(_reports(state)).get(specialist)
    body = prev if isinstance(prev, str) else json.dumps(prev, separators=(",", ":"), default=str)
    if body and len(body) > PREVIOUS_REPORT_CHARS:
        body = body[:PREVIOUS_REPORT_CHARS] + " ...[truncated]"
    crit = _load(CritiqueReport, state.get("critique"))
    notes = []
    for c in (crit.agent_critiques if crit else []):
        if c.agent == specialist:
            notes = [*c.issues[:5], *(f"missing: {m}" for m in c.missing_coverage[:3])]
    parts = []
    if body:
        parts.append("YOUR PREVIOUS REPORT (keep what is right, fix what the reviewers flagged):\n" + body)
    if notes:
        parts.append("CRITIC'S NOTES:\n" + "\n".join(f"- {n}" for n in notes))
    return "\n\n".join(parts)


def revision_prompt_suffix(state: dict, specialist: str) -> str:
    """Text a specialist node appends to its task when the Critic sent it back."""
    fb = (state.get("revision_feedback") or {}).get(specialist)
    if not fb:
        return ""
    context = (state.get("revision_context") or {}).get(specialist) or ""
    return (
        "\n\nREVISION REQUEST from the review committee. Your previous report had a major "
        f"problem. Fix this specifically: {fb}\n"
        "Only search for the evidence this fix needs (at most 2 new searches), then return "
        "the full corrected report."
        + (f"\n\n{context}" if context else "")
    )


# ------------------------------------------------------------------ debate

def make_debate_node(**models):
    def debate(state: dict) -> dict:
        from pitchprobe.agents.debate import MAX_TOPICS, run_debates

        crit = _load(CritiqueReport, state.get("critique"))
        contested = crit.contested_points if crit else []
        if not contested:
            return {"debates": []}
        limit = min(MAX_TOPICS, 1) if economy() else MAX_TOPICS
        topics, skipped = contested[:limit], contested[limit:]
        _emit({"event": "debate_started", "agent": "debate", "topics": topics, "skipped": skipped})
        errors: list[str] = []
        try:
            outcomes = run_debates(state["startup_name"], _reports(state), topics,
                                   _load(FactCheckReport, state.get("fact_check")), errors=errors, **models)
        except Exception as e:
            outcomes, errors = [], [f"debate: {type(e).__name__}: {e}"]
        for o in outcomes:
            _emit({"event": "debate_verdict", "agent": "debate", "topic": o.topic, "winner": o.winner,
                   "verdict": o.verdict})
        out = {"debates": [o.model_dump() for o in outcomes]}
        if errors:
            out["review_errors"] = errors
        return out

    return debate


# ------------------------------------------------------------------ synthesizer helper

def review_context_for_synthesizer(state: dict) -> str:
    """Extra prompt text so the Writer (synthesizer) sees the review results."""
    from pitchprobe.agents.critic import format_fact_check

    parts = []
    fc = _load(FactCheckReport, state.get("fact_check"))
    if fc is not None:
        parts.append("## FACT-CHECK\n" + format_fact_check(fc))
    crit = _load(CritiqueReport, state.get("critique"))
    if crit is not None:
        lines = [f"Overall quality: {crit.overall_quality}/10"]
        for c in crit.agent_critiques:
            if c.issues:
                lines.append(f"- {c.agent} ({c.severity}): " + "; ".join(c.issues[:3]))
        parts.append("## CRITIC REVIEW\n" + "\n".join(lines))
    debates = [_load(DebateOutcome, d) for d in state.get("debates") or []]
    if debates:
        parts.append("## DEBATE OUTCOMES\n" + "\n".join(
            f"- {d.topic}: {d.winner} won ({d.confidence}). {d.verdict}" for d in debates))
    if not parts:
        return ""
    return (
        "\n\n# REVIEW COMMITTEE FINDINGS\nTreat contradicted claims as false and unverifiable "
        "claims as uncertain. Let debate rulings inform your recommendation.\n\n"
        + "\n\n".join(parts)
    )


# ------------------------------------------------------------------ editor

def make_editor_node(llm=None):
    def editor(state: dict) -> dict:
        from pitchprobe.agents.editor import run_editor, verification_appendix

        fc = _load(FactCheckReport, state.get("fact_check"))
        debates = [_load(DebateOutcome, d) for d in state.get("debates") or []]
        narrative = state.get("narrative") or state.get("final_summary") or ""
        final_report = state.get("final_report")
        if final_report is None:
            return {"final_memo": narrative or "No report was produced."}
        try:
            edited = run_editor(state["startup_name"], final_report, narrative, fc, debates, llm=llm)
        except Exception as e:
            fallback = (narrative or str(final_report)) + verification_appendix(fc)
            return {"final_memo": fallback, "review_errors": [f"editor: {type(e).__name__}: {e}"]}
        _emit({"event": "editor_complete", "agent": "editor", "softened": len(edited.softened_claims),
               "fixes": len(edited.consistency_fixes)})
        memo = f"# {state['startup_name']}: {edited.headline}\n\n{edited.memo_markdown}"
        return {"edited_report": edited.model_dump(), "final_memo": memo}

    return editor


def add_review_loop(builder, specialist_names: list[str], *, next_node: str = "approval_gate",
                    fact_check=None, critic=None, debate=None, editor=None,
                    retry_policy=None) -> None:
    """
    Wire the review nodes into a StateGraph builder that already has the
    specialist nodes (named '<key>_specialist'), `next_node` (normally
    'approval_gate', or 'synthesizer' without HITL) and 'synthesizer'. The caller
    must NOT add specialist -> next_node or synthesizer -> END edges.
    """
    from langgraph.graph import END

    kw = {"retry_policy": retry_policy} if retry_policy else {}
    builder.add_node("fact_check", fact_check or make_fact_check_node(), **kw)
    builder.add_node("critic", critic or make_critic_node(), **kw)
    builder.add_node("debate", debate or make_debate_node(), **kw)
    builder.add_node("editor", editor or make_editor_node(), **kw)

    for name in specialist_names:
        builder.add_edge(SPECIALIST_NODE.format(name), "fact_check")
    builder.add_edge("fact_check", "critic")
    builder.add_conditional_edges(
        "critic", make_route_after_critic(next_node),
        [SPECIALIST_NODE.format(n) for n in specialist_names] + ["debate", next_node],
    )
    builder.add_edge("debate", next_node)
    builder.add_edge("synthesizer", "editor")
    builder.add_edge("editor", END)
