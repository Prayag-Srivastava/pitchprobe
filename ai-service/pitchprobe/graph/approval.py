"""
Human-in-the-loop approval gate (Part 8).

After the specialists finish, the graph pauses with ``interrupt()`` and shows
the reviewer every report. The reviewer resumes with ``Command(resume=...)``:

String shortcuts (handy in a CLI):
    "" / "y" / "yes" / "approve"     approve, default synthesis
    "n" / "no" / "reject"            stop here, no synthesis
    any other text                   custom synthesis instructions

Or a dict (what an API / UI sends):
    {"action": "approve"}
    {"action": "instructions", "instructions": "focus on unit economics"}
    {"action": "edit",
     "edits": {"market": {"market_size_usd": "$12B"},
               "risk": {"overall_severity": "high"}},
     "instructions": "optional, applied too"}
    {"action": "reject", "reason": "optional"}

Edit-before-execute: edited fields are validated against the report's schema.
An invalid edit (unknown agent, unknown field, wrong type) does not crash the
run. The gate interrupts again with an ``error`` explaining what was wrong,
so the reviewer can correct it (multi-turn feedback).
"""

from __future__ import annotations

from typing import Any

from langgraph.graph import END
from langgraph.types import interrupt
from pydantic import BaseModel

from pitchprobe.graph.formatting import summarize_report
from pitchprobe.graph.review import review_summary
from pitchprobe.graph.state import PitchProbeState

APPROVE_WORDS = {"", "y", "yes", "approve", "approved", "ok"}
REJECT_WORDS = {"n", "no", "reject", "rejected", "stop", "abort"}
ACTIONS = {"approve", "instructions", "edit", "reject"}


def parse_review(response: Any) -> dict:
    """Normalise a resume value into {action, instructions, edits, reason}."""
    if response is None:
        response = ""
    if isinstance(response, str):
        text = response.strip()
        if text.lower() in APPROVE_WORDS:
            return {"action": "approve", "instructions": None, "edits": {}, "reason": None}
        if text.lower() in REJECT_WORDS:
            return {"action": "reject", "instructions": None, "edits": {}, "reason": None}
        return {"action": "instructions", "instructions": text, "edits": {}, "reason": None}
    if isinstance(response, dict):
        action = str(response.get("action", "approve")).lower()
        if action not in ACTIONS:
            raise ValueError(f"Unknown action {action!r}. Use one of: {', '.join(sorted(ACTIONS))}.")
        instructions = (response.get("instructions") or "").strip() or None
        edits = response.get("edits") or {}
        if not isinstance(edits, dict):
            raise ValueError("'edits' must be an object of {agent: {field: value}}.")
        if action == "instructions" and not instructions:
            raise ValueError("action 'instructions' needs a non-empty 'instructions' string.")
        if action == "edit" and not edits:
            raise ValueError("action 'edit' needs a non-empty 'edits' object.")
        return {"action": action, "instructions": instructions, "edits": edits,
                "reason": response.get("reason")}
    raise ValueError(f"Unsupported resume value of type {type(response).__name__}.")


def apply_edits(reports: list[dict], edits: dict[str, dict[str, Any]]) -> list[dict]:
    """Return edited report entries. Raises ValueError (incl. pydantic ValidationError) if invalid."""
    by_name = {entry["name"]: entry for entry in reports}
    edited = []
    for agent, fields in edits.items():
        if agent not in by_name:
            raise ValueError(f"No report from agent {agent!r}. Available: {', '.join(by_name) or 'none'}.")
        if not isinstance(fields, dict) or not fields:
            raise ValueError(f"Edits for {agent!r} must be a non-empty object of field: value.")
        report = by_name[agent]["report"]
        if not isinstance(report, BaseModel):
            raise ValueError(f"The {agent!r} report failed to generate and cannot be edited.")
        schema = type(report)
        unknown = set(fields) - set(schema.model_fields)
        if unknown:
            raise ValueError(
                f"Unknown field(s) for {agent!r}: {', '.join(sorted(unknown))}. "
                f"Valid fields: {', '.join(schema.model_fields)}."
            )
        edited.append({"name": agent, "report": schema.model_validate({**report.model_dump(), **fields})})
    return edited


def _payload(state: PitchProbeState, error: str | None) -> dict:
    reports = state.get("specialist_reports") or []
    return {
        "type": "approval_request",
        "question": (
            "The specialist agents have completed their analysis. Approve default "
            "synthesis, give custom instructions, edit a report, or reject."
        ),
        "startup_name": state.get("startup_name"),
        "specialist_summaries": [summarize_report(e) for e in reports],
        "reports": {
            e["name"]: (e["report"].model_dump(mode="json") if isinstance(e["report"], BaseModel) else str(e["report"]))
            for e in reports
        },
        "review": review_summary(state),
        "options": (
            "Reply 'y' / 'yes' / '' to approve, 'reject' to stop, or any other text to use it as "
            "synthesis instructions. API clients may send {action, instructions, edits}."
        ),
        "error": error,
    }


def approval_gate(state: PitchProbeState) -> dict:
    reports = state.get("specialist_reports") or []
    error = None
    while True:
        response = interrupt(_payload(state, error))
        try:
            review = parse_review(response)
            edited = apply_edits(reports, review["edits"]) if review["edits"] else []
            break
        except ValueError as e:
            error = str(e)

    update: dict = {
        "review_action": review["action"],
        "synthesis_custom_instructions": review["instructions"],
        "review_edits": review["edits"] or None,
    }
    if edited:
        update["specialist_reports"] = edited
    if review["action"] == "reject":
        reason = f" Reason: {review['reason']}" if review.get("reason") else ""
        update["final_summary"] = f"Analysis rejected by the reviewer at the approval gate.{reason}"
    return update


def route_after_approval(state: PitchProbeState) -> str:
    return END if state.get("review_action") == "reject" else "synthesizer"
