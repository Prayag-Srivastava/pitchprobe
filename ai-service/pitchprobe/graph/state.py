"""
Graph state.

``specialist_reports`` is a list of ``{"name": <agent key>, "report": <model or error str>}``.
Its reducer merges by agent name instead of appending, and ``validate`` clears
it at the start of every run. Before this, the reducer was ``operator.add``, so
running a second analysis on the same thread_id stacked the new reports on top
of the old ones and the synthesizer saw both.
"""

from __future__ import annotations

from typing import Annotated, Any, Optional, TypedDict, Union

from pitchprobe.agents.schemas import FinalInvestmentReport

CLEAR_REPORTS = "__clear__"

ReportEntry = dict  # {"name": str, "report": BaseModel | str}


def merge_reports(
    existing: Optional[list[ReportEntry]],
    update: Union[list[ReportEntry], ReportEntry, str, None],
) -> list[ReportEntry]:
    """Reducer: CLEAR_REPORTS empties the list; otherwise later entries replace same-name ones."""
    if update == CLEAR_REPORTS:
        return []
    if update is None:
        return list(existing or [])
    if isinstance(update, dict):
        update = [update]
    merged = {entry["name"]: entry for entry in (existing or [])}
    for entry in update:
        merged[entry["name"]] = entry
    return list(merged.values())


def merge_errors(existing: Optional[list[str]], update: Optional[list[str]]) -> list[str]:
    """Reducer for review_errors: None clears (validate does this), lists append."""
    if update is None:
        return []
    return [*(existing or []), *update]


class PitchProbeState(TypedDict, total=False):
    startup_name: str
    is_valid: bool
    validation_message: str
    specialists_to_run: list[str]
    supervisor_reasoning: str
    specialist_reports: Annotated[list[ReportEntry], merge_reports]
    # Human-in-the-loop (set by approval_gate)
    review_action: Optional[str]  # approve | instructions | edit | reject
    synthesis_custom_instructions: Optional[str]
    review_edits: Optional[dict[str, dict[str, Any]]]
    # Review loop (Fact-Check -> Critic -> Debate; see graph/review.py). Plain dicts.
    fact_check: Optional[dict]
    critique: Optional[dict]
    review_round: int
    revision_feedback: dict[str, str]
    revision_context: dict[str, str]   # {specialist: previous report + critic notes} for a re-run
    debates: list[dict]
    review_errors: Annotated[list[str], merge_errors]
    # Output
    final_report: Optional[FinalInvestmentReport]
    final_summary: str
    narrative: str
    edited_report: Optional[dict]   # Editor output
    final_memo: str                 # publishable Markdown memo
