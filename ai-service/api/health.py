"""
Decide whether a finished run actually produced a usable analysis.

Agents and review nodes degrade instead of raising (a failed specialist leaves an error
string in specialist_reports, review nodes append to review_errors), so a graph that
reaches END is not the same as a successful analysis. This module turns the final state
into an outcome the UI can show honestly.

outcome:
  ok        every specialist produced a report and synthesis worked
  degraded  a memo exists but some agents/review steps failed (evidence is missing)
  failed    no specialist produced a report, or synthesis itself failed
  rejected  the reviewer rejected the analysis at the approval gate
"""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel

_RATE_LIMIT = re.compile(
    r"rate[ _-]?limit|RateLimitError|\b429\b|\b413\b|too many requests|tokens per (minute|day)|\bTP[MD]\b|\bRP[MD]\b|quota",
    re.IGNORECASE,
)


def _is_failed_report(report: Any) -> bool:
    if report is None:
        return True
    if isinstance(report, (BaseModel, dict)):
        return False
    return True  # error strings like "[market agent error: ...]"


def _clean(text: str, limit: int = 400) -> str:
    return str(text).strip().strip("[]")[:limit]


def assess_run(values: dict) -> dict:
    reports = values.get("specialist_reports") or []
    failed = [(e.get("name", "?"), _clean(e.get("report"))) for e in reports if _is_failed_report(e.get("report"))]
    succeeded = [e.get("name", "?") for e in reports if not _is_failed_report(e.get("report"))]
    review_errors = [_clean(e) for e in (values.get("review_errors") or [])]

    summary = values.get("final_summary") or ""
    synthesis_failed = values.get("final_report") is None or str(summary).startswith("[Synthesis failed")
    errors = [f"{name}: {msg}" for name, msg in failed] + review_errors
    if synthesis_failed and summary.startswith("[Synthesis failed"):
        errors.append(_clean(summary))
    rate_limited = any(_RATE_LIMIT.search(e) for e in errors)

    if values.get("review_action") == "reject":
        outcome, reason = "rejected", _clean(summary) or "Rejected at the approval gate."
    elif reports and not succeeded:
        outcome, reason = "failed", "Every specialist agent failed, so there is no evidence to base a memo on."
    elif not reports:
        outcome, reason = "failed", "No specialist agent ran."
    elif synthesis_failed:
        outcome, reason = "failed", "The specialists finished but the final memo could not be written."
    elif failed or review_errors:
        names = ", ".join(n for n, _ in failed)
        outcome = "degraded"
        reason = (f"Some agents failed ({names}); the memo is missing their evidence."
                  if failed else "Some review steps failed; the memo was written without them.")
    else:
        outcome, reason = "ok", ""

    if rate_limited and outcome in ("failed", "degraded"):
        reason += " The LLM provider's rate limit was hit: wait a minute (or raise your plan's limits) and run it again."

    return {
        "outcome": outcome,
        "reason": reason.strip(),
        "failed_agents": [n for n, _ in failed],
        "succeeded_agents": succeeded,
        "errors": errors[:20],
        "rate_limited": rate_limited,
    }
