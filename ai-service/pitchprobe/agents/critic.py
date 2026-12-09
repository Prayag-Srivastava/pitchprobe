"""
Critic Agent
============
Reviews the specialist reports together with the fact-check results and decides:
  * which reports are weak enough to be sent back for a revision (with a
    specific instruction for the re-run), and
  * which investment questions are genuinely contested, so the Debate agent
    should argue them out.

A single structured-output call; no tools needed.
"""

from __future__ import annotations

from typing import Any, Optional

from pitchprobe.agents._review_common import get_review_model, reports_as_text
from pitchprobe.agents.review_schemas import CritiqueReport, FactCheckReport

SYSTEM_PROMPT = """You are the Critic Agent, a skeptical senior associate at a VC firm.
You review specialist reports (market, risk, team) and the fact-checker's findings.

For EACH specialist report:
- List concrete issues: unsupported or contradicted claims, vague statements, missing numbers,
  internal contradictions, low-quality or missing sources.
- List missing coverage: important questions for this startup that were not answered.
- severity: minor (cosmetic), moderate (synthesis can proceed with caveats),
  major (the report is not fit for an investment decision as is).
- For MAJOR only, write revision_request: a precise instruction for the re-run, e.g.
  "Find a sourced TAM figure; the $50B claim was contradicted by Statista".

Then list up to 3 contested_points: investment questions where reasonable analysts would
disagree given this evidence. Phrase each as a yes/no question. Leave empty if none.

overall_quality: 1-10 for the reports as a basis for a decision. Be calibrated, not harsh
for its own sake: mark major only when the report would mislead an investor."""

_llm = None


def get_critic_llm():
    global _llm
    if _llm is None:
        _llm = get_review_model("critic").with_structured_output(CritiqueReport)
    return _llm


def format_fact_check(fc: Optional[FactCheckReport]) -> str:
    if fc is None:
        return "No fact-check available."
    lines = [f"Overall reliability: {fc.overall_reliability}", f"Verdict counts: {fc.counts()}"]
    for c in fc.claims:
        lines.append(f"- [{c.agent}] {c.verdict.upper()}: {c.claim} | evidence: {c.evidence}")
    if fc.broken_citations:
        lines.append("Broken citations: " + "; ".join(fc.broken_citations))
    if fc.numeric_issues:
        lines.append("Numeric issues: " + "; ".join(fc.numeric_issues))
    return "\n".join(lines)


def run_critic(
    startup_name: str,
    reports: Any,
    fact_check: Optional[FactCheckReport],
    review_round: int = 0,
    llm=None,
    config=None,
) -> CritiqueReport:
    llm = llm or get_critic_llm()
    note = (
        "" if review_round == 0 else
        f"\nThis is review round {review_round + 1}: the reports were already revised once. "
        "Only mark major if a serious problem remains."
    )
    return llm.invoke(
        [
            {"role": "system", "content": SYSTEM_PROMPT + note},
            {"role": "user", "content": (
                reports_as_text(startup_name, reports)
                + "\n\n# FACT-CHECK FINDINGS\n" + format_fact_check(fact_check)
            )},
        ],
        config=config,
    )
