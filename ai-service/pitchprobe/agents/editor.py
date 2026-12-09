"""
Editor Agent
============
Last step. Takes the Writer's (synthesizer's) FinalInvestmentReport + narrative
and turns it into a publishable memo:
  * removes or hedges claims the fact-check contradicted or could not verify,
  * fixes internal inconsistencies (e.g. 'strong_invest' with five red flags),
  * folds in debate outcomes,
  * one consistent voice, Markdown.

The 'Sources & verification' appendix is built deterministically from the
fact-check, not by the LLM, so the memo can never cite a source nobody checked.
"""

from __future__ import annotations

import json
from typing import Any, Optional

from pitchprobe.agents._review_common import get_review_model, report_to_dict
from pitchprobe.agents.review_schemas import DebateOutcome, EditedReport, FactCheckReport

SYSTEM_PROMPT = """You are the Editor of an investment memo at a VC firm.
You receive a draft recommendation, the fact-check results and debate outcomes.

Rules:
1. Every claim the fact-check marked CONTRADICTED must be removed or corrected.
   Claims marked UNVERIFIABLE or UNSUPPORTED must be hedged ("the company claims...").
   List each such change in softened_claims.
2. Make the memo internally consistent: the recommendation must match the strengths,
   concerns and red flags. If it does not, adjust the wording (not the facts) and record
   the fix in consistency_fixes. Do not upgrade a recommendation.
3. Include a "Debate outcomes" section summarising each ruling in one or two sentences.
4. Markdown sections, in order: ## Summary, ## Recommendation, ## Strengths, ## Concerns,
   ## Debate outcomes, ## Next steps. Under 700 words. Plain, direct prose.
5. Do NOT add a sources section; it is appended automatically. Do not invent facts."""

_llm = None


def get_editor_llm():
    global _llm
    if _llm is None:
        _llm = get_review_model("editor").with_structured_output(EditedReport)
    return _llm


def verification_appendix(fact_check: Optional[FactCheckReport]) -> str:
    if fact_check is None or not fact_check.claims:
        return "\n\n## Sources & verification\n_No claims were fact-checked for this report._"
    icon = {"supported": "✅", "contradicted": "❌", "unsupported": "⚠️", "unverifiable": "❔"}
    lines = ["", "", "## Sources & verification",
             f"Overall reliability: **{fact_check.overall_reliability}**", ""]
    for c in fact_check.claims:
        src = f" ([source]({c.source}))" if c.source and c.source.startswith("http") else (
            f" ({c.source})" if c.source else "")
        lines.append(f"- {icon[c.verdict]} **{c.verdict}** ({c.agent}): {c.claim}{src}")
    if fact_check.broken_citations:
        lines += ["", "Citations that could not be verified: " + ", ".join(fact_check.broken_citations)]
    return "\n".join(lines)


def run_editor(
    startup_name: str,
    final_report: Any,
    narrative: str,
    fact_check: Optional[FactCheckReport],
    debates: list[DebateOutcome],
    llm=None,
    config=None,
) -> EditedReport:
    from pitchprobe.agents.critic import format_fact_check

    llm = llm or get_editor_llm()
    debate_txt = "\n".join(
        f"- Q: {d.topic} -> winner {d.winner} ({d.confidence}): {d.verdict}" for d in debates
    ) or "No debates were held."
    draft = json.dumps(report_to_dict(final_report), indent=1, default=str)
    edited: EditedReport = llm.invoke([
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": (
            f"# Startup: {startup_name}\n\n## DRAFT RECOMMENDATION (JSON)\n{draft}\n\n"
            f"## DRAFT NARRATIVE\n{narrative or '(none)'}\n\n"
            f"## FACT-CHECK\n{format_fact_check(fact_check)}\n\n## DEBATES\n{debate_txt}"
        )},
    ], config=config)
    return edited.model_copy(update={
        "memo_markdown": edited.memo_markdown.rstrip() + verification_appendix(fact_check)
    })
