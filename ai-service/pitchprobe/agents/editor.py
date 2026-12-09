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
import re
from typing import Any, Optional

from pitchprobe.agents._review_common import get_review_model, report_to_dict
from pitchprobe.agents.review_schemas import DebateOutcome, EditedReport, FactCheckReport

SYSTEM_PROMPT = """You are the Editor of an investment memo at a VC firm.
You receive a draft recommendation, the fact-check results and debate outcomes.

Rules:
1. Every claim the fact-check marked CONTRADICTED must be removed or corrected.
   Claims marked UNVERIFIABLE or UNSUPPORTED must be hedged ("the company claims...").
   A claim whose only source is listed under "Broken citations" is unverified too: hedge it
   or drop the citation. List each such change in softened_claims. If you hedged nothing,
   leave softened_claims empty; never claim that everything was verified.
2. Make the memo internally consistent: the recommendation must match the strengths,
   concerns and red flags. If it does not, adjust the wording (not the facts) and record
   the fix in consistency_fixes. Do not upgrade a recommendation.
3. Include a "Debate outcomes" section summarising each ruling in one or two sentences.
4. Markdown sections, in order: ## Summary, ## Recommendation, ## Strengths, ## Concerns,
   ## Debate outcomes, ## Next steps. Under 700 words. Plain, direct prose.
5. Numbers: keep each figure's meaning and year. A projection ("$137B by 2032") is not the
   current size; never write that a market "grows to" the same figure it starts at. If the
   current size is unknown, give only the projection with its year.
6. Do NOT add a sources, verification or softened-claims section; those are appended
   automatically. Do not invent facts."""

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


_AMOUNT = r"\$\s?\d[\d.,]*\s?(?:[BMKT]\b|bn\b|billion|million|trillion)"
_SAME_GROWTH = re.compile(
    rf"({_AMOUNT})[^.\n]{{0,80}}?\b(?:grow\w*|rise\w*|reach\w*|expand\w*|increas\w*)\s+to\s+({_AMOUNT})",
    re.IGNORECASE,
)
_AUTO_SECTIONS = re.compile(
    r"^#{1,6}\s*(?:softened claims|sources(?:\s*&\s*verification)?|verification|review edits)\b.*?(?=^#{1,6}\s|\Z)",
    re.IGNORECASE | re.MULTILINE | re.DOTALL,
)


def _amount_key(text: str) -> str:
    t = text.lower().replace(" ", "").replace(",", "")
    t = t.replace("billion", "b").replace("bn", "b").replace("million", "m").replace("trillion", "t")
    m = re.match(r"\$(\d+(?:\.\d+)?)([bmkt])", t)
    return f"{float(m.group(1)):.1f}{m.group(2)}" if m else t


def memo_issues(memo: str) -> list[str]:
    """Deterministic checks for mistakes the LLM editor keeps making."""
    issues = []
    for m in _SAME_GROWTH.finditer(memo):
        if _amount_key(m.group(1)) == _amount_key(m.group(2)):
            issues.append(f"'{m.group(0).strip()}' says the market grows to the figure it starts at. "
                          "State the projection with its year, and the current size only if known.")
    return issues


def clean_memo(memo: str) -> str:
    """Drop sections the code appends itself and use ## for sections (the title is the only #)."""
    memo = _AUTO_SECTIONS.sub("", memo)
    memo = re.sub(r"^#\s+", "## ", memo, flags=re.MULTILINE)
    return memo.strip()


def review_edits_section(edited: EditedReport, fact_check: Optional[FactCheckReport]) -> str:
    lines = ["", "", "## Review edits"]
    if edited.softened_claims:
        lines += ["Claims hedged or removed by the editor:"] + [f"- {c}" for c in edited.softened_claims]
    else:
        unverified = 0
        if fact_check is not None:
            unverified = sum(1 for c in fact_check.claims if c.verdict != "supported") + len(
                fact_check.broken_citations)
        lines.append("The editor did not hedge any claims." + (
            f" {unverified} claim(s) or citation(s) could not be verified; see below." if unverified else ""))
    if edited.consistency_fixes:
        lines += ["", "Consistency fixes:"] + [f"- {c}" for c in edited.consistency_fixes]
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
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": (
            f"# Startup: {startup_name}\n\n## DRAFT RECOMMENDATION (JSON)\n{draft}\n\n"
            f"## DRAFT NARRATIVE\n{narrative or '(none)'}\n\n"
            f"## FACT-CHECK\n{format_fact_check(fact_check)}\n\n## DEBATES\n{debate_txt}"
        )},
    ]
    edited: EditedReport = llm.invoke(messages, config=config)
    issues = memo_issues(edited.memo_markdown)
    if issues:  # one corrective pass
        try:
            fixed: EditedReport = llm.invoke(messages + [
                {"role": "assistant", "content": edited.memo_markdown},
                {"role": "user", "content": "Fix these problems and return the full edited report again:\n- "
                 + "\n- ".join(issues)},
            ], config=config)
            if len(memo_issues(fixed.memo_markdown)) < len(issues):
                edited = fixed
        except Exception:
            pass
    memo = clean_memo(edited.memo_markdown)
    return edited.model_copy(update={
        "memo_markdown": memo + review_edits_section(edited, fact_check) + verification_appendix(fact_check)
    })
