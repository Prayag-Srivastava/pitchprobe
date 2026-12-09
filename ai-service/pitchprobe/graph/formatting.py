"""Text renderers for specialist and final reports (LLM input + console output)."""

from __future__ import annotations

from pitchprobe.agents.schemas import (
    FinalInvestmentReport,
    MarketResearchReport,
    RiskReport,
    TeamReport,
)


def _join(items) -> str:
    return ", ".join(items) if items else "None"


def market_to_text(r: MarketResearchReport) -> str:
    return (
        f"Industry: {r.industry}\n"
        f"Market Size: {r.market_size_usd or 'Unknown'}\n"
        f"Deck Available: {r.deck_available} | Confidence: {r.confidence}\n"
        f"Growth Trends: {_join(r.growth_trends)}\n"
        f"Target Customers: {_join(r.target_customers)}\n"
        f"Main Competitors: {_join(r.main_competitors)}\n"
        f"Market Opportunities: {_join(r.market_opportunities)}\n"
        f"Market Risks: {_join(r.market_risks)}\n"
        f"Sources: {_join(r.sources)}"
    )


def risk_to_text(r: RiskReport) -> str:
    return (
        f"Overall Severity: {r.overall_severity}\n"
        f"Deck Available: {r.deck_available} | Confidence: {r.confidence}\n"
        f"Regulatory Risks: {_join(r.regulatory_risks)}\n"
        f"Financial Risks: {_join(r.financial_risks)}\n"
        f"Operational Risks: {_join(r.operational_risks)}\n"
        f"Market Risks: {_join(r.market_risks)}\n"
        f"Mitigations: {', '.join(r.mitigations) if r.mitigations else 'None mentioned'}\n"
        f"Sources: {_join(r.sources)}"
    )


def team_to_text(r: TeamReport) -> str:
    founders = "\n".join(f"  - {f.name} ({f.role}): {f.background}" for f in r.founders) or "  None found"
    execs = "\n".join(f"  - {e.name} ({e.role}): {e.background}" for e in r.key_executives) or "  None mentioned"
    return (
        f"Team Score: {r.overall_team_score}\n"
        f"Team Size: {r.team_size_estimate or 'Unknown'}\n"
        f"Deck Available: {r.deck_available} | Confidence: {r.confidence}\n"
        f"Founders:\n{founders}\n"
        f"Key Executives:\n{execs}\n"
        f"Notable Strengths: {_join(r.notable_strengths)}\n"
        f"Notable Gaps: {', '.join(r.notable_gaps) if r.notable_gaps else 'None identified'}\n"
        f"Advisors: {', '.join(r.advisors) if r.advisors else 'None mentioned'}\n"
        f"Sources: {_join(r.sources)}"
    )


def report_to_text(report) -> str:
    if isinstance(report, MarketResearchReport):
        return market_to_text(report)
    if isinstance(report, RiskReport):
        return risk_to_text(report)
    if isinstance(report, TeamReport):
        return team_to_text(report)
    return str(report)


def format_reports_for_llm(startup_name: str, reports: list[dict]) -> str:
    sections = [f"# STARTUP UNDER REVIEW: {startup_name}\n"]
    for entry in reports:
        sections.append(f"\n## {entry['name'].upper()} SPECIALIST REPORT\n")
        sections.append(report_to_text(entry["report"]))
    return "\n".join(sections)


def summarize_report(entry: dict) -> str:
    """One line per specialist, shown at the approval gate."""
    name, r = entry["name"], entry["report"]
    if isinstance(r, MarketResearchReport):
        return (f"[MARKET] Industry: {r.industry} | Market size: {r.market_size_usd or 'unknown'} | "
                f"Confidence: {r.confidence} | Deck: {r.deck_available}")
    if isinstance(r, RiskReport):
        total = len(r.regulatory_risks) + len(r.financial_risks) + len(r.operational_risks) + len(r.market_risks)
        return f"[RISK] Overall severity: {r.overall_severity} | # risks identified: {total} | Confidence: {r.confidence}"
    if isinstance(r, TeamReport):
        return (f"[TEAM] Team score: {r.overall_team_score} | # founders: {len(r.founders)} | "
                f"# executives: {len(r.key_executives)} | Confidence: {r.confidence}")
    return f"[{name.upper()}] {str(r)[:150]}"


def format_final_report(final: FinalInvestmentReport | None, raw_reports: list[dict]) -> str:
    if final is None:
        return "[Final report unavailable]"
    rec_emoji = {
        "strong_invest": "🟢🟢🟢", "invest_with_caution": "🟢⚠️ ", "neutral": "🟡   ",
        "weak_pass": "🔴   ", "strong_pass": "🔴🔴🔴",
    }.get(final.investment_recommendation, "⚪   ")
    lines = [
        "",
        "╔══════════════════════════════════════════════════════════════════════╗",
        f"║   FINAL INVESTMENT REPORT: {final.startup_name:<41}    ║",
        "╚══════════════════════════════════════════════════════════════════════╝",
        "",
        f"{rec_emoji} RECOMMENDATION:  {final.investment_recommendation.upper().replace('_', ' ')}",
        f"     Confidence:      {final.confidence_in_recommendation.upper()}",
        "",
        "── EXECUTIVE SUMMARY ────────────────────────────────────────────────",
        final.executive_summary,
        "",
        "── KEY STRENGTHS ─────────────────────────────────────────────────────",
    ]
    lines += [f"  ✓ {s}" for s in final.key_strengths]
    lines += ["", "── KEY CONCERNS ──────────────────────────────────────────────────────"]
    lines += [f"  ✗ {c}" for c in final.key_concerns]
    if final.red_flags:
        lines += ["", "── 🚩 RED FLAGS ──────────────────────────────────────────────────────"]
        lines += [f"  ! {r}" for r in final.red_flags]
    lines += ["", "── CROSS-CUTTING INSIGHTS ────────────────────────────────────────────"]
    lines += [f"  → {i}" for i in final.cross_cutting_insights]
    lines += ["", "── DUE DILIGENCE NEXT STEPS ──────────────────────────────────────────"]
    lines += [f"  • {s}" for s in final.due_diligence_next_steps]
    lines += ["", "── OVERALL REASONING ─────────────────────────────────────────────────"]
    lines += [final.overall_reasoning, "", "═" * 72, "", f"(Based on {len(raw_reports)} specialist reports)"]
    return "\n".join(lines)
