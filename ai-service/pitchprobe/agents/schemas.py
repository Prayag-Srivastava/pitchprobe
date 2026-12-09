"""
Pydantic schemas for every structured output in PitchProbe.

Kept in one module so the graph, the API layer and old checkpoints all refer
to the same classes. (The legacy ``pitchprobe_agents.*`` modules re-export
these names, so checkpoints written before the restructure still load.)
"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field


class MarketResearchReport(BaseModel):
    """Structured market research output."""
    
    startup_name: str = Field(description="The startup being analyzed")
    industry: str = Field(description="The industry/sector")
    market_size_usd: Optional[str] = Field(
        default=None,
        description="Estimated total addressable market in USD (e.g. '$50B')"
    )
    growth_trends: list[str] = Field(
        description="Key market growth trends and drivers"
    )
    target_customers: list[str] = Field(
        description="Primary customer segments"
    )
    main_competitors: list[str] = Field(
        description="Top competitors in the space"
    )
    market_opportunities: list[str] = Field(
        description="Specific market opportunities for this startup"
    )
    market_risks: list[str] = Field(
        description="Market-specific risks (saturation, regulation, etc.)"
    )
    deck_available: bool = Field(
        description="Whether a pitch deck was available for this startup"
    )
    confidence: Literal["high", "medium", "low"] = Field(
        description="Confidence in this analysis. HIGH only if both deck + web sources used."
    )
    sources: list[str] = Field(
        description="URLs or deck names used as evidence"
    )


class RiskReport(BaseModel):
    """Structured risk analysis output."""
    
    startup_name: str = Field(description="The startup being analyzed")
    
    regulatory_risks: list[str] = Field(
        description="Legal, compliance, licensing, or regulatory exposure "
                    "(e.g., GDPR, FDA approvals, AI regulation, sanctions)"
    )
    financial_risks: list[str] = Field(
        description="Funding, burn rate, unit economics, profitability concerns, "
                    "currency exposure, dependence on a single investor"
    )
    operational_risks: list[str] = Field(
        description="Supply chain, key personnel dependencies, single-vendor lock-in, "
                    "infrastructure fragility, technical debt"
    )
    market_risks: list[str] = Field(
        description="Competition, market saturation, customer concentration, "
                    "shifting consumer behavior, macro downturns"
    )
    mitigations: list[str] = Field(
        default_factory=list,
        description="How the startup is addressing or hedging against the identified risks. "
                    "Empty if no mitigations are mentioned anywhere."
    )
    overall_severity: Literal["low", "medium", "high", "critical"] = Field(
        description="Overall risk severity rating. "
                    "'low' = manageable risks, well-mitigated. "
                    "'medium' = standard startup risks. "
                    "'high' = serious concerns that could threaten viability. "
                    "'critical' = existential threats present."
    )
    deck_available: bool = Field(
        description="Whether a pitch deck was available for this startup"
    )
    confidence: Literal["high", "medium", "low"] = Field(
        description="Confidence in this analysis. HIGH only if both deck + web sources used."
    )
    sources: list[str] = Field(
        description="URLs, deck pages, or document names used as evidence"
    )


class FounderProfile(BaseModel):
    """Profile of a single founder or key executive."""
    name: str = Field(description="Full name")
    role: str = Field(description="Role/title (e.g., CEO, CTO, Co-founder)")
    background: str = Field(
        description="Brief summary of prior experience, education, notable achievements"
    )


class TeamReport(BaseModel):
    """Structured team analysis output."""
    
    startup_name: str = Field(description="The startup being analyzed")
    
    founders: list[FounderProfile] = Field(
        description="The founding team members with their backgrounds"
    )
    key_executives: list[FounderProfile] = Field(
        default_factory=list,
        description="Non-founder C-suite or key leadership (CFO, CTO if not founder, etc.)"
    )
    team_size_estimate: Optional[str] = Field(
        default=None,
        description="Estimated total team size (e.g., '50-100 employees', 'under 10')"
    )
    notable_strengths: list[str] = Field(
        description="Concrete strengths of the team "
                    "(e.g., 'CEO previously led $1B exit at Acme Corp', "
                    "'CTO has 15 years at Google on relevant tech')"
    )
    notable_gaps: list[str] = Field(
        default_factory=list,
        description="Concrete gaps or weaknesses "
                    "(e.g., 'No technical co-founder', 'Missing GTM leadership', "
                    "'All founders are first-time entrepreneurs')"
    )
    advisors: list[str] = Field(
        default_factory=list,
        description="Notable advisors, investors, or board members mentioned"
    )
    overall_team_score: Literal["weak", "average", "strong", "exceptional"] = Field(
        description="Overall team quality rating. "
                    "'weak' = serious concerns about team's ability to execute. "
                    "'average' = standard early-stage team. "
                    "'strong' = relevant domain expertise, good track record. "
                    "'exceptional' = world-class founders, proven track record, "
                    "complementary skills."
    )
    deck_available: bool = Field(
        description="Whether a pitch deck was available for this startup"
    )
    confidence: Literal["high", "medium", "low"] = Field(
        description="Confidence in this analysis. HIGH only if both deck + web sources used."
    )
    sources: list[str] = Field(
        description="URLs, deck pages, or document names used as evidence"
    )


class FinalInvestmentReport(BaseModel):
    """The synthesized investment recommendation for a startup."""
    startup_name: str = Field(description="The startup being evaluated")
    executive_summary: str = Field(description="2-3 sentence elevator pitch")
    investment_recommendation: Literal[
        "strong_invest", "invest_with_caution", "neutral",
        "weak_pass", "strong_pass"
    ] = Field(description="The investment recommendation")
    confidence_in_recommendation: Literal["high", "medium", "low"] = Field(
        description="Confidence in the recommendation"
    )
    key_strengths: list[str] = Field(description="3-5 cross-cutting strengths")
    key_concerns: list[str] = Field(description="3-5 cross-cutting concerns")
    red_flags: list[str] = Field(default_factory=list, description="Critical issues")
    cross_cutting_insights: list[str] = Field(description="Alignments and contradictions")
    due_diligence_next_steps: list[str] = Field(description="Concrete next investigations")
    overall_reasoning: str = Field(description="4-6 sentence narrative")


class SupervisorDecision(BaseModel):
    specialists_to_run: list[Literal["market", "risk", "team"]] = Field(
        description="Which specialists should analyze this startup in parallel."
    )
    reasoning: str = Field(description="2-3 sentences explaining the choice.")
