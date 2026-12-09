"""
Schemas for the review loop: Fact-Check, Critic, Debate and Editor agents.

Kept separate from agents/schemas.py (specialist reports) so the two halves of
the system can evolve independently.
"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

SpecialistName = Literal["market", "risk", "team"]


# ------------------------------------------------------------------
# Fact-Check
# ------------------------------------------------------------------

class ClaimCheck(BaseModel):
    """Verdict on one factual claim made by a specialist."""

    claim: str = Field(description="The factual claim, quoted or closely paraphrased")
    agent: SpecialistName = Field(description="Which specialist made the claim")
    verdict: Literal["supported", "unsupported", "contradicted", "unverifiable"] = Field(
        description=(
            "supported = evidence found that backs it; "
            "contradicted = evidence found that says otherwise; "
            "unsupported = cited source does not back it; "
            "unverifiable = no evidence either way"
        )
    )
    evidence: str = Field(description="One or two sentences on what the evidence says")
    source: Optional[str] = Field(default=None, description="URL or deck page used as evidence")


class FactCheckReport(BaseModel):
    """Output of the Fact-Check agent."""

    claims: list[ClaimCheck] = Field(default_factory=list)
    broken_citations: list[str] = Field(
        default_factory=list,
        description="Cited URLs that were unreachable or did not support the claim",
    )
    numeric_issues: list[str] = Field(
        default_factory=list,
        description="Arithmetic or unit problems found while re-computing numbers",
    )
    overall_reliability: Literal["high", "medium", "low"] = Field(
        description="How far the specialist reports can be trusted overall"
    )

    def counts(self) -> dict[str, int]:
        out = {"supported": 0, "unsupported": 0, "contradicted": 0, "unverifiable": 0}
        for c in self.claims:
            out[c.verdict] += 1
        return out


# ------------------------------------------------------------------
# Critic
# ------------------------------------------------------------------

class AgentCritique(BaseModel):
    agent: SpecialistName
    issues: list[str] = Field(default_factory=list, description="Concrete weaknesses")
    missing_coverage: list[str] = Field(
        default_factory=list, description="Important questions the report did not answer"
    )
    severity: Literal["minor", "moderate", "major"] = Field(
        description="major = the report should be redone before synthesis"
    )
    revision_request: Optional[str] = Field(
        default=None,
        description="If severity is major: a specific instruction to the specialist for its re-run",
    )


class CritiqueReport(BaseModel):
    """Output of the Critic agent."""

    overall_quality: int = Field(ge=1, le=10, description="1 = unusable, 10 = excellent")
    agent_critiques: list[AgentCritique] = Field(default_factory=list)
    contested_points: list[str] = Field(
        default_factory=list,
        description=(
            "Up to 3 investment-relevant questions where the evidence points both ways "
            "and a bull vs bear debate would help (e.g. 'Is the TAM estimate credible?')"
        ),
    )

    @property
    def needs_revision(self) -> list[str]:
        return [
            c.agent for c in self.agent_critiques
            if c.severity == "major" and c.revision_request
        ]


# ------------------------------------------------------------------
# Debate
# ------------------------------------------------------------------

class DebateVerdict(BaseModel):
    winner: Literal["bull", "bear", "draw"]
    verdict: str = Field(description="2-3 sentence ruling that a VC can act on")
    confidence: Literal["high", "medium", "low"]


class DebateOutcome(BaseModel):
    topic: str
    bull_argument: str
    bear_argument: str
    winner: Literal["bull", "bear", "draw"]
    verdict: str
    confidence: Literal["high", "medium", "low"]


# ------------------------------------------------------------------
# Editor
# ------------------------------------------------------------------

class EditedReport(BaseModel):
    """Output of the Editor agent: the publishable memo."""

    headline: str = Field(description="One-line verdict, e.g. 'Invest with caution: strong market, thin moat'")
    memo_markdown: str = Field(
        description="The full investment memo in Markdown with sections: Summary, "
                    "Recommendation, Strengths, Concerns, Debate Outcomes, Next Steps"
    )
    softened_claims: list[str] = Field(
        default_factory=list,
        description="Claims that were removed or hedged because fact-check did not support them",
    )
    consistency_fixes: list[str] = Field(
        default_factory=list,
        description="Places where the draft contradicted itself and how it was fixed",
    )
