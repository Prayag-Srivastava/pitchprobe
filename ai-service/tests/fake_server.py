"""
Offline demo server: the real FastAPI app with a scripted fake graph (no API keys needed).
Useful for frontend/backend development and UI demos.

The fake graph has the same shape and emits the same stream events as the real
one: validate -> supervisor -> market/risk/team in parallel -> fact_check ->
critic (sends one specialist back for a revision round) -> debate ->
approval_gate (interrupt) -> synthesizer (Writer) -> editor. Specialists stream
their "thoughts" token by token and call (fake) tools while they work.

FAKE_FAIL=all (or e.g. FAKE_FAIL=team) makes specialists fail with a rate-limit error.
FAKE_SPEED=2 runs the script twice as fast (default 1).

    cd ai-service && python -m tests.fake_server     # serves on :8000
"""

import os
import time
from typing import Annotated, Optional, TypedDict

import uvicorn
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send, interrupt

from api import chat as chat_mod
from api import graph_factory
from api.main import app

SPEED = float(os.getenv("FAKE_SPEED", "1") or 1)


def pause(seconds: float) -> None:
    time.sleep(seconds / SPEED)


def merge_reports(existing, update):
    if update == "__clear__":
        return []
    merged = {e["name"]: e for e in (existing or [])}
    for e in update if isinstance(update, list) else [update]:
        merged[e["name"]] = e
    return list(merged.values())


class State(TypedDict, total=False):
    startup_name: str
    is_valid: bool
    validation_message: str
    specialists_to_run: list
    supervisor_reasoning: str
    specialist_reports: Annotated[list, merge_reports]
    fact_check: Optional[dict]
    critique: Optional[dict]
    review_round: int
    revision_feedback: dict
    debates: list
    decision: Optional[object]
    review_action: Optional[str]
    final_report: Optional[dict]
    final_summary: Optional[str]
    final_memo: Optional[str]


def say(text: str, tag: str = "agent", delay: float = 0.035) -> str:
    """Stream `text` through a fake chat model so it reaches the UI as agent/narrative tokens."""
    llm = GenericFakeChatModel(messages=iter([AIMessage(text)])).with_config({"tags": [tag]})
    out = []
    for chunk in llm.stream("x"):
        out.append(chunk.content)
        pause(delay)
    return "".join(out)


def tool(agent: str, kind: str, **fields) -> None:
    """A fake tool call: started event, some latency, complete event (same payloads as the real tools)."""
    w = get_stream_writer()
    names = {"web_search": "search_web", "rag_search": "search_pitch_deck", "discovery": "list_available_pitch_decks"}
    w({"event": f"{kind}_started", "agent": agent, "tool": names[kind], **fields})
    pause(1.1)
    done = dict(fields)
    if kind == "web_search":
        done["results_count"] = 5
    elif kind == "rag_search":
        done.update(chunks_found=4, top_score=0.82)
    else:
        done["decks_found"] = []
    w({"event": f"{kind}_complete", "agent": agent, "tool": names[kind], **done})


# --------------------------------------------------------------- scripted content

def market_report(name):
    return {
        "startup_name": name, "industry": "Vertical SaaS for independent clinics",
        "market_size_usd": "$38B (2026, global)",
        "growth_trends": ["Clinic software spend growing ~14% a year", "Shift from on-prem EHR to cloud suites",
                          "AI scribing becoming table stakes"],
        "target_customers": ["Independent clinics with 2-20 practitioners", "Regional clinic groups"],
        "main_competitors": ["Legacy EHR vendors", "Two well-funded AI scribe startups", "Horizontal practice-management tools"],
        "market_opportunities": ["Bundling scheduling, billing and AI notes", "Payer integrations as a moat"],
        "market_risks": ["Incumbents bundling AI features for free"],
        "deck_available": True, "confidence": "medium",
        "sources": ["https://example.com/clinic-software-market-2026", "Pitch deck p.4"],
    }


def risk_report(name, revised=False):
    return {
        "startup_name": name,
        "regulatory_risks": ["HIPAA and GDPR exposure on patient notes", "FDA scrutiny if notes drive clinical decisions"],
        "financial_risks": (["Burn multiple of 2.8x; 14 months of runway", "CAC payback stretched from 9 to 16 months"]
                            if revised else ["Burn rate is high"]),
        "operational_risks": ["Small security team for a health-data product"],
        "market_risks": ["Price war with AI scribe startups"],
        "mitigations": ["SOC 2 Type II in progress", "Clinical advisory board reviews model output"],
        "overall_severity": "medium", "deck_available": True, "confidence": "high" if revised else "medium",
        "sources": ["Pitch deck p.11", "https://example.com/hipaa-ai-guidance"],
    }


def team_report(name):
    return {
        "startup_name": name,
        "founders": [
            {"name": "Asha Rao", "role": "CEO", "background": "Ex-product lead at a clinic software unicorn"},
            {"name": "Daniel Okafor", "role": "CTO", "background": "Built ML infra at a large health system"},
            {"name": "Mei Lin", "role": "COO", "background": "Ran operations for a 40-clinic group"},
        ],
        "key_executives": [], "team_size_estimate": "35-50",
        "notable_strengths": ["Domain founders who sold into clinics before", "Strong ML talent density"],
        "notable_gaps": ["No dedicated CFO", "Thin enterprise sales bench"],
        "advisors": ["Former CMO of a hospital network"],
        "overall_team_score": "strong", "deck_available": True, "confidence": "high",
        "sources": ["https://example.com/founders", "Pitch deck p.14"],
    }


SPECIALISTS = {
    "market": (market_report, [
        ("think", "Starting with market sizing. I'll check the deck's TAM slide against independent sources. "),
        ("discovery", {}),
        ("rag_search", {"query": "total addressable market", "deck": "{name} Pitch Deck"}),
        ("think", "Deck claims a $52B TAM; that looks like it includes hospitals. Cross-checking clinic-only spend. "),
        ("web_search", {"query": "{name} clinic software market size 2026"}),
        ("think", "Independent estimates land near $38B for clinics. Now mapping the competitive field. "),
        ("web_search", {"query": "{name} competitors AI scribe"}),
        ("think", "Two AI-scribe startups raised large rounds this year. Distribution through billing is the wedge."),
    ]),
    "risk": (risk_report, [
        ("think", "Looking for regulatory exposure first: patient notes mean HIPAA, maybe FDA. "),
        ("web_search", {"query": "{name} HIPAA AI clinical notes guidance"}),
        ("think", "No enforcement history found. Checking financial risk from the deck's burn and runway slide. "),
        ("rag_search", {"query": "burn rate runway", "deck": "{name} Pitch Deck"}),
        ("think", "Burn looks high but the deck gives no payback figure. Flagging financial risk as medium."),
    ]),
    "team": (team_report, [
        ("think", "Profiling the founders: prior companies, exits, domain depth. "),
        ("web_search", {"query": "{name} founders background"}),
        ("think", "CEO led product at a clinic software unicorn; CTO built ML infra at a health system. "),
        ("rag_search", {"query": "team and hiring plan", "deck": "{name} Pitch Deck"}),
        ("think", "Strong technical and domain fit. Gap: no finance leader at a stage where burn matters."),
    ]),
}

RISK_REVISION = [
    ("think", "The Critic says my financial risk section is vague. Pulling exact burn and CAC numbers. "),
    ("rag_search", {"query": "CAC payback burn multiple", "deck": "{name} Pitch Deck"}),
    ("web_search", {"query": "{name} customer acquisition cost clinic SaaS benchmarks"}),
    ("think", "Burn multiple is 2.8x and CAC payback went from 9 to 16 months. Updating the report with numbers."),
]

CLAIMS = [
    {"agent": "market", "claim": "The clinic software market is about $38B in 2026", "verdict": "supported",
     "evidence": "Two independent market reports put clinic-only spend at $36-40B.", "source": "https://example.com/clinic-software-market-2026"},
    {"agent": "market", "claim": "The deck's $52B TAM is clinic-only", "verdict": "contradicted",
     "evidence": "The deck's figure includes hospital outpatient departments.", "source": "Pitch deck p.4"},
    {"agent": "team", "claim": "The CEO led product at a clinic software unicorn", "verdict": "supported",
     "evidence": "Confirmed by public profiles and a 2023 press release.", "source": "https://example.com/founders"},
    {"agent": "risk", "claim": "SOC 2 Type II audit is in progress", "verdict": "unverifiable",
     "evidence": "Only the deck mentions it; no auditor or trust page found.", "source": None},
    {"agent": "risk", "claim": "No HIPAA enforcement actions against the company", "verdict": "supported",
     "evidence": "No entries in the HHS breach portal or OCR resolutions.", "source": "https://example.com/hipaa-ai-guidance"},
    {"agent": "market", "claim": "Two competitors raised over $100M this year", "verdict": "unsupported",
     "evidence": "One raised $120M; the second round was $60M.", "source": None},
]

CONTESTED = ["Can the company defend pricing as incumbents bundle AI notes for free?",
             "Is 16-month CAC payback acceptable at this stage?"]

DEBATES = [
    {"topic": CONTESTED[0],
     "bull_argument": "Bundled AI notes from incumbents are generic. This product owns scheduling, billing and notes in one workflow, "
                      "so switching means replacing three tools. Net revenue retention of 128% says clinics expand, not churn.",
     "bear_argument": "Clinics are price sensitive and incumbents already sit on the patient record. A free 'good enough' scribe "
                      "inside the EHR caps what this company can charge, and the deck shows no pricing power yet.",
     "winner": "bull", "confidence": "medium",
     "verdict": "Workflow lock-in and expansion revenue outweigh the bundling threat for now. Revisit if NRR drops below 110%."},
    {"topic": CONTESTED[1],
     "bull_argument": "Payback stretched because they moved upmarket to clinic groups with 3x contract values. Cohorts from Q2 "
                      "already pay back in 11 months.",
     "bear_argument": "16 months with 14 months of runway is a squeeze. If the next round slips, they cut growth spend exactly "
                      "when competitors are raising.",
     "winner": "bear", "confidence": "high",
     "verdict": "Runway is shorter than payback. Investment should be conditional on a plan to bring payback under 12 months."},
]

NARRATIVE = (
    "{name} sells an all-in-one operating system to independent clinics, bundling scheduling, billing and AI-written notes. "
    "The team is unusually strong for the stage, and the clinic-only market is large at roughly $38B, though smaller than "
    "the deck's $52B claim. The bull case rests on workflow lock-in and 128% net revenue retention. The bear case is "
    "cash: CAC payback has stretched to 16 months against 14 months of runway. We recommend proceeding with caution, "
    "conditional on cohort data showing payback trending back under 12 months."
)

MEMO = """## Recommendation
**Invest with caution.** A strong founding team with real distribution in a large market, held back by stretched unit economics.

## Why it could work
- **Workflow lock-in.** Scheduling, billing and notes in one product make switching expensive; NRR is 128%.
- **Founder-market fit.** The CEO and COO have sold to and operated clinics; the CTO has shipped clinical ML at scale.
- **Market.** Clinic-only spend is about **$38B** and growing ~14% a year.

## What could break it
- **Cash.** CAC payback is **16 months** against **14 months** of runway (debate ruling: bear, high confidence).
- **Bundling pressure.** Incumbent EHRs are adding free AI notes (debate ruling: bull, medium confidence).
- **Compliance.** SOC 2 Type II is claimed but unverified.

## Corrections made in review
- The deck's $52B TAM includes hospital outpatient departments; the memo uses the clinic-only $38B figure.
- "Two competitors raised over $100M" was softened: only one did.

## Next steps
1. Request monthly cohort data to confirm the 11-month payback on recent cohorts.
2. Get the SOC 2 auditor's name and expected report date.
3. Reference-check the CTO with two former colleagues.
"""


def build(checkpointer):
    def validate(s):
        pause(0.6)
        return {"is_valid": True, "validation_message": "Valid.", "specialist_reports": "__clear__",
                "review_round": 0, "revision_feedback": {}, "debates": [], "fact_check": None, "critique": None}

    def supervisor(s):
        say("Clear B2B health-tech company with a deck on file. All three specialists apply: market for sizing, "
            "risk for compliance and cash, team for founder fit.", delay=0.03)
        return {"specialists_to_run": ["market", "risk", "team"],
                "supervisor_reasoning": "Health-tech SaaS with a deck: run market, risk and team in parallel."}

    def specialist(name):
        build_report, script = SPECIALISTS[name]

        def node(s):
            startup = s["startup_name"]
            revising = name in (s.get("revision_feedback") or {})
            steps = RISK_REVISION if revising else script
            if name == "team" and not revising:
                pause(0.4)  # stagger the parallel agents a little
            if name == "risk" and not revising:
                pause(0.8)
            for kind, payload in steps:
                if kind == "think":
                    say(payload.format(name=startup))
                else:
                    tool(name, kind, **{k: v.format(name=startup) for k, v in payload.items()})
            fail = os.getenv("FAKE_FAIL", "")  # "all" or a comma list of agents, to demo failed/partial runs
            if fail == "all" or name in fail.split(","):
                return {"specialist_reports": [{"name": name, "report": (
                    f"[{name} agent error: RateLimitError: Error code: 429 - Rate limit reached for model "
                    "openai/gpt-oss-120b on tokens per minute (TPM): Limit 8000]")}]}
            report = build_report(startup, revised=revising) if name == "risk" else build_report(startup)
            return {"specialist_reports": [{"name": name, "report": report}]}

        return node

    def fact_check(s):
        w = get_stream_writer()
        rnd = s.get("review_round", 0) or 0
        w({"event": "review_started", "agent": "fact_check", "round": rnd})
        say("Extracting checkable claims from the three reports. Verifying the market size and founder history first. ")
        tool("fact_check", "web_search", query=f"{s['startup_name']} market size clinic software independent estimate")
        say("Market figure checks out; the deck TAM does not. Now the competitor funding claim. ")
        tool("fact_check", "web_search", query="AI scribe startup funding rounds 2026")
        claims = CLAIMS
        counts = {}
        for c in claims:
            counts[c["verdict"]] = counts.get(c["verdict"], 0) + 1
        report = {"claims": claims, "broken_citations": [], "numeric_issues": ["Deck TAM includes hospitals"],
                  "overall_reliability": "medium"}
        w({"event": "review_complete", "agent": "fact_check", "counts": counts, "reliability": "medium"})
        return {"fact_check": report}

    def critic(s):
        w = get_stream_writer()
        rnd = s.get("review_round", 0) or 0
        if rnd == 0:
            say("Market and team reports are specific and sourced. The risk report says 'burn rate is high' with no "
                "numbers. That is a major gap for an investment decision. Sending it back.")
            crit = {"overall_quality": 6, "contested_points": [], "needs_revision": ["risk"], "agent_critiques": [
                {"agent": "risk", "issues": ["Financial risk has no figures", "No CAC or payback analysis"],
                 "missing_coverage": ["unit economics"], "severity": "major",
                 "revision_request": "Quantify burn, runway and CAC payback from the deck."},
                {"agent": "market", "issues": ["TAM relies on the deck"], "missing_coverage": [], "severity": "minor",
                 "revision_request": None}]}
            feedback = {"risk": "Quantify burn, runway and CAC payback from the deck."}
            w({"event": "review_complete", "agent": "critic", "quality": 6, "revise": ["risk"], "contested": []})
            return {"critique": crit, "revision_feedback": feedback, "review_round": 1}
        say("The revised risk report is concrete now. Two points where reasonable investors would disagree: pricing "
            "power against bundled AI, and whether 16-month payback is acceptable. Sending both to debate.")
        crit = {"overall_quality": 8, "contested_points": CONTESTED, "needs_revision": [], "agent_critiques": [
            {"agent": "market", "issues": ["TAM relies on the deck"], "missing_coverage": [], "severity": "minor",
             "revision_request": None}]}
        w({"event": "review_complete", "agent": "critic", "quality": 8, "revise": [], "contested": CONTESTED})
        return {"critique": crit, "revision_feedback": {}, "review_round": rnd}

    def route_after_critic(s):
        fb = s.get("revision_feedback") or {}
        if fb:
            return [Send(f"{n}_specialist", {"startup_name": s["startup_name"], "revision_feedback": fb}) for n in fb]
        return "debate" if (s.get("critique") or {}).get("contested_points") else "approval_gate"

    def debate(s):
        w = get_stream_writer()
        w({"event": "debate_started", "agent": "debate", "topics": CONTESTED, "skipped": []})
        for d in DEBATES:
            say(f"Bull: {d['bull_argument']} ", delay=0.02)
            say(f"Bear: {d['bear_argument']} ", delay=0.02)
            say(f"Judge: {d['verdict']} ", delay=0.02)
            w({"event": "debate_verdict", "agent": "debate", "topic": d["topic"], "winner": d["winner"],
               "verdict": d["verdict"]})
        return {"debates": DEBATES}

    def gate(s):
        reports = {r["name"]: r["report"] for r in s.get("specialist_reports", [])}
        fc = s.get("fact_check") or {}
        counts = {}
        for c in fc.get("claims", []):
            counts[c["verdict"]] = counts.get(c["verdict"], 0) + 1
        decision = interrupt({
            "type": "approval_request",
            "question": "The specialists and the review committee are done. Approve the synthesis, steer it, or reject.",
            "startup_name": s["startup_name"],
            "specialist_summaries": [
                "[MARKET] Industry: Vertical SaaS for independent clinics | Market size: $38B | Confidence: medium",
                "[RISK] Overall severity: medium | # risks identified: 6 | Confidence: high",
                "[TEAM] Team score: strong | # founders: 3 | Confidence: high",
            ],
            "reports": reports,
            "review": {
                "fact_check": {"reliability": fc.get("overall_reliability", "medium"), "counts": counts,
                               "flagged": [f"[{c['agent']}] {c['verdict']}: {c['claim']}" for c in fc.get("claims", [])
                                           if c["verdict"] in ("contradicted", "unsupported")]},
                "critic": {"quality": (s.get("critique") or {}).get("overall_quality", 8),
                           "issues": {"market": ["TAM relies on the deck"]}},
                "review_rounds": s.get("review_round", 0),
                "debates": [{"topic": d["topic"], "winner": d["winner"], "verdict": d["verdict"]} for d in s.get("debates", [])],
                "errors": [],
            },
        })
        action = decision.get("action") if isinstance(decision, dict) else "approve"
        out = {"decision": decision, "review_action": action}
        if action == "reject":
            out["final_summary"] = "Analysis rejected by the reviewer at the approval gate."
        return out

    def synthesizer(s):
        name = s["startup_name"]
        text = say(NARRATIVE.format(name=name), tag="synth-narrative", delay=0.03)
        d = s.get("decision")
        instr = d.get("instructions") if isinstance(d, dict) else None
        report = {
            "startup_name": name,
            "executive_summary": f"{name} is an all-in-one clinic OS with a strong team and real lock-in, "
                                 "but cash runway is shorter than CAC payback.",
            "investment_recommendation": "invest_with_caution",
            "confidence_in_recommendation": "medium",
            "key_strengths": ["Founders who have sold to and run clinics", "128% net revenue retention",
                              "Clinic-only market of ~$38B growing ~14% a year"],
            "key_concerns": ["CAC payback of 16 months vs 14 months of runway", "Incumbents bundling free AI notes",
                             "No dedicated CFO"],
            "red_flags": ["Deck TAM ($52B) overstates the clinic-only market"],
            "cross_cutting_insights": ["Market and team reports agree distribution through billing is the wedge",
                                       "Risk and debate both point to cash as the binding constraint"],
            "due_diligence_next_steps": ["Monthly cohort payback data", "SOC 2 auditor and report date",
                                         "CTO reference checks"],
            "overall_reasoning": "Team quality and lock-in are real and verified. The fact-check corrected the market "
                                 "size, and the debate ruled that cash is the main risk. A conditional yes."
                                 + (f" (Steer: {instr})" if instr else ""),
        }
        return {"final_report": report, "final_summary": f"# {name}\n\n{text}"}

    def editor(s):
        say("Checking the memo against the fact-check: replacing the $52B TAM, softening the competitor funding "
            "claim, and making sure both debate rulings are reflected.", delay=0.025)
        get_stream_writer()({"event": "editor_complete", "agent": "editor", "softened": 1, "fixes": 1})
        return {"final_memo": f"# {s['startup_name']}: Invest with caution, strong team, cash is the risk\n\n{MEMO}"}

    b = StateGraph(State)
    b.add_node("validate", validate)
    b.add_node("supervisor", supervisor)
    names = ["market", "risk", "team"]
    for n in names:
        b.add_node(f"{n}_specialist", specialist(n))
        b.add_edge(f"{n}_specialist", "fact_check")
    b.add_node("fact_check", fact_check)
    b.add_node("critic", critic)
    b.add_node("debate", debate)
    b.add_node("approval_gate", gate)
    b.add_node("synthesizer", synthesizer)
    b.add_node("editor", editor)
    b.add_edge(START, "validate")
    b.add_edge("validate", "supervisor")
    b.add_conditional_edges("supervisor", lambda s: [Send(f"{n}_specialist", s) for n in names],
                            [f"{n}_specialist" for n in names])
    b.add_edge("fact_check", "critic")
    b.add_conditional_edges("critic", route_after_critic,
                            [f"{n}_specialist" for n in names] + ["debate", "approval_gate"])
    b.add_edge("debate", "approval_gate")
    b.add_conditional_edges("approval_gate", lambda s: END if s.get("review_action") == "reject" else "synthesizer",
                            ["synthesizer", END])
    b.add_edge("synthesizer", "editor")
    b.add_edge("editor", END)
    return b.compile(checkpointer=checkpointer)


if __name__ == "__main__":
    cp = graph_factory.get_checkpointer()
    graph_factory.set_graph_for_tests(build(cp), layout="package")
    chat_mod.get_chat_graph(cp, llm=GenericFakeChatModel(messages=iter([AIMessage(
        "Based on the memo, the biggest risk is cash: CAC payback is 16 months against 14 months of runway. "
        "I'd ask for monthly cohort data before a partner meeting.")] * 1000)))
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "8000")))
