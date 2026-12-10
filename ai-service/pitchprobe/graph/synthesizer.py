"""
Dual-LLM synthesizer.

1. Structured call -> FinalInvestmentReport (data layer, tagged ``nostream``)
2. Narrative call  -> prose briefing (UX layer, tagged ``synth-narrative`` so a
   consumer of stream_mode="messages" can forward only these tokens)

Custom reviewer instructions from the approval gate are appended to both prompts.
"""

from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage

from pitchprobe.agents.schemas import FinalInvestmentReport
from pitchprobe.graph.formatting import format_final_report, format_reports_for_llm
from pitchprobe.graph.review import review_context_for_synthesizer
from pitchprobe.graph.state import PitchProbeState
from pitchprobe.llm import get_chat_model

NARRATIVE_TAG = "synth-narrative"

SYNTHESIS_STRUCTURED_PROMPT = """You are a Senior Partner at a top-tier VC firm. \
Specialist analysts have submitted reports on a startup. Synthesize them \
into a structured investment recommendation.

YOUR JOB: REASON ACROSS the reports, don't just summarize them.

GOOD SYNTHESIS LOOKS FOR:
1. ALIGNMENTS: when multiple reports agree, that's evidence
2. CONTRADICTIONS: when they disagree, that's a red flag
3. CROSS-CUTTING INSIGHTS: patterns visible only when reports are combined
4. GAPS: what none of the reports covered
5. CONCRETE next steps: specific investigations needed

RECOMMENDATION CRITERIA:
- 'strong_invest' is RARE, only if all reports are positive AND insights reinforce
- 'invest_with_caution' is for compelling startups with addressable reservations
- 'neutral' means mixed signals, need more info
- 'weak_pass' is for mild concerns, wouldn't lead
- 'strong_pass' is for serious problems

QUALITY RULES:
- Reference SPECIFIC findings from the reports. Generic statements are useless.
- If reports have LOW confidence, cap your recommendation confidence at MEDIUM.
- A report marked as an error or failure is missing evidence: say so and lower confidence.
- Surface contradictions explicitly.
- Be honest about red flags."""

NARRATIVE_PROMPT = """You are a Senior VC Partner writing a narrative briefing \
for the investment committee. Given the structured analysis below, write a \
flowing 3-paragraph prose summary that:

- Paragraph 1: What is this startup, the market opportunity, the headline recommendation
- Paragraph 2: Key strengths and concerns, with specific evidence from the analysis
- Paragraph 3: What due diligence is needed and the final verdict

Write in a confident, partner-level voice. Reference specific facts. Be concise \
but substantive (200-400 words total). Do NOT use bullet points or headers, \
pure prose."""


def _with_instructions(prompt: str, custom: str | None) -> str:
    if not custom:
        return prompt
    return f"{prompt}\n\n## ADDITIONAL INSTRUCTIONS FROM THE REVIEWING VC\n{custom}\n"


def _structured_llm():
    return (
        get_chat_model("synth_structured", agent="writer")
        .with_config({"tags": ["nostream"]})
        .with_structured_output(FinalInvestmentReport)
    )


def _narrative_llm():
    return get_chat_model("synth_narrative", agent="writer").with_config({"tags": [NARRATIVE_TAG]})


def _narrative_input(r: FinalInvestmentReport) -> str:
    return (
        "Structured analysis:\n"
        f"Startup: {r.startup_name}\n"
        f"Recommendation: {r.investment_recommendation}\n"
        f"Confidence: {r.confidence_in_recommendation}\n"
        f"Key strengths: {', '.join(r.key_strengths)}\n"
        f"Key concerns: {', '.join(r.key_concerns)}\n"
        f"Red flags: {', '.join(r.red_flags) or 'none'}\n"
        f"Cross-cutting insights: {', '.join(r.cross_cutting_insights)}\n"
        f"Due diligence next steps: {', '.join(r.due_diligence_next_steps)}\n"
        f"Reasoning: {r.overall_reasoning}\n"
    )


def synthesizer(state: PitchProbeState) -> dict:
    reports = state.get("specialist_reports") or []
    custom = state.get("synthesis_custom_instructions")
    context = format_reports_for_llm(state["startup_name"], reports) + review_context_for_synthesizer(state)

    try:
        final_report = _structured_llm().invoke([
            SystemMessage(content=_with_instructions(SYNTHESIS_STRUCTURED_PROMPT, custom)),
            HumanMessage(content=context),
        ])
    except Exception as e:
        return {
            "final_report": None,
            "narrative": "",
            "final_summary": f"[Synthesis failed for {state['startup_name']}: {e}]",
        }

    try:
        narrative = _narrative_llm().invoke([
            SystemMessage(content=_with_instructions(NARRATIVE_PROMPT, custom)),
            HumanMessage(content=_narrative_input(final_report)),
        ]).content
    except Exception as e:
        narrative = f"[Narrative generation failed: {e}]"

    return {
        "final_report": final_report,
        "narrative": narrative,
        "final_summary": format_final_report(final_report, reports),
    }
