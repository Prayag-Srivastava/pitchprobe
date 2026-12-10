"""validate, supervisor and specialist nodes, plus their routers."""

from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import Send

from pitchprobe.agents.registry import SPECIALISTS, SpecialistSpec
from pitchprobe.agents.schemas import SupervisorDecision
from pitchprobe.graph.state import CLEAR_REPORTS, PitchProbeState
from pitchprobe.agents._review_common import failure_reason, force_structured_response
from pitchprobe.graph.review import revision_prompt_suffix
from pitchprobe.llm import get_chat_model
from pitchprobe.middleware.guardrails import check_startup_input

MAX_NAME_LEN = 100

SUPERVISOR_PROMPT = (
    "You are a Supervisor in a startup due diligence system. "
    "Decide which specialists analyze the startup IN PARALLEL. "
    "Available: 'market' (market research and competitive landscape), "
    "'risk' (regulatory, financial, operational and market risks), "
    "'team' (founding team background and expertise). "
    "For most startups run ALL THREE. Only skip one when it clearly does not apply."
)


def validate(state: PitchProbeState) -> dict:
    """Check the input and reset per-run fields, so a re-run on the same thread starts clean."""
    reset = {
        "specialist_reports": CLEAR_REPORTS,
        "review_action": None,
        "synthesis_custom_instructions": None,
        "review_edits": None,
        "final_report": None,
        "final_summary": "",
        "narrative": "",
        "fact_check": None,
        "critique": None,
        "review_round": 0,
        "revision_feedback": {},
        "debates": [],
        "review_errors": None,
        "edited_report": None,
        "final_memo": "",
    }
    # Input guardrail (Part 9): length, characters, prompt-injection phrases.
    check = check_startup_input(state.get("startup_name"))
    if not check.ok:
        return {**reset, "is_valid": False, "validation_message": f"Invalid: {check.reason}"}
    return {**reset, "startup_name": check.cleaned, "is_valid": True, "validation_message": "Valid"}


def route_after_validation(state: PitchProbeState) -> str:
    return "valid" if state.get("is_valid") else "invalid"


def _supervisor_llm():
    return (
        get_chat_model("supervisor", agent="supervisor")
        .with_config({"tags": ["nostream"]})
        .with_structured_output(SupervisorDecision)
    )


def supervisor(state: PitchProbeState) -> dict:
    try:
        decision: SupervisorDecision = _supervisor_llm().invoke([
            SystemMessage(content=SUPERVISOR_PROMPT),
            HumanMessage(content=f"Startup to analyze: {state['startup_name']}"),
        ])
        chosen = [k for k in dict.fromkeys(decision.specialists_to_run) if k in SPECIALISTS]
        reasoning = decision.reasoning
    except Exception as e:  # fall back to the full panel rather than failing the run
        chosen, reasoning = [], f"Supervisor failed ({type(e).__name__}: {e}); running all specialists."
    if not chosen:
        chosen = list(SPECIALISTS)
    return {"specialists_to_run": chosen, "supervisor_reasoning": reasoning}


def route_to_specialists(state: PitchProbeState) -> list[Send]:
    return [
        Send(SPECIALISTS[key].node_name, {"startup_name": state["startup_name"]})
        for key in state["specialists_to_run"]
    ]


def _finalize_specialist(spec: SpecialistSpec, result: dict):
    """Force the report as a tool call when the agent ended without it."""
    return force_structured_response(
        result, spec.schema, lambda: get_chat_model("specialist", agent=spec.key),
        f"You are the {spec.key} specialist in a VC due diligence system. "
        f"Write the {spec.schema.__name__} for the startup from the evidence gathered.",
    )


def make_specialist_node(spec: SpecialistSpec):
    def node(state: PitchProbeState) -> dict:
        revision = revision_prompt_suffix(state, spec.key)  # set when the Critic sends it back
        try:
            result = spec.get_agent().invoke({
                "messages": [{"role": "user", "content": (
                    spec.task.format(startup=state["startup_name"]) + revision
                )}]
            })
            report = result.get("structured_response") or _finalize_specialist(spec, result) or (
                f"[{spec.key} agent failed to produce a report: {failure_reason(result)}]"
            )
        except Exception as e:
            report = f"[{spec.key} agent error: {type(e).__name__}: {e}]"
        if revision and isinstance(report, str):
            # A failed revision must not wipe out the report we already have: keep
            # the previous one (no specialist_reports update) and record why.
            return {"review_errors": [
                f"{spec.key}: revision failed, kept the previous report ({report.strip('[]')[:300]})"
            ]}
        return {"specialist_reports": [{"name": spec.key, "report": report}]}

    node.__name__ = spec.node_name
    return node
