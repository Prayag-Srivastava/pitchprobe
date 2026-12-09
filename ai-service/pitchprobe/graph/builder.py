"""
Graph assembly: the six-agent loop.

    START -> validate -> supervisor -> [market | risk | team]   (Research, parallel via Send)
          -> fact_check -> critic ─┬─> specialists again (major issues, max 1 round)
                                   ├─> debate (contested points: bull vs bear + judge)
                                   └─> approval_gate (interrupt, optional)
          -> synthesizer (Writer) -> editor -> END

``with_review=False`` gives the Part 8 graph (no fact-check/critic/debate/editor).
Set PITCHPROBE_REVIEW=false to change the default.

``with_approval=True`` (default) needs a checkpointer, because an interrupt
has to save state to resume from. If none is given, an in-memory one is used.
"""

from __future__ import annotations

import os

from langgraph.graph import END, START, StateGraph
from langgraph.types import RetryPolicy

from pitchprobe.agents.registry import SPECIALISTS
from pitchprobe.graph.approval import approval_gate, route_after_approval
from pitchprobe.graph.nodes import (
    make_specialist_node,
    route_after_validation,
    route_to_specialists,
    supervisor,
    validate,
)
from pitchprobe.graph.review import add_review_loop
from pitchprobe.graph.checkpoint import memory_checkpointer
from pitchprobe.graph.state import PitchProbeState
from pitchprobe.graph.synthesizer import synthesizer


# Fault tolerance (Part 9): retry transient failures (429s, timeouts) with backoff.
# Nodes already catch agent errors and degrade, so this only covers what escapes.
NODE_RETRY = RetryPolicy(max_attempts=3, initial_interval=2.0, backoff_factor=2.0)


def _review_default() -> bool:
    return os.getenv("PITCHPROBE_REVIEW", "true").lower() not in {"0", "false", "no"}


def build_graph(checkpointer=None, store=None, *, with_approval: bool = True,
                with_review: bool | None = None, platform: bool = False):
    """
    platform=True is for LangGraph Studio / LangGraph Server (langgraph.json), which
    inject their own checkpointer, so no in-memory default is added.
    """
    with_review = _review_default() if with_review is None else with_review
    builder = StateGraph(PitchProbeState)
    builder.add_node("validate", validate)
    builder.add_node("supervisor", supervisor)
    specialist_nodes = []
    for spec in SPECIALISTS.values():
        builder.add_node(spec.node_name, make_specialist_node(spec))
        specialist_nodes.append(spec.node_name)
    builder.add_node("synthesizer", synthesizer, retry_policy=NODE_RETRY)

    builder.add_edge(START, "validate")
    builder.add_conditional_edges("validate", route_after_validation, {"valid": "supervisor", "invalid": END})
    builder.add_conditional_edges("supervisor", route_to_specialists, specialist_nodes)

    after_research = "approval_gate" if with_approval else "synthesizer"
    if with_approval:
        builder.add_node("approval_gate", approval_gate)
        builder.add_conditional_edges("approval_gate", route_after_approval, ["synthesizer", END])
        if checkpointer is None and not platform:
            checkpointer = memory_checkpointer()

    if with_review:
        # specialists -> fact_check -> critic -> ... -> after_research; synthesizer -> editor -> END
        add_review_loop(builder, list(SPECIALISTS), next_node=after_research, retry_policy=NODE_RETRY)
    else:
        # One edge per specialist (not a list join): the supervisor may skip some,
        # and a join edge would wait forever for a specialist that never ran.
        for name in specialist_nodes:
            builder.add_edge(name, after_research)
        builder.add_edge("synthesizer", END)

    return builder.compile(checkpointer=checkpointer, store=store)
