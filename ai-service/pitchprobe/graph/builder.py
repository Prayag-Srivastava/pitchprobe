"""
Graph assembly.

    START -> validate -> supervisor -> [specialists in parallel via Send]
          -> approval_gate (interrupt, optional) -> synthesizer -> END

``with_approval=True`` (default) needs a checkpointer, because an interrupt
has to save state to resume from. If none is given, an in-memory one is used.
"""

from __future__ import annotations

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from pitchprobe.agents.registry import SPECIALISTS
from pitchprobe.graph.approval import approval_gate, route_after_approval
from pitchprobe.graph.nodes import (
    make_specialist_node,
    route_after_validation,
    route_to_specialists,
    supervisor,
    validate,
)
from pitchprobe.graph.state import PitchProbeState
from pitchprobe.graph.synthesizer import synthesizer


def build_graph(checkpointer=None, store=None, *, with_approval: bool = True):
    builder = StateGraph(PitchProbeState)
    builder.add_node("validate", validate)
    builder.add_node("supervisor", supervisor)
    specialist_nodes = []
    for spec in SPECIALISTS.values():
        builder.add_node(spec.node_name, make_specialist_node(spec))
        specialist_nodes.append(spec.node_name)
    builder.add_node("synthesizer", synthesizer)

    builder.add_edge(START, "validate")
    builder.add_conditional_edges("validate", route_after_validation, {"valid": "supervisor", "invalid": END})
    builder.add_conditional_edges("supervisor", route_to_specialists, specialist_nodes)

    if with_approval:
        builder.add_node("approval_gate", approval_gate)
        # One edge per specialist (not a list join): the supervisor may skip some,
        # and a join edge would wait forever for a specialist that never ran.
        for name in specialist_nodes:
            builder.add_edge(name, "approval_gate")
        builder.add_conditional_edges("approval_gate", route_after_approval, ["synthesizer", END])
        if checkpointer is None:
            checkpointer = InMemorySaver()
    else:
        for name in specialist_nodes:
            builder.add_edge(name, "synthesizer")
    builder.add_edge("synthesizer", END)

    return builder.compile(checkpointer=checkpointer, store=store)
