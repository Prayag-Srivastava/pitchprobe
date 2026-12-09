"""
Helper process for test_ctrl_c.py: a graph whose parallel nodes block in worker
threads (like specialists waiting on HTTP), driven by the real console runner.

    python tests/ctrl_c_target.py <sqlite path> <thread_id> [resume]
"""

import operator
import sqlite3
import sys
import time
from pathlib import Path
from typing import Annotated, TypedDict

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langgraph.checkpoint.sqlite import SqliteSaver  # noqa: E402
from langgraph.graph import END, START, StateGraph  # noqa: E402

from pitchprobe.graph.runner import run_interactive  # noqa: E402

SLOW = float(__import__("os").environ.get("SLOW_SECONDS", "60"))


class S(TypedDict, total=False):
    startup_name: str
    steps: Annotated[list, operator.add]


def first(state):
    return {"steps": ["first"]}


def slow(name):
    def node(state):
        print(f"SLOW_STARTED {name}", flush=True)
        time.sleep(SLOW)  # blocks a worker thread, like a hung HTTP call
        return {"steps": [name]}
    return node


b = StateGraph(S)
b.add_node("first", first)
b.add_node("a", slow("a"))
b.add_node("b", slow("b"))
b.add_edge(START, "first")
b.add_edge("first", "a")
b.add_edge("first", "b")
b.add_edge("a", END)
b.add_edge("b", END)
graph = b.compile(checkpointer=SqliteSaver(sqlite3.connect(sys.argv[1], check_same_thread=False)))

resume = len(sys.argv) > 3
out = run_interactive(graph, sys.argv[2], None if resume else "Acme")
print("FINAL_STEPS", sorted(out.get("steps", [])), flush=True)
