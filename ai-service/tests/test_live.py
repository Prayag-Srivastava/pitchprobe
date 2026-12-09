"""Live smoke tests: real Groq/Tavily calls. Run with `pytest --live -m live`."""

import pytest


@pytest.mark.live
def test_code_executor_tool_via_llm():
    from pitchprobe.tools.code_executor import execute_python

    assert execute_python.invoke({"code": "2**10"}) == "1024"


@pytest.mark.live
def test_end_to_end_review_loop():
    from evals.evaluators import score_run
    from evals.run_evals import DATASET, run_one
    from pitchprobe.graph.builder import build_graph

    example = next(ex for ex in DATASET if ex["startup_name"] == "Theranos")
    out = run_one(build_graph(with_approval=False), example["startup_name"])
    scores = score_run(out, example)
    assert scores["structured_output_valid"]["score"] == 1
    assert scores["memo_has_sections"]["score"] >= 0.75
