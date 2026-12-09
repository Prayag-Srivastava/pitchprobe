"""
Run the PitchProbe eval set (Part 10).

    python -m evals.run_evals                  # all examples, local scoring
    python -m evals.run_evals --limit 2        # quick smoke run
    python -m evals.run_evals --judge          # add LLM-as-judge memo grading
    python -m evals.run_evals --langsmith      # upload dataset + results to LangSmith

Each example is a REAL end-to-end run (Groq + Tavily calls, roughly 25-40 LLM
calls per startup), with the approval gate off. Results are written to
evals/results/<timestamp>.json and summarised in the terminal.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from evals.evaluators import ALL_EVALUATORS, as_langsmith_evaluator, llm_judge, score_run

HERE = Path(__file__).resolve().parent
DATASET = json.loads((HERE / "dataset.json").read_text())
LS_DATASET_NAME = "pitchprobe-evals"


def jsonable(value):
    from pydantic import BaseModel

    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, dict):
        return {k: jsonable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [jsonable(v) for v in value]
    return value


def run_one(graph, startup_name: str) -> dict:
    from pitchprobe.middleware.cost import CostTracker
    from pitchprobe.observability.tracing import run_config

    tracker = CostTracker()
    cfg = run_config(startup_name, tracker=tracker, tags=["eval"])
    from pitchprobe.graph.runner import run_to_end

    with tracker:
        out = run_to_end(graph, {"startup_name": startup_name}, cfg)  # Ctrl+C stops at once
    out = jsonable(out)
    out["usage"] = tracker.summary()
    return out


def run_local(limit: int | None, judge: bool) -> None:
    from pitchprobe.graph.builder import build_graph

    graph = build_graph(with_approval=False, with_review=True)
    evaluators = ALL_EVALUATORS + ([llm_judge] if judge else [])
    rows = []
    for ex in DATASET[:limit]:
        print(f"\n▶ {ex['startup_name']} ...", flush=True)
        t0 = time.time()
        try:
            out = run_one(graph, ex["startup_name"])
            scores = score_run(out, ex, evaluators)
        except Exception as e:
            out, scores = {"error": repr(e)}, {}
        rows.append({"example": ex, "seconds": round(time.time() - t0, 1), "scores": scores,
                     "outputs": out})
        for k, r in scores.items():
            print(f"   {k:<30} {r['score']!s:<6} {r['comment']}")

    keys = sorted({k for r in rows for k in r["scores"]})
    print("\n=== Averages ===")
    for k in keys:
        vals = [r["scores"][k]["score"] for r in rows if k in r["scores"] and r["scores"][k]["score"] is not None]
        if vals:
            print(f"   {k:<30} {sum(vals) / len(vals):.2f}  (n={len(vals)})")
    total_cost = sum((r["outputs"].get("usage") or {}).get("total_cost_usd", 0) for r in rows)
    print(f"   total cost: ${total_cost:.4f}")

    out_dir = HERE / "results"
    out_dir.mkdir(exist_ok=True)
    path = out_dir / f"{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps(rows, indent=1, default=str))
    print(f"\nSaved {path}")


def run_langsmith(limit: int | None, judge: bool) -> None:
    from langsmith import Client, evaluate

    from pitchprobe.graph.builder import build_graph

    client = Client()
    if not client.has_dataset(dataset_name=LS_DATASET_NAME):
        ds = client.create_dataset(LS_DATASET_NAME, description="PitchProbe end-to-end evals")
        client.create_examples(
            dataset_id=ds.id,
            inputs=[{"startup_name": ex["startup_name"]} for ex in DATASET],
            outputs=[ex for ex in DATASET],
        )
    graph = build_graph(with_approval=False, with_review=True)
    evaluators = [as_langsmith_evaluator(f) for f in ALL_EVALUATORS + ([llm_judge] if judge else [])]
    evaluate(
        lambda inputs: run_one(graph, inputs["startup_name"]),
        data=client.list_examples(dataset_name=LS_DATASET_NAME, limit=limit),
        evaluators=evaluators,
        experiment_prefix="pitchprobe-six-agent",
        max_concurrency=1,  # Groq rate limits
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--judge", action="store_true", help="add the LLM-as-judge evaluator")
    ap.add_argument("--langsmith", action="store_true", help="run as a LangSmith experiment")
    args = ap.parse_args()
    try:
        (run_langsmith if args.langsmith else run_local)(args.limit, args.judge)
    except KeyboardInterrupt:
        import os

        print("\n⏹  Evals stopped (Ctrl+C).", flush=True)
        os._exit(130)  # don't wait for in-flight LLM calls in worker threads


if __name__ == "__main__":
    main()
