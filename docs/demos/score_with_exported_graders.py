"""Score the same answers with four exported graders, through each service's own entry point.

Used by docs/demos/04-same-score-everywhere.md. It reads the files that
`regllm export` wrote and never imports regllm, so it shows what each service
would compute when it runs the grader:

    uv run python -I docs/demos/score_with_exported_graders.py out/demo/exports \
        examples/try/predictions.jsonl

The exports must come from the same records the predictions answer
(the eval split goes to validation.jsonl or eval.jsonl). Nothing is uploaded:
every grader runs here, on this machine. Standard library only.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path


def load(path: Path, name: str):
    """Import one exported grader file as a module."""
    sys.path.insert(0, str(path.parent))  # the Bedrock handler imports its sibling file
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module  # dataclasses look the module up while it loads
        spec.loader.exec_module(module)
    finally:
        sys.path.pop(0)
    return module


def rows(path: Path, id_of) -> dict[str, dict]:
    with path.open(encoding="utf-8") as fh:
        return {id_of(row): row for row in map(json.loads, fh)}


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    exports, predictions = Path(argv[0]), Path(argv[1])
    with predictions.open(encoding="utf-8") as fh:
        answers = {row["id"]: row["answer"] for row in map(json.loads, fh)}

    azure = load(exports / "azure-foundry-rft" / "grader.py", "azure_grader")
    azure_rows = rows(exports / "azure-foundry-rft" / "validation.jsonl", lambda r: r["regllm_id"])
    bedrock = load(exports / "bedrock-rft" / "lambda_grader" / "handler.py", "bedrock_handler")
    bedrock_rows = rows(exports / "bedrock-rft" / "validation.jsonl", lambda r: r["id"])
    vertex = load(exports / "vertex-gemini-rlft" / "reward.py", "vertex_reward")
    vertex_rows = rows(
        exports / "vertex-gemini-rlft" / "validation.jsonl",
        lambda r: r["references"]["regllm_id"],
    )
    trl = load(exports / "trl-grpo" / "reward.py", "trl_reward")
    trl_rows = rows(exports / "trl-grpo" / "eval.jsonl", lambda r: r["regllm_id"])

    def azure_score(rid, answer):
        # Azure AI Foundry python grader: grade(sample, item) -> float
        return azure.grade({"output_text": answer}, azure_rows[rid])

    def bedrock_score(rid, answer):
        # Bedrock RFT reward Lambda: a list of samples in, one result per sample out
        row = bedrock_rows[rid]
        sample = {
            "id": rid,
            "messages": row["messages"] + [{"role": "assistant", "content": answer}],
            "metadata": {"reference_answer": row["reference_answer"], "task_id": rid},
        }
        return bedrock.lambda_handler([sample])[0]["aggregate_reward_score"]

    def vertex_score(rid, answer):
        # Vertex AI RLFT code execution reward: evaluate(example, response) -> float
        return vertex.evaluate(vertex_rows[rid], answer)

    def trl_score(rid, answer):
        # TRL GRPO reward function: one score per completion, columns as keyword arguments
        row = trl_rows[rid]
        return trl.regllm_reward(
            [answer], reference=[row["reference"]], citations=[row["citations"]], task=[row["task"]]
        )[0]

    graders = {
        "azure": azure_score,
        "bedrock": bedrock_score,
        "vertex": vertex_score,
        "trl": trl_score,
    }
    print(f"{'record':36}" + "".join(f"{name:>9}" for name in graders))
    totals = dict.fromkeys(graders, 0.0)
    disagreements = 0
    for rid, answer in answers.items():
        scores = {name: fn(rid, answer) for name, fn in graders.items()}
        for name, value in scores.items():
            totals[name] += value
        if len(set(scores.values())) != 1:
            disagreements += 1
        print(f"{rid:36}" + "".join(f"{v:9.3f}" for v in scores.values()))
    n = len(answers)
    print(f"{'mean':36}" + "".join(f"{totals[name] / n:9.3f}" for name in graders))
    if disagreements:
        print(f"{disagreements} of {n} answers got different scores from different graders")
        return 1
    print(f"all four graders gave the same score to each of the {n} answers")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
