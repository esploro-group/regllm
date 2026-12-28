"""The walkthroughs in docs/demos keep working offline.

scripts/demo.sh runs demos 1 to 3 in CI. This file covers what that script
does not: the fictional provisions of demo 2, the grader comparison of demo 4
and the answer trace of demo 5.
"""

import importlib.util
import json
import sys

import pytest

from regllm.cli import main
from tests.conftest import ROOT

DEMOS = ROOT / "docs" / "demos"
PREDICTIONS = ROOT / "examples" / "try" / "predictions.jsonl"
GRADER_TARGETS = ("azure-foundry-rft", "bedrock-rft", "vertex-gemini-rlft", "trl-grpo")


def load_helper(name="score_with_exported_graders"):
    path = DEMOS / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_every_demo_is_indexed():
    index = (DEMOS / "README.md").read_text(encoding="utf-8")
    pages = sorted(p.name for p in DEMOS.glob("0*.md"))
    assert len(pages) == 5
    for page in pages:
        assert f"({page})" in index, page


def test_fictional_rules_build(tmp_path, capsys):
    out = tmp_path / "my-rules"
    assert main(["build", str(DEMOS / "fictional-rules"), "-o", str(out)]) == 0
    assert main(["validate", str(out)]) == 0
    records = [json.loads(line) for line in (out / "records.jsonl").read_text().splitlines()]
    assert {r["metadata"]["jurisdiction"] for r in records} == {"ZZ"}
    assert {r["split"] for r in records} == {"train", "eval"}
    capsys.readouterr()


def test_exported_graders_match_regllm_eval(tmp_path, capsys):
    records = tmp_path / "records"
    exports = tmp_path / "exports"
    assert main(["build", str(ROOT / "examples" / "corpus"), "-o", str(records)]) == 0
    for target in GRADER_TARGETS:
        args = ["export", str(records), "--to", target, "-o", str(exports / target)]
        assert main([*args, "--ignore-limits"]) == 0, target
    capsys.readouterr()

    assert main(["eval", str(PREDICTIONS), "--records", str(records), "--json"]) == 0
    overall = json.loads(capsys.readouterr().out)["overall"]["score"]

    before = set(sys.modules)
    try:
        assert load_helper().main([str(exports), str(PREDICTIONS)]) == 0
    finally:
        for name in set(sys.modules) - before:
            del sys.modules[name]
    lines = capsys.readouterr().out.splitlines()
    means = lines[-2].split()
    assert means[0] == "mean"
    assert means[1:] == [f"{overall:.3f}"] * 4
    assert lines[-1] == "all four graders gave the same score to each of the 11 answers"


def test_scope_caveat_example_still_scores_high(tmp_path, capsys):
    """Demo 4 shows a wrong answer that uses the right words scoring well."""
    page = (DEMOS / "04-same-score-everywhere.md").read_text(encoding="utf-8")
    row = page.split("cat > out/demo/tricky.jsonl <<'EOF'\n", 1)[1].split("\nEOF", 1)[0]
    predictions = tmp_path / "tricky.jsonl"
    predictions.write_text(row + "\n", encoding="utf-8")
    records = tmp_path / "records"
    assert main(["build", str(ROOT / "examples" / "corpus"), "-o", str(records)]) == 0
    capsys.readouterr()
    assert main(["eval", str(predictions), "--records", str(records), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["overall"]["score"] == 0.7766


def test_trace_an_answer_offline(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("REGLLM_OFFLINE", "1")
    out = tmp_path / "fictional"
    assert main(["build", str(DEMOS / "fictional-rules"), "-o", str(out)]) == 0
    capsys.readouterr()
    trace = load_helper("trace_answer")
    record_id = "qa-96248b960413d775"
    trace.main([str(out), record_id])
    output = capsys.readouterr().out
    assert f"Record: {record_id}" in output
    assert "Answer: Under NCR 4.3" in output
    assert "Score: 0.750  Citation: 1.000  Grounding: 0.500" in output
    assert "Source: NCR 4.3 (Complaint records)" in output
    assert "A firm must keep a record of each complaint" in output.split("Source:")[1]
    assert "Hash matches: sha256:" in output
    page = (DEMOS / "05-trace-an-answer.md").read_text(encoding="utf-8")
    assert output.strip() in page

    trace.main([str(out), "comparison-49b858e6ed6ed587"])
    comparison = capsys.readouterr().out
    assert "Source: NCR 4.2 (Final response)" in comparison
    assert "Source: NCR 4.3 (Complaint records)" in comparison
    assert comparison.count("Hash matches:") == 2

    # A change in the cited text must invalidate the stored hash.
    path = out / "provisions.jsonl"
    text = path.read_text(encoding="utf-8")
    path.write_text(text.replace("five years", "six years"), encoding="utf-8")
    with pytest.raises(SystemExit):
        trace.main([str(out), record_id])
    assert "provenance mismatch for NCR 4.3" in capsys.readouterr().err
