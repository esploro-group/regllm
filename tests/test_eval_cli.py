import json
from pathlib import Path
from typing import Any, Literal

import pytest

from regllm.cli import _prediction_rows, main
from regllm.errors import RegllmError
from regllm.evaluate import ANSWER_KEYS, ID_KEYS, evaluate
from regllm.export.preference import reverse_verdict
from regllm.graders import grade
from regllm.schema import read_records


@pytest.fixture
def built(examples_dir: Path, tmp_path: Path):
    out = tmp_path / "build"
    assert main(["build", str(examples_dir), "-o", str(out)]) == 0
    return out


@pytest.mark.parametrize("indent", [None, 2], ids=["one-line", "pretty-printed"])
@pytest.mark.parametrize("bom", [False, True], ids=["without-bom", "with-bom"])
def test_prediction_rows_accepts_json_arrays(tmp_path: Path, bom: bool, indent: None | Literal[2]):
    rows = [
        {"id": "record-1", "answer": "First answer"},
        {"id": "record-2", "answer": "Second answer"},
    ]
    path = tmp_path / "predictions.json"
    content = json.dumps(rows, indent=indent).encode("utf-8")

    if bom:
        content = b"\xef\xbb\xbf" + content

    path.write_bytes(content)

    assert list(_prediction_rows(path)) == rows


@pytest.mark.parametrize("bom", [False, True], ids=["without-bom", "with-bom"])
def test_prediction_rows_accepts_single_pretty_printed_object(tmp_path: Path, bom: bool):
    row = {"id": "record-1", "answer": "Yes. ..."}
    path = tmp_path / "predictions.json"
    content = json.dumps(row, indent=2).encode("utf-8")
    if bom:
        content = b"\xef\xbb\xbf" + content
    path.write_bytes(content)

    assert list(_prediction_rows(path)) == [row]


def test_prediction_rows_accepts_single_one_line_object(tmp_path: Path):
    row = {"id": "record-1", "answer": "Yes. ..."}
    path = tmp_path / "predictions.json"
    path.write_text(json.dumps(row), encoding="utf-8")

    assert list(_prediction_rows(path)) == [row]


def test_prediction_rows_accepts_two_line_jsonl_in_json_file(tmp_path: Path):
    rows = [
        {"id": "record-1", "answer": "First answer"},
        {"id": "record-2", "answer": "Second answer"},
    ]
    path = tmp_path / "predictions.json"
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")

    assert list(_prediction_rows(path)) == rows


def test_integrations_doc_lists_eval_keys():
    doc = (Path(__file__).resolve().parents[1] / "docs" / "integrations.md").read_text(
        encoding="utf-8"
    )
    missing = [key for key in (*ID_KEYS, *ANSWER_KEYS) if f"`{key}`" not in doc]
    assert missing == []


def test_evaluate_matches_grader(built: Any):
    records = read_records(built / "records.jsonl")
    evals = [r for r in records if r.split == "eval"]
    preds = [{"id": r.id, "answer": r.reference} for r in evals]
    report = evaluate(records, preds)
    assert report.scored == len(evals) and report.missing == 0
    assert report.overall["score"] == round(
        sum(grade(r, r.reference).score for r in evals) / len(evals), 4
    )
    assert set(report.by_task) == {r.task for r in evals}
    assert report.by_task["qa"]["verdict"] is None
    assert report.by_task["compliance_check"]["verdict"] == 1.0


@pytest.mark.parametrize("id_key", ID_KEYS)
@pytest.mark.parametrize("answer_key", ANSWER_KEYS)
def test_evaluate_accepts_every_id_and_answer_key(built: Any, id_key: str, answer_key: str) -> None:
    records = read_records(built / "records.jsonl")
    record = next(r for r in records if r.split == "eval")
    report = evaluate(records, [{id_key: record.id, answer_key: record.reference}])
    assert report.scored == 1
    assert report.overall["score"] == 1.0


def test_evaluate_skips_null_answer_key(built: Any):
    records = read_records(built / "records.jsonl")
    record = next(r for r in records if r.split == "eval")
    report = evaluate(records, [{"id": record.id, "answer": None, "output": record.reference}])
    assert report.scored == 1
    assert report.overall["score"] == 1.0


def test_evaluate_accepts_single_chat_message_dict(built: Any):
    records = read_records(built / "records.jsonl")
    record = next(r for r in records if r.split == "eval")
    plain = evaluate(records, [{"id": record.id, "answer": record.reference}])
    chat = evaluate(
        records, [{"id": record.id, "answer": {"role": "assistant", "content": record.reference}}]
    )
    assert chat.overall["score"] == plain.overall["score"]


@pytest.mark.parametrize("as_list", [False, True], ids=["object", "list"])
def test_evaluate_accepts_content_parts(built: Any, as_list: bool):
    records = read_records(built / "records.jsonl")
    record = next(r for r in records if r.split == "eval" and r.task == "compliance_check")
    plain = evaluate(records, [{"id": record.id, "answer": record.reference}])
    assert plain.overall["verdict"] == 1.0

    part = {"type": "text", "text": record.reference}
    answer = [part] if as_list else part
    wrapped = evaluate(records, [{"id": record.id, "answer": answer}])
    assert wrapped.overall == plain.overall


def overall_for_answer(built, make_answer):
    """Overall scores when one qa record is answered with ``make_answer(record)``."""
    records = read_records(built / "records.jsonl")
    record = next(r for r in records if r.split == "eval" and r.task == "qa")
    return evaluate(records, [{"id": record.id, "answer": make_answer(record)}]).overall


def test_evaluate_ignores_the_prompt_in_a_chat_answer(built: Any):
    chat = overall_for_answer(
        built,
        lambda r: [
            {"role": "user", "content": r.prompt},
            {"role": "assistant", "content": "I do not know."},
        ],
    )
    assert chat == overall_for_answer(built, lambda r: "I do not know.")


def test_evaluate_scores_the_last_of_two_assistant_turns(built: Any):
    chat = overall_for_answer(
        built,
        lambda r: [
            {"role": "user", "content": r.prompt},
            {"role": "assistant", "content": r.reference},
            {"role": "user", "content": "Are you sure?"},
            {"role": "assistant", "content": "I do not know."},
        ],
    )
    assert chat == overall_for_answer(built, lambda r: "I do not know.")


def test_evaluate_scores_a_chat_without_an_assistant_turn_as_empty(built: Any):
    chat = overall_for_answer(built, lambda r: [{"role": "user", "content": r.prompt}])
    assert chat == overall_for_answer(built, lambda r: "")


def test_evaluate_rejects_bad_predictions(built: Any):
    records = read_records(built / "records.jsonl")
    with pytest.raises(RegllmError, match="not in the records"):
        evaluate(records, [{"id": "nope", "answer": "x"}])
    with pytest.raises(RegllmError, match="no answer field"):
        evaluate(records, [{"id": records[0].id}])
    with pytest.raises(RegllmError, match="duplicate"):
        evaluate(records, [{"id": records[0].id, "answer": "a"}] * 2)
    with pytest.raises(RegllmError, match="no predictions"):
        evaluate(records, [])


def test_cli_export_then_eval(built: Any, tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    out = tmp_path / "trl"
    assert main(["export", str(built), "--to", "trl-grpo", "-o", str(out)]) == 0
    assert "reward.py" in capsys.readouterr().out
    records = read_records(built / "records.jsonl")
    evals = [r for r in records if r.split == "eval"]
    preds = tmp_path / "preds.jsonl"
    preds.write_text(
        "\n".join(json.dumps({"id": r.id, "output": r.reference}) for r in evals[:-1]) + "\n"
    )
    assert main(["eval", str(preds), "--records", str(built)]) == 0
    text = capsys.readouterr().out
    assert "score" in text and "all" in text and "1 records" in text
    assert main(["eval", str(preds), "--records", str(built), "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["scored"] == len(evals) - 1 and data["missing"] == 1


def test_cli_export_errors(built: Any, tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    rc = main(["export", str(built), "--to", "bedrock-rft", "-o", str(tmp_path / "b")])
    assert rc == 1
    assert "--ignore-limits" in capsys.readouterr().err
    rc = main(
        ["export", str(built), "--to", "bedrock-rft", "-o", str(tmp_path / "b"), "--ignore-limits"]
    )
    assert rc == 0
    with pytest.raises(SystemExit):
        main(["export", str(built), "--to", "cohere", "-o", str(tmp_path / "c")])


def test_eval_verdict_gate_flag(built: Any, tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    records = read_records(built / "records.jsonl")
    record = next(r for r in records if r.task == "compliance_check")
    preds = tmp_path / "preds.jsonl"
    preds.write_text(
        json.dumps({"id": record.id, "answer": reverse_verdict(record.reference)}), encoding="utf-8"
    )
    args = ["eval", str(preds), "--records", str(built), "--json"]
    scores = []
    for flags in ([], ["--verdict-gate"]):
        capsys.readouterr()
        assert main([*args, *flags]) == 0
        scores.append(json.loads(capsys.readouterr().out)["overall"]["score"])
    assert scores == [0.6, 0.0]


@pytest.mark.parametrize("flags", [[], ["--json"]], ids=["table", "json"])
def test_eval_fail_under(
    built: Any,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    flags: list[str],
) -> None:
    records = read_records(built / "records.jsonl")
    record = next(r for r in records if r.task == "compliance_check")
    preds = tmp_path / "preds.jsonl"
    args = ["eval", str(preds), "--records", str(built), "--verdict-gate", *flags]
    capsys.readouterr()

    preds.write_text(json.dumps({"id": record.id, "answer": record.reference}), encoding="utf-8")
    for threshold in ("0.9", "1"):
        assert main([*args, "--fail-under", threshold]) == 0
        assert not capsys.readouterr().err

    preds.write_text(
        json.dumps({"id": record.id, "answer": reverse_verdict(record.reference)}), encoding="utf-8"
    )
    assert main(args) == 0
    default = capsys.readouterr()
    assert not default.err
    assert main([*args, "--fail-under", "0"]) == 0
    assert capsys.readouterr() == default

    assert main([*args, "--fail-under", "0.5"]) == 1
    failed = capsys.readouterr()
    assert failed.out == default.out
    assert failed.err == "regllm: score 0.0 is below --fail-under 0.5\n"
    if "--json" in flags:
        assert json.loads(failed.out)["overall"]["score"] == 0.0


@pytest.mark.parametrize("threshold", ["-0.1", "1.5", "nan", "inf", "-inf"])
def test_eval_fail_under_invalid(
    built: Any,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    threshold: str,
) -> None:
    capsys.readouterr()
    # Invalid thresholds fail before opening or scoring prediction data.
    assert (
        main(
            [
                "eval",
                str(tmp_path / "missing.jsonl"),
                "--records",
                str(built),
                f"--fail-under={threshold}",
            ]
        )
        == 1
    )
    output = capsys.readouterr()
    assert not output.out
    assert (
        f"regllm: error: --fail-under must be a number from 0 to 1, got {threshold}" in output.err
    )


def test_export_verdict_gate_flag(built: Any, tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    out = tmp_path / "grpo"
    args = ["export", str(built), "--verdict-gate"]
    assert main([*args, "--to", "trl-grpo", "-o", str(out)]) == 0
    assert "VERDICT_GATE = True" in (out / "reward.py").read_text(encoding="utf-8")
    assert main([*args, "--to", "trl-sft", "-o", str(tmp_path / "sft")]) == 1
    assert "target trl-sft writes no grader" in capsys.readouterr().err


def test_eval_explicit_label_verdict_gate_flag(
    built: Any, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from regllm.schema import write_jsonl

    records = read_records(built / "records.jsonl")
    record = next(r for r in records if r.task == "compliance_check")
    body = f" See {record.citations[0]} for the evidence."
    record.reference = "Escalate." + body
    record.metadata.update(labels=["approve", "reject", "escalate"], expected_label="escalate")
    record_file = tmp_path / "labels.jsonl"
    write_jsonl(record_file, [record])
    preds = tmp_path / "preds.jsonl"
    preds.write_text(json.dumps({"id": record.id, "answer": "Approve." + body}), encoding="utf-8")
    args = ["eval", str(preds), "--records", str(record_file), "--json"]
    capsys.readouterr()
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)["overall"]["score"] > 0
    assert main([*args, "--verdict-gate"]) == 0
    assert json.loads(capsys.readouterr().out)["overall"]["score"] == 0


def test_serum_battery_and_scorecard(
    built: Any, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "serum"
    assert main(["export", str(built), "--to", "serum-battery", "-o", str(out)]) == 0
    records = read_records(built / "records.jsonl")
    probes = json.loads((out / "battery.json").read_text(encoding="utf-8"))["probes"]
    assert [p["id"] for p in probes] == [r.id for r in records if r.split == "eval"]

    scorecard = tmp_path / "scorecard.json"
    results = [{"probe_id": p["id"], "response": p["expected_output"]} for p in probes]
    scorecard.write_text(json.dumps({"probe_results": results}, indent=2), encoding="utf-8")

    capsys.readouterr()
    assert main(["eval", str(scorecard), "--records", str(built), "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["scored"] == len(probes)
    assert report["overall"]["score"] == 1.0

    # Verify BOM-prefixed probe_results scorecards are supported.
    bom_scorecard = tmp_path / "bom_scorecard.json"
    bom_scorecard.write_text(
        "\ufeff" + json.dumps({"probe_results": results}, indent=2),
        encoding="utf-8",
    )

    assert main(["eval", str(bom_scorecard), "--records", str(built), "--json"]) == 0
    bom_report = json.loads(capsys.readouterr().out)
    assert bom_report["scored"] == len(probes)
    assert bom_report["overall"]["score"] == 1.0


def test_invalid_utf8_json_predictions_name_the_file_and_line(tmp_path):
    path = tmp_path / "predictions.json"
    path.write_bytes(b'[\n  {"answer": "bad \xff"}\n]')
    with pytest.raises(RegllmError) as exc:
        list(_prediction_rows(path))
    assert f"{path}:2:" in str(exc.value)
    assert "UTF-8" in str(exc.value)
