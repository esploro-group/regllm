import json
import subprocess
import sys

import pytest

import regllm.pipeline as pipeline
from regllm.checks import CheckFailure, CheckReport
from regllm.cli import main
from regllm.errors import EmptyOutputError
from regllm.generate import TemplateConfig
from regllm.pipeline import BuildConfig, assign_splits, build
from regllm.schema import read_provisions, read_records
from regllm.sources import LocalTextAdapter


def test_build_examples_end_to_end(examples_dir, tmp_path):
    result = build([LocalTextAdapter(examples_dir)], out_dir=tmp_path)
    records = read_records(tmp_path / "records.jsonl")
    provisions = read_provisions(tmp_path / "provisions.jsonl")
    assert records and len(records) == len(result.records)
    assert {p.citation for p in provisions} >= {c for r in records for c in r.citations}
    assert {r.split for r in records} == {"train", "eval"}


def test_splits_hold_out_whole_provisions(examples_dir):
    result = build([LocalTextAdapter(examples_dir)])
    train = {c for r in result.records if r.split == "train" for c in r.citations}
    evals = {c for r in result.records if r.split == "eval" for c in r.citations}
    assert train and evals
    assert not train & evals


def test_assign_splits_rejects_bad_fraction(examples_dir):
    with pytest.raises(ValueError):
        assign_splits([], 1.5)


def test_empty_source_fails_loudly(tmp_path):
    with pytest.raises(EmptyOutputError, match="no provisions"):
        build([LocalTextAdapter(tmp_path)])


def test_no_generated_records_fails_loudly(tmp_path):
    (tmp_path / "p.md").write_text(
        "---\njurisdiction: US\nregulator: R\ninstrument: I\nprovision_id: X\ntitle: T\n"
        "source_url: https://www.ecfr.gov/x\nsource_licence: Public domain\n---\nReserved\n"
    )
    config = BuildConfig(templates=TemplateConfig(templates=("definition",)))
    with pytest.raises(EmptyOutputError, match="no records were generated"):
        build([LocalTextAdapter(tmp_path)], config)


def test_all_rejected_fails_loudly(examples_dir, monkeypatch):
    def reject_all(records, provisions):
        return CheckReport(failed=[(r, [CheckFailure("grounded", "forced")]) for r in records])

    monkeypatch.setattr(pipeline, "run_checks", reject_all)
    with pytest.raises(EmptyOutputError, match="failed the heuristic checks"):
        build([LocalTextAdapter(examples_dir)])


def test_cli_build_validate_stats(examples_dir, tmp_path, capsys):
    out = tmp_path / "out"
    assert main(["build", str(examples_dir), "-o", str(out)]) == 0
    assert "records:" in capsys.readouterr().out
    assert main(["validate", str(out)]) == 0
    assert "with provisions" in capsys.readouterr().out
    assert main(["stats", str(out / "records.jsonl"), "--json"]) == 0
    stats = json.loads(capsys.readouterr().out)
    assert stats["records"] > 0
    assert stats["by_generator"] == {"template": stats["records"]}
    assert stats["by_jurisdiction"] == {"US": stats["records"]}


def test_cli_validate_flags_bad_record(examples_dir, tmp_path, capsys):
    out = tmp_path / "out"
    main(["build", str(examples_dir), "-o", str(out)])
    path = out / "records.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[0]["reference"] = "See [detailed analysis] for the answer."
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    capsys.readouterr()
    assert main(["validate", str(path)]) == 1
    assert "no_placeholders" in capsys.readouterr().err


def test_cli_build_empty_dir_exits_nonzero(tmp_path, capsys):
    assert main(["build", str(tmp_path), "-o", str(tmp_path / "out")]) == 1
    assert "no provisions" in capsys.readouterr().err
    assert not (tmp_path / "out" / "records.jsonl").exists()


@pytest.mark.parametrize("limit", ["-1", "0"])
def test_cli_build_rejects_non_positive_max_items(examples_dir, tmp_path, capsys, limit):
    out = tmp_path / "out"
    assert main(["build", str(examples_dir), "-o", str(out), "--max-items", limit]) == 1
    assert f"max_items_per_template must be an integer of at least 1, got {limit}" in (
        capsys.readouterr().err
    )
    assert not (out / "records.jsonl").exists()


def test_cli_build_rejects_empty_templates(examples_dir, tmp_path, capsys):
    out = tmp_path / "out"
    assert main(["build", str(examples_dir), "-o", str(out), "--templates", ","]) == 1
    assert "at least one template" in capsys.readouterr().err
    assert not (out / "records.jsonl").exists()


def test_cli_validate_empty_file_exits_nonzero(tmp_path, capsys):
    path = tmp_path / "records.jsonl"
    path.write_text("")
    assert main(["validate", str(path)]) == 1
    assert "no records" in capsys.readouterr().err


def test_console_entry_point_runs(examples_dir, tmp_path):
    proc = subprocess.run(
        [
            sys.executable,
            "-I",
            "-m",
            "regllm",
            "build",
            str(examples_dir),
            "-o",
            str(tmp_path / "out"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    proc = subprocess.run(
        [
            sys.executable,
            "-I",
            "-m",
            "regllm",
            "build",
            str(tmp_path / "x"),
            "-o",
            str(tmp_path / "o2"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    assert "error" in proc.stderr


def test_stats_rejects_non_object_metadata(examples_dir, tmp_path, capsys):
    out = tmp_path / "out"
    assert main(["build", str(examples_dir), "-o", str(out)]) == 0
    record = json.loads((out / "records.jsonl").read_text().splitlines()[0])
    record["metadata"] = None
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps(record) + "\n")
    assert main(["stats", str(bad)]) == 1
    assert "metadata must be a JSON object" in capsys.readouterr().err
