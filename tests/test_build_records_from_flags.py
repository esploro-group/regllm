"""Tests ensuring regllm build rejects generation-only flags with --records-from."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from regllm.cli import main


@pytest.mark.parametrize(
    ("flag", "value"),
    [("--templates", "definition"), ("--max-items", "1"), ("--max-items", "3")],
)
def test_import_rejects_template_options_before_reading_inputs(flag, value, tmp_path, capsys):
    out = tmp_path / "out"
    args = ["build", "missing", "--records-from", "missing", flag, value, "-o", str(out)]
    assert main(args) == 1
    err = capsys.readouterr().err
    assert flag in err and "--records-from" in err
    assert not out.exists()


def test_build_records_from_rejects_llm_model_and_closed_book(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "doc.txt").write_text("Section 1. Sample text.", encoding="utf-8")
    records = tmp_path / "records.jsonl"
    records.write_text("", encoding="utf-8")
    out = tmp_path / "out"

    rc = main(
        [
            "build",
            str(corpus),
            "--records-from",
            str(records),
            "--llm-model",
            "no-such-model",
            "--closed-book",
            "-o",
            str(out),
        ]
    )
    assert rc != 0
    err = capsys.readouterr().err
    assert "--llm-model" in err
    assert "--closed-book" in err
    assert "--records-from" in err


def test_build_records_from_rejects_llm_max_failures(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    records = tmp_path / "records.jsonl"
    records.write_text("", encoding="utf-8")
    out = tmp_path / "out"

    rc = main(
        [
            "build",
            str(corpus),
            "--records-from",
            str(records),
            "--llm-max-failures",
            "2",
            "-o",
            str(out),
        ]
    )
    assert rc != 0
    err = capsys.readouterr().err
    assert "--llm-max-failures" in err
    assert "--records-from" in err


def test_build_llm_max_failures_requires_llm_model(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    out = tmp_path / "out"

    rc = main(["build", str(corpus), "--llm-max-failures", "2", "-o", str(out)])
    assert rc != 0
    err = capsys.readouterr().err
    assert "--llm-max-failures requires --llm-model" in err


def test_build_records_from_rejects_same_output_dir(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    ext = tmp_path / "ext"
    shutil.copytree(repo_root / "tests" / "fixtures" / "external", ext)
    before = {p.relative_to(ext): p.read_bytes() for p in ext.rglob("*") if p.is_file()}

    rc = main(
        [
            "build",
            str(repo_root / "examples" / "corpus"),
            "--records-from",
            str(ext),
            "-o",
            str(ext),
        ]
    )
    assert rc == 1
    assert "--records-from" in capsys.readouterr().err
    after = {p.relative_to(ext): p.read_bytes() for p in ext.rglob("*") if p.is_file()}
    assert after == before
