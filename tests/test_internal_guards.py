"""Tests for internal-only position and data-leakage guards (#54)."""

from __future__ import annotations

import json
import logging
import traceback
from pathlib import Path
from typing import Any

import pytest

from regllm.cli import main
from regllm.errors import RegllmError
from regllm.export import TARGETS, ExportError, export
from regllm.export.base import INTERNAL_EXPORT_README_LINE, PROVENANCE_FILE
from regllm.generate.llm import LLMGenerator
from regllm.schema import INTERNAL_POSITION, POSITIONS, Record, strictest_position, write_jsonl
from tests.conftest import make_provision

CANARY = "SECRET_FIRM_OPINION_CANARY_94827_DO_NOT_LEAK"


def _internal_record(
    *,
    rec_id: str = "internal-rec-1",
    doc_id: str = "firm-memo-2027-01",
    canary: str = CANARY,
    split: str = "train",
    broken_provenance: bool = False,
) -> Record:
    prov_hash = "sha256:" + ("0" * 64 if broken_provenance else "a" * 64)
    return Record(
        id=rec_id,
        task="qa",
        messages=[
            {"role": "system", "content": "Answer compliance questions."},
            {"role": "user", "content": f"What does internal memo {doc_id} say?"},
        ],
        reference=f"Internal guidance: {canary}.",
        citations=[doc_id],
        provenance={doc_id: prov_hash},
        generator="template",
        split=split,
        metadata={
            "position": INTERNAL_POSITION,
            "doc_id": doc_id,
            "source_urls": [f"file:///internal/memos/{canary}.md"],
        },
    )


def test_internal_only_is_strictest_position() -> None:
    assert INTERNAL_POSITION in POSITIONS
    assert POSITIONS[-1] == INTERNAL_POSITION
    assert strictest_position(["ships", "user-files", INTERNAL_POSITION]) == INTERNAL_POSITION


def test_export_refuses_internal_by_default_and_marks_readme(tmp_path: Path) -> None:
    records = [
        _internal_record(split="train"),
        _internal_record(rec_id="internal-rec-2", split="eval"),
    ]

    for target_name in sorted(TARGETS):
        out = tmp_path / f"blocked-{target_name}"
        with pytest.raises(ExportError, match="--include-internal"):
            export(records, target_name, out, ignore_limits=True)
        assert not (out / PROVENANCE_FILE).exists()

    allowed_out = tmp_path / "allowed"
    export(records, "openai-compatible-sft", allowed_out, ignore_limits=True, include_internal=True)
    readme_first_line = (allowed_out / "README.md").read_text(encoding="utf-8").splitlines()[0]
    assert readme_first_line == INTERNAL_EXPORT_README_LINE
    assert "internal material" in readme_first_line.lower()
    assert "firm's own environment" in readme_first_line.lower()


def test_model_step_refuses_internal_without_flag_and_prints_endpoint(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("OPENAI_API_BASE", "http://127.0.0.1:49999/v1")
    http_calls: list[dict[str, Any]] = []

    def stub_completion(**kwargs: Any) -> dict[str, Any]:
        http_calls.append(kwargs)
        return {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "question": "Does this rule apply?",
                                "answer": "Yes, under internal memo.",
                            }
                        )
                    },
                    "finish_reason": "stop",
                }
            ]
        }

    prov = make_provision(
        provision_id="FIRM-MEMO-1",
        text=f"Internal policy: {CANARY}.",
        position=INTERNAL_POSITION,
    )

    gen_blocked = LLMGenerator(
        "gpt-test", completion=stub_completion, allow_internal_to_model=False
    )
    with pytest.raises(RegllmError, match="--allow-internal-to-model"):
        gen_blocked.scenario(prov)
    err = capsys.readouterr().err
    assert "http://127.0.0.1:49999/v1 (gpt-test)" in err
    assert http_calls == []
    assert CANARY not in err

    gen_allowed = LLMGenerator("gpt-test", completion=stub_completion, allow_internal_to_model=True)
    rec = gen_allowed.scenario(prov)
    assert rec is not None
    assert len(http_calls) == 1
    assert "http://127.0.0.1:49999/v1 (gpt-test)" in capsys.readouterr().err


def test_provenance_jsonl_keeps_only_hashes_and_doc_id_for_internal(tmp_path: Path) -> None:
    rec = _internal_record(doc_id="memo-42")
    out = tmp_path / "export"
    export([rec], "openai-compatible-sft", out, ignore_limits=True, include_internal=True)

    prov_lines = (out / PROVENANCE_FILE).read_text(encoding="utf-8").splitlines()
    assert len(prov_lines) == 1
    row = json.loads(prov_lines[0])
    assert set(row.keys()) == {"file", "line", "regllm_id", "doc_id", "provenance"}
    assert row["doc_id"] == "memo-42"
    assert row["provenance"] == rec.provenance
    assert "source_urls" not in row
    assert CANARY not in prov_lines[0]


def test_canary_absent_from_logs_errors_validate_and_non_record_files(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    caplog.set_level(logging.DEBUG)
    monkeypatch.setenv("LITELLM_API_BASE", "http://127.0.0.1:48888")

    prov = make_provision(
        provision_id="FIRM-MEMO-CANARY",
        text=f"Internal firm opinion: {CANARY}.",
        position=INTERNAL_POSITION,
    )
    bad_rec = _internal_record(
        rec_id="internal-bad-1",
        doc_id="FIRM-MEMO-CANARY",
        broken_provenance=True,
    )
    good_rec = _internal_record(rec_id="internal-good-1", doc_id="FIRM-MEMO-CANARY")

    # 1. Model step refusal (no HTTP call, no canary in exception or traceback)
    def fail_if_called(**kwargs: Any) -> Any:
        raise AssertionError("stub transport must not be called")

    gen = LLMGenerator("canary-model", completion=fail_if_called)
    tb = ""
    exc_msg = ""
    try:
        gen.scenario(prov)
    except RegllmError as exc:
        exc_msg = str(exc)
        tb = traceback.format_exc()
    assert CANARY not in exc_msg
    assert CANARY not in tb

    # 2. Validate CLI on failing internal record
    build_dir = tmp_path / "build"
    build_dir.mkdir()
    write_jsonl(build_dir / "provisions.jsonl", [prov])
    write_jsonl(build_dir / "records.jsonl", [bad_rec])
    rc = main(["validate", str(build_dir)])
    assert rc == 1

    # 3. Export CLI refusal without --include-internal, then export with --include-internal
    export_dir = tmp_path / "export"
    records_only = tmp_path / "good_records.jsonl"
    write_jsonl(records_only, [good_rec])
    with pytest.raises(ExportError) as export_exc:
        export([good_rec], "trl-grpo", export_dir, ignore_limits=True)
    assert CANARY not in str(export_exc.value)

    rc_exp = main(
        [
            "export",
            str(records_only),
            "--to",
            "trl-grpo",
            "-o",
            str(export_dir),
            "--ignore-limits",
            "--include-internal",
        ]
    )
    assert rc_exp == 0

    captured = capsys.readouterr()
    assert CANARY not in caplog.text
    assert CANARY not in captured.out
    assert CANARY not in captured.err

    # Every file in export_dir except the exported records JSONL files must be canary-free.
    record_files = {p.resolve() for p in export_dir.glob("*.jsonl") if p.name != PROVENANCE_FILE}
    assert record_files
    for path in export_dir.rglob("*"):
        if path.is_file() and path.resolve() not in record_files:
            assert CANARY not in path.read_text(encoding="utf-8"), f"canary leaked into {path}"
