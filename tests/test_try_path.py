"""The documented five-minute path (`make try`) works without credentials or network."""

import json
import re
import shlex
import socket

import pytest

from regllm.cli import main
from regllm.schema import read_records
from tests.conftest import ROOT

PREDICTIONS = ROOT / "examples" / "try" / "predictions.jsonl"


@pytest.fixture
def no_network(monkeypatch):
    """Fail the test if anything opens a socket."""

    def refuse(*args, **kwargs):
        raise AssertionError("the try path must not open network connections")

    monkeypatch.setattr(socket, "socket", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


def make_try_commands(try_dir: str) -> list[list[str]]:
    """The `regllm` commands of the Makefile's `try` target, with TRY_DIR filled in."""
    text = (ROOT / "Makefile").read_text(encoding="utf-8")
    body = re.search(r"^try:\n((?:\t.*\n)+)", text, re.MULTILINE)
    assert body, "Makefile has no try target"
    commands = []
    for line in body.group(1).splitlines():
        # Split first so shlex leaves backslashes and spaces in the path untouched.
        argv = [arg.replace("$(TRY_DIR)", try_dir) for arg in shlex.split(line.strip())]
        assert argv[:3] == ["uv", "run", "regllm"], line
        commands.append(argv[3:])
    return commands


@pytest.mark.parametrize("try_dir", [r"C:\Temp\try", "output with spaces/try"])
def test_make_try_commands_preserves_paths(try_dir):
    build, validate, export, evaluate = make_try_commands(try_dir)
    records = f"{try_dir}/records"
    assert records in build
    assert records in validate
    assert records in export
    assert f"{try_dir}/trl-sft" in export
    assert records in evaluate


def test_make_try_commands_preserves_quoted_paths(tmp_path, monkeypatch):
    monkeypatch.setattr(f"{__name__}.ROOT", tmp_path)
    (tmp_path / "Makefile").write_text(
        'try:\n\tuv run regllm build "example corpus" -o "$(TRY_DIR)/records"\n',
        encoding="utf-8",
    )
    assert make_try_commands("/tmp/try dir") == [
        ["build", "example corpus", "-o", "/tmp/try dir/records"]
    ]


def test_make_try_runs_end_to_end(tmp_path, monkeypatch, capsys, no_network):
    monkeypatch.chdir(ROOT)
    commands = make_try_commands(str(tmp_path / "try"))
    assert [c[0] for c in commands] == ["build", "validate", "export", "eval"]
    for argv in commands:
        assert main(argv) == 0, argv
    out = capsys.readouterr().out
    assert (tmp_path / "try" / "trl-sft" / "train.jsonl").is_file()
    assert (tmp_path / "try" / "trl-sft" / "provenance.jsonl").is_file()
    overall = [line for line in out.splitlines() if line.startswith("all ")]
    assert overall, out


def test_sample_predictions_cover_the_eval_split(tmp_path, capsys):
    out = tmp_path / "records"
    assert main(["build", str(ROOT / "examples" / "corpus"), "-o", str(out)]) == 0
    evals = {r.id for r in read_records(out / "records.jsonl") if r.split == "eval"}
    rows = [json.loads(line) for line in PREDICTIONS.read_text(encoding="utf-8").splitlines()]
    assert {row["id"] for row in rows} == evals
    readme = (ROOT / "examples" / "try" / "README.md").read_text(encoding="utf-8")
    stated = re.search(r"the (\d+) eval records", readme)
    assert stated, "examples/try/README.md does not state the eval record count"
    assert int(stated.group(1)) == len(evals)
    capsys.readouterr()
    assert main(["eval", str(PREDICTIONS), "--records", str(out), "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["missing"] == 0
    # A real, mixed score: the sample answers are neither all right nor all wrong.
    assert 0.2 < report["overall"]["score"] < 0.95
