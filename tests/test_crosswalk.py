"""Tests for cross-jurisdiction crosswalk loading, validation, and staleness."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from regllm.cli import main
from regllm.crosswalk import (
    ALLOWED_RELATIONS,
    Crosswalk,
    CrosswalkLink,
    check_crosswalk_staleness,
    connected_groups,
    load_crosswalk,
    validate_crosswalk,
)
from regllm.errors import SchemaError
from regllm.schema import read_provisions, write_jsonl
from regllm.sources.local import LocalTextAdapter

EXAMPLES_CORPUS = Path(__file__).resolve().parent.parent / "examples" / "corpus"
FIXTURE_CROSSWALK = Path(__file__).resolve().parent / "fixtures" / "crosswalk.yaml"


def _copy_us_and_uk_corpus(tmp_path: Path) -> Path:
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    for md in EXAMPLES_CORPUS.glob("*.md"):
        if md.name == "README.md":
            continue
        (corpus_dir / md.name).write_text(md.read_text(encoding="utf-8"), encoding="utf-8")
    (corpus_dir / "uk-cobs-1-1-1.md").write_text(
        "---\n"
        "jurisdiction: UK\n"
        "regulator: FCA\n"
        "instrument: COBS\n"
        "provision_id: UK FCA COBS 1.1.1\n"
        "title: Application of COBS\n"
        "source_url: https://www.handbook.fca.org.uk/handbook/COBS/1/1.html\n"
        "source_licence: OGL v3.0\n"
        "position: user-files\n"
        "retrieved_at: 2026-12-20\n"
        "---\n"
        "This sourcebook applies to a firm carrying on designated investment business "
        "from an establishment maintained by it in the United Kingdom.\n",
        encoding="utf-8",
    )
    return corpus_dir


def test_load_and_validate_fixture_crosswalk(tmp_path: Path) -> None:
    corpus_dir = _copy_us_and_uk_corpus(tmp_path)
    provisions = {p.citation: p for p in LocalTextAdapter(corpus_dir).provisions()}

    cw = load_crosswalk(FIXTURE_CROSSWALK)
    assert cw.topic == "anti-fraud and record-keeping obligations"
    assert len(cw.links) == 1
    assert cw.links[0].relation in ALLOWED_RELATIONS
    assert cw.links[0].reviewed == "2026-12-20"
    assert cw.links[0].line == 3

    validated = validate_crosswalk(cw, provisions)
    link = validated.links[0]
    assert link.source_hash == provisions["17 CFR 240.10b-5"].content_hash
    assert link.target_hash == provisions["UK FCA COBS 1.1.1"].content_hash
    assert check_crosswalk_staleness(validated, provisions) == []


def _link(source: str, target: str) -> CrosswalkLink:
    return CrosswalkLink(
        source_provision_id=source,
        target_provision_id=target,
        relation="equivalent",
        note="test link",
        author_role="tester",
        reviewed="2026-12-20",
    )


def test_connected_groups_chain_and_filter() -> None:
    crosswalk = Crosswalk(topic="test", links=[_link("B", "C"), _link("A", "B"), _link("D", "E")])
    # A-B-C is one group through B; groups come back largest first.
    assert connected_groups(crosswalk) == [("A", "B", "C"), ("D", "E")]
    # Restricting to a provision set drops outside provisions and keeps
    # unlinked members as groups of one.
    assert connected_groups(crosswalk, ["A", "B", "Z"]) == [("A", "B"), ("Z",)]
    # Connectivity is computed over the full crosswalk before restricting:
    # with B absent from the set, A and C are still one group through B.
    assert connected_groups(crosswalk, ["A", "C", "Z"]) == [("A", "C"), ("Z",)]
    assert connected_groups(crosswalk, []) == []


@pytest.mark.parametrize(
    ("filename", "content"),
    [
        (
            "cw.json",
            json.dumps(
                {
                    "topic": "currency reporting",
                    "links": [
                        {
                            "source_provision_id": "31 CFR 1010.311",
                            "target_provision_id": "UK FCA COBS 1.1.1",
                            "relation": "no-equivalent",
                            "note": "Distinct threshold reporting vs general conduct scope.",
                            "author_role": "legal-analyst",
                            "reviewed": "2026-12-21",
                        }
                    ],
                }
            ),
        ),
        (
            "cw.yaml",
            "topic: currency reporting\n"
            "links:\n"
            "  - source_provision_id: 31 CFR 1010.311\n"
            "    target_provision_id: UK FCA COBS 1.1.1\n"
            "    relation: no-equivalent\n"
            "    note: Distinct threshold reporting vs general conduct scope.\n"
            "    author_role: legal-analyst\n"
            "    reviewed: 2026-12-21\n",
        ),
    ],
)
def test_load_crosswalk_with_utf8_bom(tmp_path: Path, filename: str, content: str) -> None:
    cw_path = tmp_path / filename
    cw_path.write_text("\ufeff" + content, encoding="utf-8")
    assert cw_path.read_bytes().startswith(b"\xef\xbb\xbf")
    cw = load_crosswalk(cw_path)
    assert cw.topic == "currency reporting"
    assert len(cw.links) == 1
    assert cw.links[0].source_provision_id == "31 CFR 1010.311"
    assert cw.links[0].target_provision_id == "UK FCA COBS 1.1.1"
    assert cw.links[0].relation == "no-equivalent"


@pytest.mark.parametrize(
    ("filename", "content"),
    [
        (
            "cw.yaml",
            b"topic: test\n"
            b"links:\n"
            b"  - source_provision_id: a\n"
            b"    target_provision_id: b\n"
            b"    relation: equivalent\n"
            b"    note: caf\xe9 rules\n"
            b"    author_role: reviewer\n"
            b"    reviewed: 2026-12-01\n",
        ),
        (
            "cw.json",
            b'{"topic": "test", "links": [{"note": "caf\xe9 rules"}]}',
        ),
    ],
)
def test_load_crosswalk_rejects_non_utf8(tmp_path: Path, filename: str, content: bytes) -> None:
    cw_path = tmp_path / filename
    cw_path.write_bytes(content)

    with pytest.raises(SchemaError) as exc_info:
        load_crosswalk(cw_path)
    assert str(exc_info.value) == (
        f"{cw_path}: not valid UTF-8 text (byte 0xe9); save the file as UTF-8"
    )


def test_load_crosswalk_json(tmp_path: Path) -> None:
    corpus_dir = _copy_us_and_uk_corpus(tmp_path)
    provisions = {p.citation: p for p in LocalTextAdapter(corpus_dir).provisions()}
    cw_path = tmp_path / "cw.json"
    cw_path.write_text(
        json.dumps(
            {
                "topic": "currency reporting",
                "links": [
                    {
                        "source_provision_id": "31 CFR 1010.311",
                        "target_provision_id": "UK FCA COBS 1.1.1",
                        "relation": "no-equivalent",
                        "note": "Distinct threshold reporting vs general conduct scope.",
                        "author_role": "legal-analyst",
                        "reviewed": "2026-12-21",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    validated = validate_crosswalk(load_crosswalk(cw_path), provisions)
    assert validated.links[0].relation == "no-equivalent"
    assert validated.links[0].source_hash == provisions["31 CFR 1010.311"].content_hash


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("note", "", "'note' must be a non-empty string"),
        ("relation", "unknown", "invalid relation"),
        ("reviewed", "not-a-date", "'reviewed' must be an ISO 8601 date"),
        ("source_hash", "", "'source_hash' must be a non-empty string"),
        ("typo", "x", "unknown key 'typo'"),
    ],
)
def test_json_crosswalk_error_names_link(
    tmp_path: Path, field: str, value: str, error: str
) -> None:
    path = tmp_path / "cw.json"
    links = [_link("A", "B").to_dict(), _link("A", "C").to_dict()]
    links[1][field] = value
    path.write_text(json.dumps({"topic": "test", "links": links}), encoding="utf-8")

    with pytest.raises(SchemaError) as exc_info:
        load_crosswalk(path)
    assert str(exc_info.value).startswith(f"{path}: links[2]: {error}")


def test_json_crosswalk_duplicate_names_both_links(tmp_path: Path) -> None:
    path = tmp_path / "cw.json"
    link = _link("A", "B").to_dict()
    path.write_text(json.dumps({"topic": "test", "links": [link, link]}), encoding="utf-8")

    with pytest.raises(SchemaError) as exc_info:
        load_crosswalk(path)
    assert str(exc_info.value) == (
        f"{path}: links[2]: duplicate crosswalk link for 'A' -> 'B'; "
        f"first listed at {path}: links[1]"
    )


@pytest.mark.parametrize(
    ("content", "match"),
    [
        ("topic: ''\nlinks: []\n", "topic"),
        ("topic: test\nlinks: []\n", "links"),
        ("topic: test\nlinks:\n  - just-a-string\n", "links\\[1\\]"),
        (
            "topic: test\nlinks:\n"
            "  - source_provision_id: 17 CFR 240.10b-5\n"
            "    target_provision_id: UK FCA COBS 1.1.1\n"
            "    relation: identical\n"
            "    note: x\n"
            "    author_role: lawyer\n"
            "    reviewed: 2026-12-20\n",
            ":3:.*invalid relation",
        ),
        (
            "topic: test\nlinks:\n"
            "  - source_provision_id: 17 CFR 240.10b-5\n"
            "    target_provision_id: UK FCA COBS 1.1.1\n"
            "    relation: equivalent\n"
            "    note: ''\n"
            "    author_role: lawyer\n"
            "    reviewed: 2026-12-20\n",
            ":3:.*'note'",
        ),
        (
            "topic: test\nlinks:\n"
            "  - source_provision_id: 17 CFR 240.10b-5\n"
            "    target_provision_id: UK FCA COBS 1.1.1\n"
            "    relation: equivalent\n"
            "    note: human note\n"
            "    author_role: lawyer\n"
            "    reviewed: not-a-date\n",
            ":3:.*'reviewed'",
        ),
        ("topic: [\n", "invalid YAML"),
        ("topic: test\nlinks:\n  - reviewed: 2026-02-30\n", "invalid YAML"),
        ("topic: test\nlinks:\n  - reviewed: 2026-13-01\n", "invalid YAML"),
    ],
)
def test_bad_crosswalk_files_name_file_and_line(tmp_path: Path, content: str, match: str) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text(content, encoding="utf-8")
    with pytest.raises(SchemaError, match=match) as exc_info:
        load_crosswalk(bad)
    assert "bad.yaml" in str(exc_info.value)


@pytest.mark.parametrize("command", ["build", "validate"])
def test_cli_invalid_yaml_date_names_crosswalk_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], command: str
) -> None:
    corpus = _copy_us_and_uk_corpus(tmp_path)
    out = tmp_path / "out"
    assert main(["build", str(corpus), "-o", str(out)]) == 0
    crosswalk = tmp_path / "bad.yaml"
    crosswalk.write_text("topic: test\nlinks:\n  - reviewed: 2026-02-30\n", encoding="utf-8")
    capsys.readouterr()

    args = [command, str(corpus if command == "build" else out), "--crosswalk", str(crosswalk)]
    if command == "build":
        args.extend(["-o", str(tmp_path / "bad-out")])
    assert main(args) == 1

    error = capsys.readouterr().err
    assert f"{crosswalk}: invalid YAML" in error
    assert "Traceback" not in error
    assert not (tmp_path / "bad-out" / "records.jsonl").exists()


@pytest.mark.parametrize("command", ["build", "validate"])
def test_cli_non_utf8_crosswalk_names_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], command: str
) -> None:
    corpus = _copy_us_and_uk_corpus(tmp_path)
    out = tmp_path / "out"
    assert main(["build", str(corpus), "-o", str(out)]) == 0
    crosswalk = tmp_path / "cw.yaml"
    crosswalk.write_bytes(b"topic: test\nlinks:\n  - note: caf\xe9 rules\n")
    capsys.readouterr()

    args = [command, str(corpus if command == "build" else out), "--crosswalk", str(crosswalk)]
    if command == "build":
        args.extend(["-o", str(tmp_path / "bad-out")])
    assert main(args) == 1

    error = capsys.readouterr().err
    assert f"{crosswalk}: not valid UTF-8 text (byte 0xe9); save the file as UTF-8" in error
    assert "Traceback" not in error
    assert not (tmp_path / "bad-out" / "records.jsonl").exists()


def test_crosswalk_rejects_unknown_provision_and_same_jurisdiction(tmp_path: Path) -> None:
    corpus_dir = _copy_us_and_uk_corpus(tmp_path)
    provisions = {p.citation: p for p in LocalTextAdapter(corpus_dir).provisions()}

    unknown_cw = tmp_path / "unknown.yaml"
    unknown_cw.write_text(
        "topic: test\n"
        "links:\n"
        "  - source_provision_id: 17 CFR 240.10b-5\n"
        "    target_provision_id: MISSING-ID\n"
        "    relation: stricter\n"
        "    note: human note\n"
        "    author_role: counsel\n"
        "    reviewed: 2026-12-20\n",
        encoding="utf-8",
    )
    with pytest.raises(SchemaError, match="unknown.yaml:3:.*MISSING-ID"):
        validate_crosswalk(load_crosswalk(unknown_cw), provisions)

    same_jur_cw = tmp_path / "same_jur.yaml"
    same_jur_cw.write_text(
        "topic: test\n"
        "links:\n"
        "  - source_provision_id: 17 CFR 240.10b-5\n"
        "    target_provision_id: 31 CFR 1010.311\n"
        "    relation: equivalent\n"
        "    note: both US\n"
        "    author_role: counsel\n"
        "    reviewed: 2026-12-20\n",
        encoding="utf-8",
    )
    with pytest.raises(SchemaError, match="same_jur.yaml:3:.*different jurisdictions"):
        validate_crosswalk(load_crosswalk(same_jur_cw), provisions)


@pytest.mark.parametrize("explicit_folders", [False, True])
def test_cli_build_and_validate_detects_stale_provision(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], explicit_folders: bool
) -> None:
    corpus_dir = _copy_us_and_uk_corpus(tmp_path)
    out_dir = tmp_path / "out"

    rc = main(
        [
            "build",
            str(corpus_dir),
            "--crosswalk",
            str(FIXTURE_CROSSWALK),
            "-o",
            str(out_dir),
        ]
    )
    assert rc == 0
    assert (out_dir / "crosswalk.json").is_file()
    validate = ["validate", str(out_dir)]
    if explicit_folders:
        validate.extend(["--provisions", str(out_dir), "--crosswalk", str(out_dir)])
    assert main(validate) == 0

    # Mutate one linked provision's text in provisions.jsonl so its hash changes.
    provisions_path = out_dir / "provisions.jsonl"
    provisions = read_provisions(provisions_path)
    updated = []
    for p in provisions:
        if p.citation == "UK FCA COBS 1.1.1":
            updated.append(dataclasses.replace(p, text=p.text + " Amended wording."))
        else:
            updated.append(p)
    write_jsonl(provisions_path, updated)

    capsys.readouterr()
    rc_stale = main(validate)
    captured = capsys.readouterr()
    assert rc_stale == 1
    assert "stale crosswalk link" in captured.err
    assert "UK FCA COBS 1.1.1" in captured.err


def test_cli_build_without_crosswalk_removes_stale_crosswalk(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    corpus_dir = _copy_us_and_uk_corpus(tmp_path)
    out_dir = tmp_path / "out"

    rc = main(
        [
            "build",
            str(corpus_dir),
            "--crosswalk",
            str(FIXTURE_CROSSWALK),
            "-o",
            str(out_dir),
        ]
    )
    assert rc == 0
    assert (out_dir / "crosswalk.json").is_file()

    rc = main(["build", str(EXAMPLES_CORPUS), "-o", str(out_dir)])
    assert rc == 0
    assert not (out_dir / "crosswalk.json").exists()

    capsys.readouterr()
    assert main(["validate", str(out_dir)]) == 0
    assert "crosswalk" not in capsys.readouterr().out


def test_build_rejects_stale_handwritten_hash(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    corpus_dir = _copy_us_and_uk_corpus(tmp_path)
    provisions = {p.citation: p for p in LocalTextAdapter(corpus_dir).provisions()}

    cw_path = tmp_path / "hashed.yaml"
    cw_path.write_text(
        "topic: anti-fraud\n"
        "links:\n"
        "  - source_provision_id: 17 CFR 240.10b-5\n"
        "    target_provision_id: UK FCA COBS 1.1.1\n"
        "    relation: broader\n"
        "    note: human note\n"
        "    author_role: counsel\n"
        "    reviewed: 2026-12-20\n"
        f"    source_hash: {provisions['17 CFR 240.10b-5'].content_hash}\n"
        f"    target_hash: {provisions['UK FCA COBS 1.1.1'].content_hash}\n",
        encoding="utf-8",
    )

    uk_file = corpus_dir / "uk-cobs-1-1-1.md"
    uk_file.write_text(
        uk_file.read_text(encoding="utf-8") + "\nAmended rule text.\n",
        encoding="utf-8",
    )

    capsys.readouterr()
    rc = main(["build", str(corpus_dir), "--crosswalk", str(cw_path), "-o", str(tmp_path / "out")])
    captured = capsys.readouterr()
    assert rc == 1
    assert "hashed.yaml:3: stale crosswalk link" in captured.err


def test_validate_warns_only_for_skipped_implicit_crosswalk(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out_dir = tmp_path / "out"
    assert main(["build", str(_copy_us_and_uk_corpus(tmp_path)), "-o", str(out_dir)]) == 0
    capsys.readouterr()
    records_only = tmp_path / "records_only"
    records_only.mkdir()
    (records_only / "records.jsonl").write_bytes((out_dir / "records.jsonl").read_bytes())

    assert main(["validate", str(records_only)]) == 0
    without = capsys.readouterr()
    assert "crosswalk" not in without.err

    crosswalk = records_only / "crosswalk.json"
    crosswalk.write_bytes(FIXTURE_CROSSWALK.read_bytes())
    assert main(["validate", str(records_only)]) == 0
    skipped = capsys.readouterr()
    assert skipped.out == without.out
    assert skipped.err.splitlines() == [
        f"WARN crosswalk {crosswalk} not checked: no provisions (pass --provisions)"
    ]


def test_validate_missing_crosswalk_in_folder_precedes_record_failures(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "out"
    assert main(["build", str(EXAMPLES_CORPUS), "-o", str(out)]) == 0
    path = out / "provisions.jsonl"
    amended = [dataclasses.replace(p, text=p.text + " Amended.") for p in read_provisions(path)]
    write_jsonl(path, amended)
    capsys.readouterr()

    assert main(["validate", str(out)]) == 1
    assert "FAIL " in capsys.readouterr().err

    assert main(["validate", str(out), "--crosswalk", str(out)]) == 1
    err = capsys.readouterr().err
    assert f"crosswalk file not found: {out / 'crosswalk.json'}" in err
    assert "FAIL " not in err


def test_validate_crosswalk_requires_provisions_and_warns_unhashed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    corpus_dir = _copy_us_and_uk_corpus(tmp_path)
    out_dir = tmp_path / "out"
    assert main(["build", str(corpus_dir), "-o", str(out_dir)]) == 0

    records_only = tmp_path / "records_only"
    records_only.mkdir()
    (records_only / "records.jsonl").write_text(
        (out_dir / "records.jsonl").read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    capsys.readouterr()
    rc_missing = main(["validate", str(records_only), "--crosswalk", str(FIXTURE_CROSSWALK)])
    err_missing = capsys.readouterr().err
    assert rc_missing == 1
    assert "--crosswalk needs provisions: pass --provisions" in err_missing

    capsys.readouterr()
    rc = main(["validate", str(out_dir), "--crosswalk", str(FIXTURE_CROSSWALK)])
    captured = capsys.readouterr()
    assert rc == 0
    assert "WARN crosswalk" in captured.err
    assert "no hashes recorded, run build --crosswalk" in captured.err


def _write_crosswalk(tmp_path: Path, links_yaml: str) -> Path:
    path = tmp_path / "crosswalk.yaml"
    path.write_text("topic: example\nlinks:\n" + links_yaml, encoding="utf-8")
    return path


def _link_yaml(source: str, target: str, relation: str) -> str:
    return (
        f"  - source_provision_id: {source}\n"
        f"    target_provision_id: {target}\n"
        f"    relation: {relation}\n"
        "    note: A note.\n"
        "    author_role: tester\n"
        "    reviewed: 2026-12-20\n"
    )


@pytest.mark.parametrize("key", ["source_hsah", "line"])
def test_unknown_crosswalk_link_key_is_rejected(tmp_path: Path, key: str) -> None:
    path = _write_crosswalk(
        tmp_path,
        _link_yaml("A 1", "B 1", "equivalent") + f"    {key}: sha256:0000\n",
    )
    with pytest.raises(SchemaError) as excinfo:
        load_crosswalk(path)
    assert "crosswalk.yaml:3" in str(excinfo.value)
    assert key in str(excinfo.value)


def test_unknown_crosswalk_root_key_is_rejected(tmp_path: Path) -> None:
    path = _write_crosswalk(tmp_path, _link_yaml("A 1", "B 1", "equivalent"))
    with path.open("a", encoding="utf-8") as stream:
        stream.write("extra: unexpected\n")
    with pytest.raises(SchemaError) as excinfo:
        load_crosswalk(path)
    assert "crosswalk.yaml:1" in str(excinfo.value)
    assert "extra" in str(excinfo.value)


def test_duplicate_ordered_pair_is_rejected(tmp_path: Path) -> None:
    path = _write_crosswalk(
        tmp_path,
        _link_yaml("A 1", "B 1", "equivalent") + _link_yaml("A 1", "B 1", "stricter"),
    )
    with pytest.raises(SchemaError) as excinfo:
        load_crosswalk(path)
    message = str(excinfo.value)
    assert "crosswalk.yaml:9" in message
    assert "crosswalk.yaml:3" in message


def test_opposite_direction_pair_still_loads(tmp_path: Path) -> None:
    path = _write_crosswalk(
        tmp_path,
        _link_yaml("A 1", "B 1", "stricter") + _link_yaml("B 1", "A 1", "broader"),
    )
    cw = load_crosswalk(path)
    assert [(link.source_provision_id, link.target_provision_id) for link in cw.links] == [
        ("A 1", "B 1"),
        ("B 1", "A 1"),
    ]
