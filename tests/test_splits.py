import argparse
import random
import re
import warnings
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import pytest

from regllm.cli import _parser, main
from regllm.generate.templates import TemplateGenerator
from regllm.pipeline import BuildConfig, assign_splits, build
from regllm.schema import Record, read_provisions, read_records
from regllm.sources import LocalTextAdapter


def _rec(index, citation=None, **metadata):
    citation = citation or f"1 TEST 1.{index}"
    return Record(
        id=f"rec-{index}",
        task="qa",
        messages=[{"role": "user", "content": f"question {index}"}],
        reference=f"answer {index}",
        citations=[citation],
        provenance={citation: "sha256:" + "0" * 64},
        metadata=metadata,
    )


def _splits(records):
    return [r.split for r in records]


def test_citation_is_default_and_unchanged():
    default = [_rec(i) for i in range(1, 8)]
    explicit = [_rec(i) for i in range(1, 8)]
    assign_splits(default, 0.2)
    assign_splits(explicit, 0.2, split_by="citation")
    assert _splits(default) == _splits(explicit)
    assert set(_splits(default)) == {"train", "eval"}


def test_split_at_puts_the_cutoff_itself_in_eval():
    records = [
        _rec(1, timestamp="2024-01-01T00:00:00"),
        _rec(2, timestamp="2024-06-01T00:00:00"),
        _rec(3, timestamp="2024-09-01T00:00:00"),
    ]
    assign_splits(records, 0.2, split_by="time", split_at="2024-06-01")
    assert _splits(records) == ["train", "eval", "eval"]


def test_split_at_compares_timezone_aware_values_by_instant():
    records = [
        _rec(1, timestamp="2024-01-01T09:00:00Z"),  # 09:00 UTC
        _rec(2, timestamp="2024-01-01T11:00:00+09:00"),  # 02:00 UTC
    ]
    assign_splits(records, 0.2, split_by="time", split_at="2024-01-01T05:00:00Z")
    assert _splits(records) == ["eval", "train"]


def test_split_at_without_eval_records_is_an_error():
    records = [_rec(1, timestamp="2024-01-01"), _rec(2, timestamp="2024-02-01")]
    with pytest.raises(ValueError, match="no eval records"):
        assign_splits(records, 0.2, split_by="time", split_at="2025-01-01")


def test_split_at_without_train_records_is_an_error():
    records = [_rec(1, timestamp="2024-01-01"), _rec(2, timestamp="2024-02-01")]
    with pytest.raises(ValueError, match="no train records"):
        assign_splits(records, 0.2, split_by="time", split_at="2023-01-01")


def test_time_split_reports_missing_timestamps_with_count_and_ids():
    records = [_rec(1, timestamp="2024-01-01"), _rec(2, timestamp="2024-02-01"), _rec(3)]
    records += [_rec(i) for i in range(4, 9)]
    with pytest.raises(ValueError) as excinfo:
        assign_splits(records, 0.2, split_by="time", split_at="2024-06-01")
    message = str(excinfo.value)
    assert "6 of 8" in message
    assert "missing" in message
    assert "metadata['timestamp']" in message
    assert "rec-3, rec-4, rec-5, rec-6, rec-7 (and 1 more)" in message


def test_time_split_reports_malformed_timestamps_with_count_and_ids():
    records = [
        _rec(1, timestamp="2024-01-01"),
        _rec(2, timestamp="not-a-date"),
        _rec(3, timestamp="2024-13-45"),
        _rec(4, timestamp=123),
    ]
    with pytest.raises(ValueError) as excinfo:
        assign_splits(records, 0.2, split_by="time", split_at="2024-06-01")
    message = str(excinfo.value)
    assert "3 of 4" in message
    assert "not an ISO 8601 date or datetime" in message
    assert "rec-2, rec-3, rec-4" in message


def test_time_split_rejects_mixed_aware_and_naive_timestamps():
    records = [
        _rec(1, timestamp="2024-01-01T00:00:00Z"),
        _rec(2, timestamp="2024-02-01T00:00:00"),
    ]
    with pytest.raises(ValueError, match="mixes timezone-aware and naive"):
        assign_splits(records, 0.2, split_by="time", split_at="2024-01-15T00:00:00Z")


def test_split_at_must_match_timestamp_timezone_awareness():
    records = [_rec(1, timestamp="2024-01-01"), _rec(2, timestamp="2024-02-01")]
    with pytest.raises(ValueError, match="is timezone-aware but metadata"):
        assign_splits(records, 0.2, split_by="time", split_at="2024-01-15T00:00:00Z")
    aware = [_rec(1, timestamp="2024-01-01T00:00:00Z"), _rec(2, timestamp="2024-02-01T00:00:00Z")]
    with pytest.raises(ValueError, match="is naive but metadata"):
        assign_splits(aware, 0.2, split_by="time", split_at="2024-01-15")


def test_split_at_rejects_malformed_cutoff():
    records = [_rec(1, timestamp="2024-01-01")]
    with pytest.raises(ValueError, match="--split-at must be an ISO 8601"):
        assign_splits(records, 0.2, split_by="time", split_at="last Tuesday")


def test_time_quantile_keeps_time_order_and_ties_together():
    timestamps = [
        "2024-01-01",
        "2024-01-01",
        "2024-01-02",
        "2024-01-03",
        "2024-01-03",
        "2024-01-03",
        "2024-01-04",
        "2024-01-05",
    ]
    for fraction in (0.1, 0.25, 0.4, 0.5, 0.75, 0.9):
        records = [_rec(i, timestamp=t) for i, t in enumerate(timestamps, start=1)]
        assign_splits(records, fraction, split_by="time")
        train = [r for r in records if r.split == "train"]
        evals = [r for r in records if r.split == "eval"]
        assert train and evals
        latest_train = max(datetime.fromisoformat(r.metadata["timestamp"]) for r in train)
        earliest_eval = min(datetime.fromisoformat(r.metadata["timestamp"]) for r in evals)
        assert latest_train < earliest_eval
        by_timestamp = {}
        for r in records:
            by_timestamp.setdefault(r.metadata["timestamp"], set()).add(r.split)
        assert all(len(splits) == 1 for splits in by_timestamp.values())


def test_time_quantile_property_no_eval_before_train_with_ties():
    rng = random.Random(20260181)
    days = [f"2024-03-{day:02d}" for day in range(1, 9)]
    for _ in range(50):
        count = rng.randint(2, 30)
        stamps = [rng.choice(days) for _ in range(count)]
        records = [_rec(i, timestamp=t) for i, t in enumerate(stamps, start=1)]
        fraction = rng.choice([0.1, 0.2, 0.3, 0.5, 0.7])
        assign_splits(records, fraction, split_by="time")
        train = [r.metadata["timestamp"] for r in records if r.split == "train"]
        evals = [r.metadata["timestamp"] for r in records if r.split == "eval"]
        assert train and evals
        assert max(train) < min(evals)
        for stamp in set(stamps):
            assert len({r.split for r in records if r.metadata["timestamp"] == stamp}) == 1


def test_time_quantile_lands_on_the_closest_share():
    records = [
        _rec(i, timestamp=f"2024-01-{day:02d}") for i, day in enumerate(range(1, 11), start=1)
    ]
    assign_splits(records, 0.3, split_by="time")
    assert sum(r.split == "eval" for r in records) == 3


def test_time_quantile_rejects_a_single_timestamp():
    records = [_rec(i, timestamp="2024-01-01") for i in range(1, 4)]
    with pytest.raises(ValueError, match="share the timestamp"):
        assign_splits(records, 0.2, split_by="time")


def test_group_split_never_splits_a_group():
    records = [
        _rec(1, case_id="A"),
        _rec(2, case_id="A"),
        _rec(3, case_id="B"),
        _rec(4, case_id="C"),
        _rec(5, case_id="C"),
        _rec(6, case_id="D"),
    ]
    assign_splits(records, 0.25, split_by="group:case_id")
    by_group = {}
    for r in records:
        by_group.setdefault(r.metadata["case_id"], set()).add(r.split)
    assert all(len(splits) == 1 for splits in by_group.values())
    assert set(_splits(records)) == {"train", "eval"}


def test_group_split_is_deterministic():
    def run():
        records = [
            _rec(i, case_id=case) for i, case in enumerate(["A", "B", "C", "D", "E"], start=1)
        ]
        assign_splits(records, 0.4, split_by="group:case_id")
        return _splits(records)

    assert run() == run()


def test_group_split_reports_missing_field_with_count_and_ids():
    records = [_rec(1, case_id="A"), _rec(2), _rec(3), _rec(4, case_id=None)]
    with pytest.raises(ValueError) as excinfo:
        assign_splits(records, 0.2, split_by="group:case_id")
    message = str(excinfo.value)
    assert "3 of 4" in message
    assert "metadata['case_id']" in message
    assert "rec-2, rec-3, rec-4" in message


def test_group_split_rejects_a_single_group():
    records = [_rec(1, case_id="A"), _rec(2, case_id="A")]
    with pytest.raises(ValueError, match="share one value"):
        assign_splits(records, 0.2, split_by="group:case_id")


def test_group_split_rejects_non_scalar_values():
    records = [_rec(1, case_id=["A"]), _rec(2, case_id="B")]
    with pytest.raises(ValueError, match="not a string, number or boolean"):
        assign_splits(records, 0.2, split_by="group:case_id")


def test_group_split_keeps_numbers_and_strings_apart():
    records = [_rec(1, case_id=1), _rec(2, case_id="1")]
    assign_splits(records, 0.5, split_by="group:case_id")
    assert set(_splits(records)) == {"train", "eval"}


@pytest.mark.parametrize("value", ["", "date", "group", "group:"])
def test_invalid_split_by_is_a_clear_error(value):
    with pytest.raises(ValueError, match="--split-by"):
        assign_splits([_rec(1)], 0.2, split_by=value)


def test_split_at_requires_time_split():
    records = [_rec(1, timestamp="2024-01-01")]
    with pytest.raises(ValueError, match="--split-at requires --split-by time"):
        assign_splits(records, 0.2, split_at="2024-01-01")
    with pytest.raises(ValueError, match="--split-at requires --split-by time"):
        assign_splits(records, 0.2, split_by="group:case_id", split_at="2024-01-01")


def test_build_config_rejects_split_at_with_eval_fraction():
    with pytest.raises(ValueError, match="cannot be combined with --eval-fraction"):
        BuildConfig(split_by="time", split_at="2024-01-01", eval_fraction=0.3)


def test_build_config_keeps_eval_fraction_none_so_replace_works_with_split_at():
    config = BuildConfig(split_by="time", split_at="2024-01-01")
    assert config.eval_fraction is None
    assert BuildConfig().eval_fraction is None
    replaced = replace(config, llm_model="m")
    assert replaced.eval_fraction is None
    assert replaced.split_at == "2024-01-01"
    assert replaced.llm_model == "m"
    assert replace(BuildConfig(), llm_model="m").eval_fraction is None


def _stamp_records(records, key, values):
    for i, r in enumerate(records):
        r.metadata[key] = values(i, r)


def test_build_time_split_applies_to_generated_records(examples_dir, monkeypatch):
    generate = TemplateGenerator.generate

    def stamped(self, provisions):
        records = generate(self, provisions)
        _stamp_records(records, "timestamp", lambda i, _r: f"2024-01-{i % 20 + 1:02d}")
        return records

    monkeypatch.setattr(TemplateGenerator, "generate", stamped)
    result = build(
        [LocalTextAdapter(examples_dir)],
        BuildConfig(split_by="time", split_at="2024-01-11"),
    )
    train = [
        datetime.fromisoformat(r.metadata["timestamp"])
        for r in result.records
        if r.split == "train"
    ]
    evals = [
        datetime.fromisoformat(r.metadata["timestamp"]) for r in result.records if r.split == "eval"
    ]
    assert train and evals
    assert max(train) < datetime(2024, 1, 11)
    assert min(evals) >= datetime(2024, 1, 11)


def test_build_group_split_applies_to_generated_records(examples_dir, monkeypatch):
    generate = TemplateGenerator.generate

    def stamped(self, provisions):
        records = generate(self, provisions)
        _stamp_records(records, "case_id", lambda i, _r: f"case-{i % 3}")
        return records

    monkeypatch.setattr(TemplateGenerator, "generate", stamped)
    result = build(
        [LocalTextAdapter(examples_dir)],
        BuildConfig(split_by="group:case_id", eval_fraction=0.3),
    )
    by_case = {}
    for r in result.records:
        by_case.setdefault(r.metadata["case_id"], set()).add(r.split)
    assert set(by_case) == {"case-0", "case-1", "case-2"}
    assert all(len(splits) == 1 for splits in by_case.values())
    assert {r.split for r in result.records} == {"train", "eval"}


def test_cli_build_rejects_split_at_with_eval_fraction(examples_dir, tmp_path, capsys):
    out = tmp_path / "out"
    code = main(
        [
            "build",
            str(examples_dir),
            "-o",
            str(out),
            "--split-by",
            "time",
            "--split-at",
            "2024-01-01",
            "--eval-fraction",
            "0.2",
        ]
    )
    assert code == 1
    assert "--split-at cannot be combined with --eval-fraction" in capsys.readouterr().err
    assert not out.exists()


def test_cli_build_split_at_requires_split_by_time(examples_dir, tmp_path, capsys):
    out = tmp_path / "out"
    code = main(["build", str(examples_dir), "-o", str(out), "--split-at", "2024-01-01"])
    assert code == 1
    assert "--split-at requires --split-by time" in capsys.readouterr().err


def test_cli_build_time_split_without_timestamps_reports_records(examples_dir, tmp_path, capsys):
    out = tmp_path / "out"
    code = main(["build", str(examples_dir), "-o", str(out), "--split-by", "time"])
    assert code == 1
    err = capsys.readouterr().err
    assert "metadata['timestamp']" in err
    assert "record(s) have no usable" in err
    assert not out.exists()


def test_cli_build_group_split_without_field_reports_records(examples_dir, tmp_path, capsys):
    out = tmp_path / "out"
    code = main(["build", str(examples_dir), "-o", str(out), "--split-by", "group:case_id"])
    assert code == 1
    err = capsys.readouterr().err
    assert "metadata['case_id']" in err
    assert "record(s) have no usable" in err
    assert not out.exists()


def test_build_time_split_without_eval_fraction_matches_point_two(examples_dir, monkeypatch):
    generate = TemplateGenerator.generate

    def stamped(self, provisions):
        records = generate(self, provisions)
        _stamp_records(records, "timestamp", lambda i, _r: f"2024-01-{i % 20 + 1:02d}")
        return records

    monkeypatch.setattr(TemplateGenerator, "generate", stamped)
    implicit = build([LocalTextAdapter(examples_dir)], BuildConfig(split_by="time"))
    explicit = build(
        [LocalTextAdapter(examples_dir)], BuildConfig(split_by="time", eval_fraction=0.2)
    )
    assert _splits(implicit.records) == _splits(explicit.records)
    assert set(_splits(implicit.records)) == {"train", "eval"}


@pytest.mark.parametrize("value", ["2024-01-01Z", "2024-01-01+05:00", "2024-01-01-05:00"])
def test_time_split_rejects_date_only_with_timezone(value):
    records = [_rec(1, timestamp="2024-01-01"), _rec(2, timestamp=value)]
    with pytest.raises(ValueError) as excinfo:
        assign_splits(records, 0.2, split_by="time", split_at="2024-06-01")
    message = str(excinfo.value)
    assert "1 of 2" in message
    assert "not an ISO 8601 date or datetime" in message
    assert "rec-2" in message


@pytest.mark.parametrize(
    "value",
    [
        "20240101",
        "2024-W01-1",
        "2024-01-01T10:00:00,5",
        "2024-01-01T10",
        "2024-01-01T10:00:00.1234567",
        "2024-01-01T10:00+0900",
        "2024-01-01x10:00",
    ],
)
def test_time_split_rejects_formats_only_some_python_versions_accept(value):
    records = [_rec(1, timestamp="2024-01-01"), _rec(2, timestamp=value)]
    with pytest.raises(ValueError) as excinfo:
        assign_splits(records, 0.2, split_by="time", split_at="2024-06-01")
    message = str(excinfo.value)
    assert "1 of 2" in message
    assert "not an ISO 8601 date or datetime" in message
    assert "rec-2" in message


@pytest.mark.parametrize(
    "value",
    [
        "2024-01-01Z",
        "2024-01-01+05:00",
        "20240101",
        "2024-W01-1",
        "2024-01-01T10:00:00,5",
        "2024-01-01T10",
        "2024-01-01T10:00:00.1234567",
        "2024-01-01T10:00+0900",
        "last Tuesday",
    ],
)
def test_split_at_rejects_non_extended_iso_forms(value):
    records = [_rec(1, timestamp="2024-01-01")]
    with pytest.raises(ValueError, match="--split-at must be an ISO 8601"):
        assign_splits(records, 0.2, split_by="time", split_at=value)
    with pytest.raises(ValueError, match="--split-at must be an ISO 8601"):
        BuildConfig(split_by="time", split_at=value)


def test_time_split_accepts_extended_iso_forms():
    naive = [
        "2024-01-01",
        "2024-01-01T10:00",
        "2024-01-01 10:00",
        "2024-01-01T10:00:05",
        "2024-01-01T10:00:05.123456",
    ]
    records = [_rec(i, timestamp=v) for i, v in enumerate(naive, start=1)]
    assign_splits(records, 0.4, split_by="time")
    assert set(_splits(records)) == {"train", "eval"}
    aware = ["2024-01-01T10:00:05Z", "2024-01-01T10:00:05+09:00"]
    records = [_rec(i, timestamp=v) for i, v in enumerate(aware, start=1)]
    assign_splits(records, 0.5, split_by="time")
    assert set(_splits(records)) == {"train", "eval"}


@pytest.mark.parametrize("value", ["group: ", "group:   ", "group:\t"])
def test_group_split_rejects_whitespace_only_field_name(value):
    with pytest.raises(ValueError, match="--split-by group: needs a metadata field name"):
        assign_splits([_rec(1)], 0.2, split_by=value)
    with pytest.raises(ValueError, match="--split-by group: needs a metadata field name"):
        BuildConfig(split_by=value)


def test_time_quantile_warns_when_ties_put_eval_share_far_from_request():
    timestamps = ["2024-01-01"] + ["2024-01-02"] * 9
    records = [_rec(i, timestamp=t) for i, t in enumerate(timestamps, start=1)]
    with pytest.warns(UserWarning, match="far from the requested 20%"):
        assign_splits(records, 0.2, split_by="time")
    assert sum(r.split == "eval" for r in records) == 9


def test_time_quantile_does_not_warn_when_eval_share_is_close():
    records = [
        _rec(i, timestamp=f"2024-01-{day:02d}") for i, day in enumerate(range(1, 11), start=1)
    ]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assign_splits(records, 0.3, split_by="time")
    assert not caught


def test_cli_build_bad_split_at_fails_before_reading_sources(tmp_path, capsys):
    out = tmp_path / "out"
    code = main(
        [
            "build",
            str(tmp_path / "missing"),
            "-o",
            str(out),
            "--split-by",
            "time",
            "--split-at",
            "2024-01-01Z",
        ]
    )
    assert code == 1
    assert "--split-at must be an ISO 8601 date or datetime" in capsys.readouterr().err
    assert not out.exists()


def test_split_by_help_states_metadata_requirement_and_provision_guarantee():
    subcommands = next(
        action for action in _parser()._actions if isinstance(action, argparse._SubParsersAction)
    )
    help_text = next(
        action.help
        for action in subcommands.choices["build"]._actions
        if "--split-by" in action.option_strings
    )
    assert "metadata['timestamp']" in help_text
    assert "no built-in source fills a provision's timestamp today" in help_text
    assert "local provision files can set it" in help_text
    assert "instrument and template" in help_text
    assert "same provision can appear in both" in help_text


def _repo_text(relative):
    return re.sub(
        r"\s+",
        " ",
        (Path(__file__).resolve().parents[1] / relative).read_text(encoding="utf-8"),
    )


def test_docs_state_metadata_requirements_and_provision_guarantee():
    readme = _repo_text("README.md")
    schema = _repo_text("docs/schema.md")
    changelog = _repo_text("CHANGELOG.md")
    for text in (readme, schema, changelog):
        assert "no built-in source fills a provision's `timestamp` today" in text.lower()
        assert "local provision files can set it" in text.lower()
        assert "`instrument` and `template`" in text
    for text in (readme, schema):
        assert "per-provision guarantee" in text
        assert "the same provision can appear in both train and eval" in text


def test_cli_build_invalid_split_by_fails_before_writing(examples_dir, tmp_path, capsys):
    out = tmp_path / "out"
    code = main(["build", str(examples_dir), "-o", str(out), "--split-by", "whenever"])
    assert code == 1
    assert "--split-by must be citation, time or group:<field>" in capsys.readouterr().err
    assert not out.exists()


# ------------------------------------------------- provision timestamp to metadata

_BODY = (
    "A covered firm shall keep a record of each transaction. "
    "The firm must not destroy a record before the retention period ends.\n"
)


def _write_dated_provision(directory, name, pid, timestamp=None, instrument="17 CFR Part 240"):
    stamp = f"timestamp: {timestamp}\n" if timestamp is not None else ""
    (directory / name).write_text(
        "---\n"
        "jurisdiction: US\n"
        "regulator: SEC\n"
        f"instrument: {instrument}\n"
        f"provision_id: {pid}\n"
        f"title: Example {pid}\n"
        "source_url: https://www.ecfr.gov/current/title-17\n"
        "source_licence: Public domain\n"
        f"{stamp}"
        "---\n" + _BODY,
        encoding="utf-8",
    )


def test_build_copies_a_dated_provision_timestamp_to_its_records(tmp_path):
    _write_dated_provision(tmp_path, "a.md", "17 CFR 240.10b-5", "2024-01-01")
    _write_dated_provision(tmp_path, "b.md", "17 CFR 240.10b-5-note", "2024-06-01")
    result = build([LocalTextAdapter(tmp_path)])
    singles = {
        pid: [r for r in result.records if r.citations == [pid]]
        for pid in ("17 CFR 240.10b-5", "17 CFR 240.10b-5-note")
    }
    assert all(singles.values())
    assert all(r.metadata["timestamp"] == "2024-01-01" for r in singles["17 CFR 240.10b-5"])
    assert all(r.metadata["timestamp"] == "2024-06-01" for r in singles["17 CFR 240.10b-5-note"])
    pairs = [r for r in result.records if len(r.citations) == 2]
    assert pairs
    assert all(r.metadata["timestamp"] == "2024-06-01" for r in pairs)


def test_build_picks_the_latest_cited_date_by_instant_not_text(tmp_path):
    # -05:00 midnight is 05:00 UTC, later than 04:00 UTC, though its text sorts first.
    _write_dated_provision(tmp_path, "a.md", "X 1", '"2024-01-01T00:00:00-05:00"')
    _write_dated_provision(tmp_path, "b.md", "X 2", '"2024-01-01T04:00:00Z"')
    result = build([LocalTextAdapter(tmp_path)])
    (pair,) = [r for r in result.records if len(r.citations) == 2]
    assert datetime.fromisoformat(pair.metadata["timestamp"]) == datetime.fromisoformat(
        "2024-01-01T00:00:00-05:00"
    )


def test_build_leaves_timestamp_unset_when_a_cited_provision_has_no_date(tmp_path):
    _write_dated_provision(tmp_path, "a.md", "X 1", "2024-01-01")
    _write_dated_provision(tmp_path, "b.md", "X 2")
    result = build([LocalTextAdapter(tmp_path)])
    dated = [r for r in result.records if r.citations == ["X 1"]]
    undated = [r for r in result.records if r.citations == ["X 2"]]
    pairs = [r for r in result.records if len(r.citations) == 2]
    assert dated and all(r.metadata["timestamp"] == "2024-01-01" for r in dated)
    assert undated and all("timestamp" not in r.metadata for r in undated)
    assert pairs and all("timestamp" not in r.metadata for r in pairs)


def test_build_leaves_timestamp_unset_when_cited_dates_mix_awareness(tmp_path):
    _write_dated_provision(tmp_path, "a.md", "X 1", '"2024-01-01T00:00:00Z"')
    _write_dated_provision(tmp_path, "b.md", "X 2", "2024-06-01")
    result = build([LocalTextAdapter(tmp_path)])
    pairs = [r for r in result.records if len(r.citations) == 2]
    assert pairs and all("timestamp" not in r.metadata for r in pairs)


def test_build_never_overwrites_an_existing_record_timestamp(tmp_path, monkeypatch):
    _write_dated_provision(tmp_path, "a.md", "X 1", "2024-01-01")
    _write_dated_provision(tmp_path, "b.md", "X 2", "2024-06-01")
    generate = TemplateGenerator.generate

    def already_stamped(self, provisions):
        records = generate(self, provisions)
        for record in records:
            record.metadata["timestamp"] = "1999-01-01"
        return records

    monkeypatch.setattr(TemplateGenerator, "generate", already_stamped)
    result = build([LocalTextAdapter(tmp_path)])
    assert result.records
    assert all(r.metadata["timestamp"] == "1999-01-01" for r in result.records)


def test_build_without_provision_timestamps_adds_no_timestamp_metadata(examples_dir):
    result = build([LocalTextAdapter(examples_dir)])
    assert result.records
    assert all("timestamp" not in r.metadata for r in result.records)


def test_cli_build_time_split_uses_local_front_matter_timestamps(tmp_path, capsys):
    src = tmp_path / "corpus"
    src.mkdir()
    _write_dated_provision(src, "a.md", "X 1", "2024-01-01")
    _write_dated_provision(src, "b.md", "X 2", "2024-06-01")
    _write_dated_provision(src, "c.md", "X 3", "2024-12-01")
    out = tmp_path / "out"
    code = main(
        [
            "build",
            str(src),
            "-o",
            str(out),
            "--split-by",
            "time",
            "--split-at",
            "2024-09-01",
        ]
    )
    assert code == 0, capsys.readouterr().err
    provisions = {p.citation: p for p in read_provisions(out / "provisions.jsonl")}
    assert {p.timestamp for p in provisions.values()} == {
        "2024-01-01",
        "2024-06-01",
        "2024-12-01",
    }
    records = read_records(out / "records.jsonl")
    assert records
    cutoff = datetime(2024, 9, 1)
    for record in records:
        cited = [provisions[c] for c in record.citations]
        latest = max(datetime.fromisoformat(p.timestamp) for p in cited)
        assert datetime.fromisoformat(record.metadata["timestamp"]) == latest
        assert record.split == ("train" if latest < cutoff else "eval")
    assert {r.split for r in records} == {"train", "eval"}
