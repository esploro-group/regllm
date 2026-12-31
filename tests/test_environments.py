import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from regllm.environments import (
    METRIC_NAMES,
    RecordIndex,
    load_split,
    record_from_json,
    record_info,
    record_to_row,
    response_text,
    score_metrics,
)
from regllm.graders import grade
from regllm.pipeline import build
from regllm.schema import Record
from regllm.sources import LocalTextAdapter

EXAMPLES = Path(__file__).resolve().parent.parent / "examples" / "corpus"


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    out = tmp_path_factory.mktemp("built")
    build([LocalTextAdapter(EXAMPLES)], out_dir=out)
    return out


def _rec(task="compliance_check", reference="No. 17 CFR 240.10b-5 makes it unlawful."):
    return Record(
        id="r1",
        task=task,
        messages=[
            {"role": "system", "content": "Answer with citations."},
            {"role": "user", "content": "Is it allowed?"},
        ],
        reference=reference,
        citations=["17 CFR 240.10b-5"],
        provenance={"17 CFR 240.10b-5": "sha256:" + "a" * 64},
        split="eval",
    )


def test_load_split_keeps_only_requested_split(built):
    train, evals, every = (load_split(built, s) for s in ("train", "eval", "all"))
    assert train and evals
    assert {r.split for r in train} == {"train"}
    assert {r.split for r in evals} == {"eval"}
    assert len(train) + len(evals) == len(every)
    assert load_split(built / "records.jsonl", "train") == train


def test_load_split_rejects_bad_split_and_missing_file(built, tmp_path):
    with pytest.raises(ValueError):
        load_split(built, "test")
    with pytest.raises(FileNotFoundError):
        load_split(tmp_path / "nope.jsonl")


def test_row_preserves_citations_and_round_trips_record():
    record = _rec()
    row = record_to_row(record)
    assert row["prompt"] == record.messages
    assert row["question"] == "Is it allowed?"
    assert row["answer"] == record.reference
    assert row["info"]["citations"] == record.citations
    assert row["info"]["split"] == "eval"
    assert record_from_json(row["info"]["record"]) == record
    json.dumps(row)  # plain JSON all the way down


def test_info_has_the_same_keys_for_every_record(built):
    keys = {tuple(sorted(record_info(r))) for r in load_split(built, "all")}
    assert len(keys) == 1


@pytest.mark.parametrize(
    "completion",
    [
        "Yes.",
        [{"role": "assistant", "content": "Yes."}],
        [{"role": "user", "content": "q"}, {"role": "assistant", "content": "Yes."}],
        {"role": "assistant", "content": [{"type": "text", "text": "Yes."}]},
        {"role": "assistant", "content": {"type": "text", "text": "Yes."}},
        SimpleNamespace(message=SimpleNamespace(content="Yes.")),
        [SimpleNamespace(role="assistant", content="Yes.")],
    ],
)
def test_response_text_handles_trainer_shapes(completion):
    assert response_text(completion) == "Yes."


def test_response_text_of_a_single_part_without_text_is_empty():
    image = {"type": "image_url", "image_url": "x"}
    assert response_text({"role": "assistant", "content": image}) == ""


def test_response_text_of_nothing_is_empty():
    assert response_text(None) == ""
    assert response_text([]) == ""


@pytest.mark.parametrize(
    "answer",
    ["No. 17 CFR 240.10b-5 makes it unlawful.", "Yes. 17 CFR 240.10b-5.", "no idea", ""],
)
def test_score_metrics_is_grade(answer):
    record = _rec()
    g = grade(record, answer)
    m = score_metrics(record, answer)
    assert tuple(m) == METRIC_NAMES
    assert (m["score"], m["citation"], m["grounding"], m["verdict"]) == (
        g.score,
        g.citation,
        g.grounding,
        g.verdict,
    )


def test_score_metrics_scores_labelled_compliance_verdict():
    record = replace(
        _rec(reference="escalate: A supervisor must review the request."),
        metadata={"labels": ["approve", "reject", "escalate"], "expected_label": "escalate"},
    )
    assert score_metrics(record, "Escalate: Ask a supervisor.")["verdict"] == 1.0
    assert score_metrics(record, "Approve: No review needed.")["verdict"] == 0.0


def test_score_metrics_reports_zero_verdict_when_not_applicable():
    record = _rec(task="qa", reference="17 CFR 240.10b-5 prohibits fraud.")
    assert grade(record, "x").verdict is None
    assert score_metrics(record, "x")["verdict"] == 0.0


def test_record_index_resolves_info_then_id_then_prompt():
    record = _rec()
    index = RecordIndex([record])
    info = record_info(record)
    assert index.resolve(info=info) == record
    assert index.resolve(info=json.dumps(info)) == record
    assert index.resolve(info={"record_id": "r1"}) == record
    assert index.resolve(prompt=record.messages) == record
    assert index.resolve(prompt="Is it allowed?") == record
    with pytest.raises(KeyError):
        index.resolve(info={}, prompt="something else")


def test_record_index_names_an_unknown_record_id():
    record = _rec()
    index = RecordIndex([record])
    with pytest.raises(KeyError, match="'nope'"):
        index.resolve(info={"record_id": "nope"})
    assert index.resolve(info={"record_id": "nope"}, prompt=record.prompt) == record
    with pytest.raises(KeyError, match="no info, id or prompt"):
        index.resolve(info={}, prompt="something else")


def test_record_index_resolves_a_single_user_message_prompt():
    record = _rec()
    index = RecordIndex([record])
    user_message = {"role": "user", "content": record.prompt}

    single_message = index.resolve(prompt=user_message)
    message_list = index.resolve(prompt=[user_message])

    assert single_message == message_list == record


def test_record_index_does_not_resolve_a_single_system_message_prompt():
    record = _rec()
    index = RecordIndex([record])

    with pytest.raises(KeyError):
        index.resolve(prompt={"role": "system", "content": record.prompt})


@pytest.mark.parametrize(
    "changes",
    [
        {"reference": "A different answer."},
        {
            "citations": ["Rule B"],
            "provenance": {"Rule B": "sha256:" + "b" * 64},
        },
        {
            "reference": "A different answer.",
            "citations": ["Rule B"],
            "provenance": {"Rule B": "sha256:" + "b" * 64},
        },
    ],
)
def test_record_index_rejects_ambiguous_prompt_but_resolves_info(changes):
    first = _rec()
    second = replace(first, id="r2", **changes)
    index = RecordIndex([first, second])
    for prompt in (first.prompt, f"  {first.prompt}  ", first.messages):
        with pytest.raises(KeyError, match=r"prompt matches more than one record.*info.*record_id"):
            index.resolve(prompt=prompt)
    for record in (first, second):
        assert index.resolve(info={"record_id": record.id}, prompt=first.prompt) == record
        assert index.resolve(info=record_info(record), prompt=first.prompt) == record
        assert index.resolve(info=json.dumps(record_info(record)), prompt=first.prompt) == record


def test_record_index_resolves_equivalent_records_by_prompt():
    first = _rec()
    second = replace(first, id="r2")
    index = RecordIndex([first, second])
    assert index.resolve(prompt=first.prompt) == first
    assert index.resolve(info={"record_id": second.id}) == second


def test_record_index_keeps_prompt_ambiguous_after_equivalent_record():
    first = _rec()
    second = replace(first, id="r2", reference="A different answer.")
    third = replace(first, id="r3")
    index = RecordIndex([first, second, third])
    with pytest.raises(KeyError, match="prompt matches more than one record"):
        index.resolve(prompt=first.prompt)
