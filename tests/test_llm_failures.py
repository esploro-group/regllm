"""Offline model failure matrix at the completion, build and CLI boundaries."""

import json
from types import SimpleNamespace

import pytest

from regllm.cli import main
from regllm.errors import RegllmError
from regllm.generate import llm
from regllm.generate.llm import LLMGenerator
from regllm.pipeline import BuildConfig, build
from regllm.schema import read_provisions, read_records
from regllm.sources import LocalTextAdapter
from tests.conftest import ROOT


class ProviderError(Exception):
    def __init__(self, status_code):
        super().__init__("synthetic provider error")
        self.status_code = status_code


class RateLimitError(Exception):
    pass


class InternalServerError(Exception):
    pass


class Timeout(Exception):
    # Some SDKs use a generic status for timeouts; the class takes precedence.
    status_code = 500


class FakeCompletion:
    def __init__(self, outcomes):
        self.outcomes = iter(outcomes)
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        outcome = next(self.outcomes)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def response(content, *, refusal=None, finish_reason="stop", as_object=False):
    message = {"content": content, "refusal": refusal}
    if as_object:
        return SimpleNamespace(
            choices=[
                SimpleNamespace(message=SimpleNamespace(**message), finish_reason=finish_reason)
            ]
        )
    return {"choices": [{"message": message, "finish_reason": finish_reason}]}


def valid_content(provision):
    return json.dumps(
        {
            "question": "What must the firm do in this situation?",
            "answer": f"{provision.citation} states: {provision.text}",
        }
    )


@pytest.fixture
def source_dir():
    return ROOT / "docs" / "demos" / "fictional-rules"


@pytest.fixture
def provisions(source_dir):
    return list(LocalTextAdapter(source_dir).provisions())


@pytest.mark.parametrize("as_object", [False, True], ids=["mapping", "sdk_object"])
@pytest.mark.parametrize(
    "mode, kept, failures",
    [
        ("valid", 3, {}),
        ("trailing_comma", 0, {"not_json": 3}),
        ("fenced", 2, {"checks_failed": 1}),
        ("refusal", 0, {"refused": 3}),
        ("truncated", 0, {"truncated": 3}),
        ("free_text", 0, {"not_json": 3}),
        ("middle_500", 2, {"server_error": 1}),
        (429, 0, {"rate_limited": 3}),
        (500, 0, {"server_error": 3}),
        (504, 0, {"timeout": 3}),
    ],
)
def test_cli_failure_matrix(
    source_dir, provisions, tmp_path, monkeypatch, capsys, mode, kept, failures, as_object
):
    outcomes = []
    for index, provision in enumerate(provisions):
        content = valid_content(provision)
        options = {"as_object": as_object}
        if isinstance(mode, int):
            outcomes.append(ProviderError(mode))
            continue
        if mode == "middle_500" and index == 1:
            outcomes.append(InternalServerError("retries exhausted"))
            continue
        if mode == "trailing_comma":
            content = content[:-1] + ",}"
        elif mode == "fenced":
            if index == 1:
                content = json.dumps(
                    {"question": "What should the firm do?", "answer": "Purple cats chase moons."}
                )
            content = f"```json\n{content}\n```"
        elif mode == "refusal":
            content = None
            options["refusal"] = "I cannot answer this request."
        elif mode == "truncated":
            content = content[: len(content) // 2]
            options["finish_reason"] = "length"
        elif mode == "free_text":
            content = "This response contains no JSON."
        outcomes.append(response(content, **options))
    completion = FakeCompletion(outcomes)
    monkeypatch.setattr(llm, "_litellm_completion", lambda: completion)
    out = tmp_path / "out"
    status = main(["build", str(source_dir), "--llm-model", "test-model", "-o", str(out)])

    assert status == (1 if kept == 0 else 0)
    assert len(completion.calls) == 3
    assert all(call["model"] == "test-model" for call in completion.calls)
    records = read_records(out / "records.jsonl")
    assert len(read_provisions(out / "provisions.jsonl")) == 3
    assert sum(r.generator == "template" for r in records) == 18
    assert sum(r.task == "scenario" for r in records) == kept
    output = capsys.readouterr()
    summary = next(line for line in output.out.splitlines() if line.startswith("model step:"))
    expected = f"model step: 3 asked, {kept} kept, {3 - kept} dropped"
    if failures:
        detail = ", ".join(f"{count} {reason}" for reason, count in sorted(failures.items()))
        expected += f" ({detail})"
    assert summary == expected
    assert "Traceback" not in output.err
    assert ("output files were written" in output.err) == (status == 1)
    if mode == "fenced":
        (rejected,) = [
            json.loads(line) for line in (out / "rejected.jsonl").read_text().splitlines()
        ]
        assert [failure["check"] for failure in rejected["failures"]] == ["grounded"]


@pytest.mark.parametrize(
    "error, reason",
    [
        (ProviderError(429), "rate_limited"),
        (RateLimitError("retries exhausted"), "rate_limited"),
        (ProviderError(500), "server_error"),
        (ProviderError(503), "server_error"),
        (InternalServerError("retries exhausted"), "server_error"),
        (ProviderError(504), "timeout"),
        (ProviderError(408), "timeout"),
        (Timeout("retries exhausted"), "timeout"),
        (TimeoutError("request timed out"), "timeout"),
        (ConnectionError("connection closed"), "connection_error"),
        (ProviderError(401), "provider_error"),
    ],
)
def test_error_in_middle_keeps_later_scenarios(provisions, error, reason):
    completion = FakeCompletion(
        [response(valid_content(provisions[0])), error, response(valid_content(provisions[2]))]
    )
    generator = LLMGenerator("test-model", completion=completion)
    records = generator.generate(provisions)
    assert [r.citations for r in records] == [[provisions[0].citation], [provisions[2].citation]]
    assert len(completion.calls) == generator.report.asked == 3
    assert generator.report.kept == 2
    assert generator.report.failures == {reason: 1}


def test_provider_internal_recovery_counts_as_one_call(provisions):
    provider = FakeCompletion(
        [
            response(valid_content(provisions[0])),
            InternalServerError("transient error"),
            response(valid_content(provisions[1])),
            response(valid_content(provisions[2])),
        ]
    )

    def completion(**kwargs):
        # Emulate the SDK boundary: its retry succeeds before returning to regllm.
        try:
            return provider(**kwargs)
        except InternalServerError:
            return provider(**kwargs)

    generator = LLMGenerator("test-model", completion=completion)
    assert len(generator.generate(provisions)) == 3
    assert len(provider.calls) == 4
    assert generator.report.asked == generator.report.kept == 3
    assert generator.report.failures == {}


@pytest.mark.parametrize("as_object", [False, True])
@pytest.mark.parametrize(
    "content, options, reason",
    [
        (None, {"refusal": "Cannot answer"}, "refused"),
        ('{"question":"Q?","answer":"A."}', {"refusal": "Cannot answer"}, "refused"),
        (None, {"finish_reason": "content_filter"}, "refused"),
        ('{"question":"Q?","answer":"A."}', {"finish_reason": "length"}, "truncated"),
        (None, {}, "not_json"),
        ([], {}, "not_json"),
        ({"text": "unexpected"}, {}, "not_json"),
        ("null", {}, "missing_fields"),
        ('[{"question":"Q?","answer":"A."}]', {}, "missing_fields"),
        ("{}", {}, "missing_fields"),
        ('{"question":"Q?"}', {}, "missing_fields"),
        ('{"question":"Q?","answer":null}', {}, "missing_fields"),
        ('{"question":[],"answer":"A."}', {}, "missing_fields"),
        ('{"question":"Q?","answer":{}}', {}, "missing_fields"),
        ('{"question":true,"answer":12}', {}, "missing_fields"),
        ('{"question":"  ","answer":"A."}', {}, "missing_fields"),
    ],
)
def test_unusable_reply_has_one_reason(provision, content, options, reason, as_object):
    completion = FakeCompletion([response(content, as_object=as_object, **options)])
    generator = LLMGenerator("test-model", completion=completion)
    assert generator.generate([provision]) == []
    assert generator.report.asked == generator.report.dropped == 1
    assert generator.report.kept == 0
    assert generator.report.failures == {reason: 1}


@pytest.mark.parametrize("reply", [None, {}, {"choices": []}, {"choices": [{}]}])
def test_incomplete_response_is_reported(provision, reply):
    generator = LLMGenerator("test-model", completion=FakeCompletion([reply]))
    assert generator.generate([provision]) == []
    assert generator.report.failures == {"not_json": 1}


@pytest.mark.parametrize("error", [RuntimeError("bug"), TypeError("bug"), AssertionError("bug")])
def test_unexpected_completion_errors_are_not_hidden(provision, error):
    generator = LLMGenerator("test-model", completion=FakeCompletion([error]))
    with pytest.raises(type(error), match="bug"):
        generator.generate([provision])


def test_missing_extra_remains_an_error(provision, monkeypatch):
    def missing_dependency():
        raise RegllmError("LLM enrichment needs the optional 'llm' extra")

    monkeypatch.setattr(llm, "_litellm_completion", missing_dependency)
    generator = LLMGenerator("test-model")
    with pytest.raises(RegllmError, match="optional 'llm' extra"):
        generator.generate([provision])
    assert generator.report.asked == 0


def test_report_resets_for_each_generate(provision):
    completion = FakeCompletion([ProviderError(429), response(valid_content(provision))])
    generator = LLMGenerator("test-model", completion=completion)
    assert generator.generate([provision]) == []
    assert len(generator.generate([provision])) == 1
    assert generator.report.asked == generator.report.kept == 1
    assert generator.report.failures == {}


@pytest.mark.parametrize(
    "failure_count, limit, expected_status",
    [(0, 0, 0), (1, None, 0), (3, None, 1), (1, 0, 1), (1, 1, 0), (2, 1, 1), (3, 3, 0)],
)
def test_failure_limit_is_applied_after_writing(
    source_dir, provisions, tmp_path, monkeypatch, capsys, failure_count, limit, expected_status
):
    completion = FakeCompletion(
        [
            ProviderError(429) if index < failure_count else response(valid_content(provision))
            for index, provision in enumerate(provisions)
        ]
    )
    monkeypatch.setattr(llm, "_litellm_completion", lambda: completion)
    args = ["build", str(source_dir), "--llm-model", "test-model", "-o", str(tmp_path)]
    if limit is not None:
        args.extend(["--llm-max-failures", str(limit)])
    assert main(args) == expected_status
    assert len(completion.calls) == 3
    assert len(read_records(tmp_path / "records.jsonl")) == 21 - failure_count
    output = capsys.readouterr()
    if expected_status:
        assert "output files were written" in output.err
        if limit is not None:
            assert f"exceeded --llm-max-failures {limit}" in output.err


def test_build_result_exposes_mixed_failure_counts(source_dir, provisions, tmp_path, monkeypatch):
    completion = FakeCompletion(
        [ProviderError(429), response(None, refusal="Cannot answer"), response("not JSON")]
    )
    monkeypatch.setattr(llm, "_litellm_completion", lambda: completion)
    result = build(
        [LocalTextAdapter(source_dir)], BuildConfig(llm_model="test-model"), out_dir=tmp_path
    )
    assert result.llm_failed
    assert result.llm_report.asked == result.llm_report.dropped == len(provisions)
    assert result.llm_report.kept == 0
    assert result.llm_report.failures == {"rate_limited": 1, "refused": 1, "not_json": 1}
    assert result.llm_report.summary() == (
        "model step: 3 asked, 0 kept, 3 dropped (1 not_json, 1 rate_limited, 1 refused)"
    )
    assert len(result.records) == 18


@pytest.mark.parametrize("limit", [-1, 1.5, "1", True])
def test_invalid_failure_limit(limit):
    with pytest.raises(ValueError, match="--llm-max-failures"):
        BuildConfig(llm_max_failures=limit)


def test_llm_generator_rejects_blank_model_name():
    with pytest.raises(RegllmError, match="model name is required"):
        LLMGenerator("   ")


@pytest.mark.parametrize("blank", ["", "   "], ids=["empty", "spaces"])
def test_cli_rejects_blank_llm_model_before_calling(
    source_dir, tmp_path, monkeypatch, capsys, blank
):
    completion = FakeCompletion([])
    monkeypatch.setattr(llm, "_litellm_completion", lambda: completion)
    out = tmp_path / "out"
    assert main(["build", str(source_dir), "--llm-model", blank, "-o", str(out)]) == 1
    err = capsys.readouterr().err
    assert "--llm-model" in err and "needs a model name" in err
    assert not completion.calls
    assert not out.exists()


def test_cli_rejects_negative_failure_limit_before_calling(
    source_dir, tmp_path, monkeypatch, capsys
):
    completion = FakeCompletion([])
    monkeypatch.setattr(llm, "_litellm_completion", lambda: completion)
    out = tmp_path / "out"
    assert (
        main(
            [
                "build",
                str(source_dir),
                "--llm-model",
                "test-model",
                "--llm-max-failures",
                "-1",
                "-o",
                str(out),
            ]
        )
        == 1
    )
    assert "--llm-max-failures must be a non-negative integer" in capsys.readouterr().err
    assert not completion.calls
    assert not out.exists()


def test_build_without_model_has_no_model_report(source_dir, monkeypatch):
    def unexpected_dependency():
        raise AssertionError("model dependency must remain optional")

    monkeypatch.setattr(llm, "_litellm_completion", unexpected_dependency)
    result = build([LocalTextAdapter(source_dir)])
    assert result.llm_report is None
    assert not result.llm_failed
