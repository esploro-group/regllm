import json

import pytest

from regllm.checks import PLACEHOLDER_RE
from regllm.generate import TemplateConfig, TemplateGenerator
from regllm.generate.llm import LLMGenerator
from regllm.schema import Provision
from regllm.sources import LocalTextAdapter
from regllm.text import split_sentences, word_tokens
from tests.conftest import make_provision


@pytest.fixture
def corpus(examples_dir):
    return list(LocalTextAdapter(examples_dir).provisions())


@pytest.fixture
def records(corpus):
    return TemplateGenerator().generate(corpus)


def test_module_docstring_lists_all_templates():
    from regllm.generate import templates

    for name in templates.ALL_TEMPLATES:
        assert f"``{name}``" in templates.__doc__


def test_generates_every_template_task(records):
    assert {r.task for r in records} == {"qa", "definition", "compliance_check", "comparison"}


def test_every_record_cites_a_known_provision(records, corpus):
    by_id = {p.citation: p for p in corpus}
    for r in records:
        r.validate()
        assert r.citations
        for c in r.citations:
            assert c in by_id
            assert r.provenance[c] == by_id[c].content_hash
            assert c in r.reference


def test_no_placeholders(records):
    for r in records:
        assert "[" not in r.reference
        for text in [r.reference, r.prompt]:
            assert not PLACEHOLDER_RE.search(text), text


def test_answers_quote_source_sentences(records, corpus):
    by_id = {p.citation: p for p in corpus}
    for r in records:
        source = " ".join(by_id[c].text for c in r.citations)
        sentences = split_sentences(source)
        # Source sentences may contain typographic quotes themselves, so look
        # for each quoted source sentence rather than parsing the quotes.
        assert any(f"“{s}”" in r.reference for s in sentences), r.reference


def test_compliance_checks_have_yes_and_no(records):
    checks = [r for r in records if r.task == "compliance_check"]
    expected = {r.metadata["expected"] for r in checks}
    assert expected == {"yes", "no"}
    for r in checks:
        assert r.reference.startswith("Yes." if r.metadata["expected"] == "yes" else "No.")


def test_compliance_checks_flip_capitalised_obligation():
    p = make_provision(text="(1) Shall retain each record for five years.")
    checks = TemplateGenerator(TemplateConfig(templates=("compliance_check",))).generate([p])
    assert len(checks) == 2
    assert {r.metadata["expected"] for r in checks} == {"yes", "no"}


def test_deterministic(corpus):
    a = [r.to_dict() for r in TemplateGenerator().generate(corpus)]
    b = [r.to_dict() for r in TemplateGenerator().generate(corpus)]
    assert a == b
    assert len({r["id"] for r in a}) == len(a)


def test_closed_book_omits_text(corpus):
    gen = TemplateGenerator(TemplateConfig(include_context=False))
    for r in gen.generate(corpus):
        assert "Provision text" not in r.prompt
        assert r.metadata["context"] == "closed_book"


def test_template_selection():
    gen = TemplateGenerator(TemplateConfig(templates=("definition",)))
    assert gen.generate([make_provision()]) == []
    with pytest.raises(ValueError, match="unknown template"):
        TemplateGenerator(TemplateConfig(templates=("essay",)))


@pytest.mark.parametrize("limit", [0, -1, 1.5, "3", True, False])
def test_rejects_invalid_max_items(limit):
    with pytest.raises(ValueError, match="max_items_per_template"):
        TemplateGenerator(TemplateConfig(max_items_per_template=limit))


def test_max_items_limits_obligation_sentences_before_pairing():
    first = "A firm shall keep records."
    second = "A firm must report changes."
    provision = make_provision(text=f"{first} {second}")
    config = TemplateConfig(templates=("compliance_check",), max_items_per_template=1)

    checks = TemplateGenerator(config).generate([provision])

    assert len(checks) == 2
    assert {r.reference.split()[0] for r in checks} == {"Yes.", "No."}
    for record in checks:
        assert first in record.reference
        assert second not in record.reference


def test_rejects_empty_template_list():
    with pytest.raises(ValueError, match="at least one template"):
        TemplateGenerator(TemplateConfig(templates=()))


def test_provision_without_obligation_still_described():
    p = make_provision(text="This part applies to brokers. It covers all accounts.")
    (r,) = TemplateGenerator(TemplateConfig(templates=("requirement_qa",))).generate([p])
    assert "What does" in r.prompt and r.prompt.endswith("provide?")
    assert "applies to brokers" in r.reference


@pytest.mark.parametrize(
    "left, right, verb",
    [
        ("Firms must keep records.", "Brokers shall file reports.", "require"),
        ("This part applies to firms.", "This section lists the forms.", "provide"),
        ("Firms must keep records.", "This section lists the forms.", "say"),
        ("This part applies to firms.", "Brokers shall file reports.", "say"),
    ],
)
def test_comparison_question_wording(left, right, verb):
    def provision(citation, text):
        return Provision(
            "US",
            "SEC",
            "Reg X",
            citation,
            "Example",
            "https://example.com",
            "public domain",
            text=text,
            position="ships",
        )

    pair = [provision("X 1", left), provision("X 2", right)]
    config = TemplateConfig(templates=("comparison",), include_context=False)
    (record,) = TemplateGenerator(config).generate(pair)
    assert record.prompt == f"Compare what X 1 (Example) and X 2 (Example) {verb}."


def test_llm_generator_uses_injected_completion(provision):
    calls = []

    reply = {
        "question": "A firm wants to delete a ledger early. May it?",
        "answer": "No. 1 TEST 1.1 says the firm must not destroy a record "
        "before the retention period ends.",
    }

    def fake_completion(**kwargs):
        calls.append(kwargs)
        return {"choices": [{"message": {"content": json.dumps(reply)}}]}

    (r,) = LLMGenerator("test-model", completion=fake_completion).generate([provision])
    assert calls and calls[0]["model"] == "test-model"
    assert r.task == "scenario"
    assert r.metadata["context"] == "open_book"
    assert provision.text in r.prompt
    assert r.generator == "llm:test-model"
    assert r.citations == [provision.citation]
    assert set(word_tokens("retention period")) <= set(word_tokens(r.reference))


def test_llm_generator_skips_unparseable_reply(provision):
    gen = LLMGenerator("m", completion=lambda **_: {"choices": [{"message": {"content": "no"}}]})
    assert gen.generate([provision]) == []


def test_llm_generator_closed_book_omits_provision_from_record(provision):
    calls = []

    def fake_completion(**kwargs):
        calls.append(kwargs)
        return {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "question": "May a firm delete the ledger?",
                                "answer": f"No. {provision.citation} prohibits early deletion.",
                            }
                        )
                    }
                }
            ]
        }

    (record,) = LLMGenerator("m", completion=fake_completion, include_context=False).generate(
        [provision]
    )
    assert provision.text in calls[0]["messages"][0]["content"]
    assert provision.text not in record.prompt
    assert record.prompt == "May a firm delete the ledger?"
    assert record.metadata["context"] == "closed_book"
