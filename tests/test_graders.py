import pytest

from regllm.graders import WEIGHTS, citation_score, grade, verdict_score
from regllm.schema import Record


def _rec(task, reference, citations=("17 CFR 240.10b-5",)):
    return Record(
        id="t",
        task=task,
        messages=[{"role": "user", "content": "q"}],
        reference=reference,
        citations=list(citations),
        provenance={c: "sha256:" + "0" * 64 for c in citations},
    )


def test_weights_sum_to_one():
    assert abs(sum(WEIGHTS.values()) - 1) < 1e-9


def test_perfect_compliance_answer_scores_one():
    r = _rec(
        "compliance_check", "Yes. 17 CFR 240.10b-5 states: it is unlawful to employ any device"
    )
    g = grade(r, "Yes. 17 CFR 240.10b-5 states: it is unlawful to employ any device")
    assert g.verdict == 1.0 and g.citation == 1.0 and g.score == 1.0


def test_wrong_verdict_loses_verdict_share():
    r = _rec("compliance_check", "No. 17 CFR 240.10b-5 states: it is unlawful to employ any device")
    g = grade(r, "Yes. 17 CFR 240.10b-5 states: it is unlawful to employ any device")
    assert g.verdict == 0.0
    assert g.score <= WEIGHTS["citation"] + WEIGHTS["grounding"]


@pytest.mark.parametrize("opening", ["Yes.", "Perhaps."])
def test_verdict_gate_scores_a_wrong_or_missing_verdict_zero(opening):
    r = _rec("compliance_check", "No. 17 CFR 240.10b-5 states: it is unlawful to employ any device")
    answer = opening + " 17 CFR 240.10b-5 states: it is unlawful to employ any device"
    plain, gated = grade(r, answer), grade(r, answer, verdict_gate=True)
    assert plain.score == 0.6 and gated.score == 0.0
    assert (gated.citation, gated.grounding, gated.verdict) == (1.0, 1.0, 0.0)


def test_verdict_gate_leaves_right_verdicts_and_other_tasks_alone():
    text = "17 CFR 240.10b-5 states: it is unlawful to employ any device"
    check = _rec("compliance_check", "No. " + text)
    for r, answer in ((check, check.reference), (check, "No."), (_rec("qa", text), "Yes. " + text)):
        assert grade(r, answer, verdict_gate=True) == grade(r, answer)


def test_qa_without_citation_scores_below_with_citation():
    r = _rec("qa", "17 CFR 240.10b-5 requires: no manipulative or deceptive device")
    with_c = grade(r, "17 CFR 240.10b-5: no manipulative or deceptive device")
    without = grade(r, "No manipulative or deceptive device is allowed")
    assert with_c.verdict is None
    assert with_c.score > without.score
    assert without.citation == 0.0


def test_empty_answer_scores_zero():
    assert grade(_rec("qa", "17 CFR 240.10b-5 requires disclosure"), "").score == 0.0


@pytest.mark.parametrize(
    ("reference", "answer", "expected"),
    [
        ("Yes. The rule applies.", "**Yes** the rule applies.", 1.0),
        ("Yes. The rule applies.", "  yes, the rule applies.", 1.0),
        ("No. The rule does not apply.", "Nope", 0.0),
        ("No. The rule does not apply.", "Not really", 0.0),
        ("No. The rule does not apply.", "Noted.", 0.0),
        ("Yes. The rule applies.", "17 CFR 240.10b-5 states the rule.", 0.0),
    ],
)
def test_verdict_score_parsing(reference, answer, expected):
    r = _rec("compliance_check", reference)
    assert verdict_score(r, answer) == expected


@pytest.mark.parametrize(
    ("task", "reference"),
    [
        ("qa", "Yes. The rule applies."),
        ("compliance_check", "The rule applies."),
    ],
)
def test_verdict_score_not_applicable(task, reference):
    r = _rec(task, reference)
    assert verdict_score(r, "Yes. The rule applies.") is None


@pytest.mark.parametrize(
    ("citations", "answer", "expected"),
    [
        (("17 CFR 240.10b-5", "17 CFR 240.12b-2"), "17 CFR 240.10b-5", 0.5),
        (("17 CFR 240.10b-5",), "17  CFR\n240.10b-5", 1.0),
        (("17 CFR 240.10b-5",), "17 cfr 240.10B-5", 1.0),
        ((), "17 CFR 240.10b-5", 0.0),
    ],
)
def test_citation_score_edge_cases(citations, answer, expected):
    r = _rec("qa", "The rule applies.", citations=citations)
    assert citation_score(r, answer) == expected


def test_citation_score_does_not_match_longer_provision():
    r = _rec("qa", "The rule applies.", citations=("12 CFR 1005.2",))
    assert citation_score(r, "See 12 CFR 1005.20 for details.") == 0.0


@pytest.mark.parametrize(
    ("citation", "answer", "expected"),
    [
        ("12 CFR 1005.2", "See 12 CFR 1005.20 for details.", 0.0),
        ("12 CFR 1005.2", "See 12 CFR 1005.2.", 1.0),
        (
            "Regulation (EU) 2022/2554, Article 6(1)",
            "Under Regulation (EU) 2022/2554, Article 6(1), firms need a framework.",
            1.0,
        ),
        ("金融商品取引法第二十四条", "金融商品取引法第二十四条によれば、提出が必要です。", 1.0),
        ("17 CFR 240.10b", "See 17 CFR 240.10b-5.", 1.0),
    ],
)
def test_citation_boundaries(citation, answer, expected):
    record = _rec("qa", f"{citation} requires disclosure.", citations=(citation,))
    assert citation_score(record, answer) == expected
