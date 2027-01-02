"""Tests for internal-document templates: firm_position, firm_reasoning, superseded_check (#52)."""

from __future__ import annotations

from regllm.checks import run_checks
from regllm.generate.templates import TemplateConfig, TemplateGenerator
from regllm.schema import INTERNAL_POSITION, Interpretation
from tests.conftest import make_provision

FIRM_CURRENT_TEXT = """Fictional example: Example Firm is not a real firm.

## Conclusion

A complaint that arrives by email starts the five-business-day period on the
day it reaches any monitored inbox, not the day the complaints team logs it.

## Reasoning

NCR 4.1 counts from "receiving" the complaint, and the firm receives an email
when it reaches a mailbox the firm monitors.
"""

FIRM_SUPERSEDED_TEXT = """Fictional example: retired opinion.

## Conclusion

Superseded guidance: wait until the complaints team logs the email.

## Reasoning

Retired operational assumption before monitored inbox rules.
"""


def _ncr_provision():
    return make_provision(
        jurisdiction="ZZ",
        regulator="EXF",
        instrument="NCR",
        provision_id="NCR 4.1",
        title="Acknowledging complaints",
        text=(
            "A firm must send a written acknowledgement within five business days "
            "of receiving a complaint."
        ),
        position="ships",
    )


def _current_interp() -> Interpretation:
    return Interpretation(
        doc_id="exf-op-2026-014",
        title="Acknowledging complaints received by email",
        kind="opinion",
        owner="Compliance Advisory",
        issued="2026-11-02",
        reviewed="2026-12-01",
        status="current",
        supersedes="exf-op-2025-031",
        interprets=["NCR 4.1"],
        jurisdictions=["ZZ"],
        text=FIRM_CURRENT_TEXT,
        confidentiality="internal",
    )


def _superseded_interp() -> Interpretation:
    return Interpretation(
        doc_id="exf-op-2025-031",
        title="Legacy email complaint acknowledgement",
        kind="opinion",
        owner="Compliance Advisory",
        issued="2025-01-10",
        status="superseded",
        interprets=["NCR 4.1"],
        jurisdictions=["ZZ"],
        text=FIRM_SUPERSEDED_TEXT,
        confidentiality="restricted",
    )


def test_firm_position_never_uses_superseded_document() -> None:
    prov = _ncr_provision()
    superseded = _superseded_interp()
    current = _current_interp()

    gen = TemplateGenerator(
        TemplateConfig(templates=("firm_position", "firm_reasoning")),
        interpretations=[superseded, current],
    )
    records = gen.generate([prov])

    assert [r.metadata["template"] for r in records] == ["firm_position", "firm_reasoning"]
    for rec in records:
        assert rec.metadata["doc_id"] == "exf-op-2026-014"
        assert "Superseded guidance" not in rec.reference
        assert "Retired operational" not in rec.reference

    only_superseded = TemplateGenerator(
        TemplateConfig(templates=("firm_position", "firm_reasoning")),
        interpretations=[superseded],
    ).generate([prov])
    assert only_superseded == []


def test_internal_templates_golden_records_and_metadata() -> None:
    prov = _ncr_provision()
    current = _current_interp()
    superseded = _superseded_interp()

    gen = TemplateGenerator(
        TemplateConfig(templates=("firm_position", "firm_reasoning", "superseded_check")),
        interpretations=[current, superseded],
    )
    records = gen.generate([prov])

    assert [r.metadata["template"] for r in records] == [
        "firm_position",
        "firm_reasoning",
        "superseded_check",
        "superseded_check",
    ]

    pos_rec, reason_rec, cur_check, sup_check = records

    assert pos_rec.task == "qa"
    assert pos_rec.citations == ["NCR 4.1", "exf-op-2026-014"]
    assert pos_rec.provenance == {
        "NCR 4.1": prov.content_hash,
        "exf-op-2026-014": current.content_hash,
    }
    assert "monitored inbox" in pos_rec.reference
    assert "NCR 4.1" in pos_rec.reference
    assert "exf-op-2026-014" in pos_rec.reference
    assert pos_rec.metadata["position"] == INTERNAL_POSITION
    assert pos_rec.metadata["interpretations"] == ["exf-op-2026-014"]
    assert pos_rec.metadata["confidentiality"] == "internal"

    assert reason_rec.task == "qa"
    assert "receives an email" in reason_rec.reference
    assert reason_rec.metadata["position"] == INTERNAL_POSITION

    assert cur_check.task == "compliance_check"
    assert cur_check.metadata["expected_label"] == "yes"
    assert cur_check.reference.startswith("Yes.")

    assert sup_check.task == "compliance_check"
    assert sup_check.metadata["expected_label"] == "no"
    assert sup_check.reference.startswith("No.")
    assert "exf-op-2026-014" in sup_check.reference
    assert sup_check.metadata["confidentiality"] == "restricted"
    assert sup_check.metadata["position"] == INTERNAL_POSITION

    report = run_checks(records, [prov], interpretations=[current, superseded])
    assert report.failed == []


def test_internal_templates_deterministic_and_skip_missing_sections() -> None:
    prov = _ncr_provision()
    no_sections = Interpretation(
        doc_id="exf-memo-empty-sections",
        title="Short memo",
        kind="memo",
        owner="Compliance Advisory",
        issued="2026-12-01",
        status="current",
        interprets=["NCR 4.1"],
        jurisdictions=["ZZ"],
        text="General note without section headings.",
        confidentiality="internal",
    )

    cfg = TemplateConfig(templates=("firm_position", "firm_reasoning", "superseded_check"))
    first = TemplateGenerator(cfg, interpretations=[no_sections]).generate([prov])
    second = TemplateGenerator(cfg, interpretations=[no_sections]).generate([prov])

    assert [r.to_dict() for r in first] == [r.to_dict() for r in second]
    assert [r.metadata["template"] for r in first] == ["superseded_check"]
    assert TemplateGenerator(cfg).generate([prov]) == []
