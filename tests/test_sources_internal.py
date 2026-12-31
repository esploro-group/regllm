"""Tests for the local-only internal interpretation reader."""

import json

import pytest

from regllm.errors import SourceError
from regllm.schema import Provision
from regllm.sources.internal import InternalDocumentsReader


def provision():
    return Provision(
        jurisdiction="US", regulator="SEC", instrument="17 CFR Part 240",
        provision_id="17 CFR 240.10b-5", title="Rule 10b-5",
        source_url="https://example.invalid/rule", source_licence="fictional fixture",
        text="It shall be unlawful to use a manipulative device.",
    )


FRONT = """---
doc_id: demo-opinion-001
title: Customer review interpretation
kind: opinion
owner: Fictional Compliance
issued: "2026-10-15"
reviewed: "2026-12-01"
status: current
supersedes: null
interprets:
  - 17 CFR 240.10b-5
jurisdictions:
  - US
confidentiality: internal
---
For this fictional test, enhanced review is required for unusual activity.
"""


def test_reads_markdown_and_sets_internal_only(tmp_path):
    (tmp_path / "opinion.md").write_text(FRONT, encoding="utf-8")
    (tmp_path / "policy.txt").write_text(FRONT.replace("demo-opinion-001", "demo-policy-002"), encoding="utf-8")
    rows = InternalDocumentsReader(tmp_path, [provision()]).interpretations()
    assert len(rows) == 2
    assert rows[0].position == "internal-only"
    assert rows[0].interprets == ["17 CFR 240.10b-5"]
    assert rows[0].provenance["provision_hashes"]["17 CFR 240.10b-5"] == provision().content_hash


def test_reads_json_and_jsonl(tmp_path):
    row = {
        "doc_id": "demo-json-003", "title": "Fictional policy", "kind": "policy",
        "owner": "Fictional Compliance", "issued": "2026-10-15", "status": "current",
        "interprets": ["17 CFR 240.10b-5"], "jurisdictions": ["US"],
        "confidentiality": "internal", "text": "Fictional policy text.",
    }
    (tmp_path / "a.json").write_text(json.dumps(row), encoding="utf-8")
    row["doc_id"] = "demo-jsonl-004"
    (tmp_path / "b.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    assert [r.doc_id for r in InternalDocumentsReader(tmp_path, [provision()]).interpretations()] == [
        "demo-json-003", "demo-jsonl-004"
    ]


def test_requires_interprets(tmp_path):
    (tmp_path / "bad.json").write_text(json.dumps({
        "doc_id": "bad", "title": "Bad", "kind": "policy", "owner": "Test",
        "issued": "2026-10-15", "status": "current", "jurisdictions": ["US"],
        "confidentiality": "internal", "text": "Text",
    }), encoding="utf-8")
    with pytest.raises(SourceError, match="interprets"):
        InternalDocumentsReader(tmp_path, [provision()]).interpretations()


def test_rejects_unknown_provision(tmp_path):
    (tmp_path / "bad.json").write_text(json.dumps({
        "doc_id": "bad", "title": "Bad", "kind": "policy", "owner": "Test",
        "issued": "2026-10-15", "status": "current", "interprets": ["UNKNOWN"],
        "jurisdictions": ["US"], "confidentiality": "internal", "text": "Text",
    }), encoding="utf-8")
    with pytest.raises(SourceError, match="unknown provision_id"):
        InternalDocumentsReader(tmp_path, [provision()]).interpretations()


def test_confidentiality_is_required(tmp_path):
    row = {
        "doc_id": "bad", "title": "Bad", "kind": "policy", "owner": "Test",
        "issued": "2026-10-15", "status": "current", "interprets": ["17 CFR 240.10b-5"],
        "jurisdictions": ["US"], "text": "Text",
    }
    (tmp_path / "bad.json").write_text(json.dumps(row), encoding="utf-8")
    with pytest.raises(SourceError, match="confidentiality"):
        InternalDocumentsReader(tmp_path, [provision()]).interpretations()


def test_jsonl_errors_include_line_number(tmp_path):
    valid = {
        "doc_id": "valid", "title": "Valid", "kind": "policy", "owner": "Test",
        "issued": "2026-10-15", "status": "current", "interprets": ["17 CFR 240.10b-5"],
        "jurisdictions": ["US"], "confidentiality": "internal", "text": "Text",
    }
    (tmp_path / "bad.jsonl").write_text(json.dumps(valid) + '\n{broken}\n', encoding="utf-8")
    with pytest.raises(SourceError, match=r"bad.jsonl:2"):
        InternalDocumentsReader(tmp_path, [provision()]).interpretations()


def test_refuses_pdf(tmp_path):
    (tmp_path / "policy.pdf").write_bytes(b"%PDF-1.4")
    with pytest.raises(SourceError, match="PDF"):
        InternalDocumentsReader(tmp_path, [provision()]).interpretations()


def test_never_calls_network(tmp_path, monkeypatch):
    import urllib.request

    (tmp_path / "opinion.md").write_text(FRONT, encoding="utf-8")

    def forbidden(*args, **kwargs):
        raise AssertionError("network access attempted")

    monkeypatch.setattr(urllib.request, "urlopen", forbidden)
    rows = InternalDocumentsReader(tmp_path, [provision()]).interpretations()
    assert len(rows) == 1
