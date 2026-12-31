"""Tests for the local-only internal interpretation reader."""
import importlib
import inspect
import json
import sys
from pathlib import Path

import pytest

from regllm.errors import SourceError
from regllm.schema import Provision
from regllm.sources.internal import InternalDocumentsReader


def provision(**overrides):
    data = {
        "jurisdiction": "US", "regulator": "SEC", "instrument": "17 CFR Part 240",
        "provision_id": "17 CFR 240.10b-5", "title": "Rule 10b-5",
        "source_url": "https://example.invalid/rule", "source_licence": "fictional fixture",
        "text": "It shall be unlawful to use a manipulative device.",
    }
    data.update(overrides)
    return Provision(**data)


FRONT = """---
doc_id: demo-opinion-001
title: Customer review interpretation
kind: opinion
owner: Example Firm Compliance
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
Fictional text for the test.
"""


def row(**changes):
    data = {
        "doc_id": "demo-json-001", "title": "Fictional policy", "kind": "policy",
        "owner": "Example Firm Compliance", "issued": "2026-10-15", "status": "current",
        "interprets": ["17 CFR 240.10b-5"], "jurisdictions": ["US"],
        "confidentiality": "internal", "text": "Fictional policy text.",
    }
    data.update(changes)
    return data


def test_reads_markdown_and_sets_internal_only(tmp_path):
    (tmp_path / "opinion.md").write_text(FRONT, encoding="utf-8")
    (tmp_path / "policy.txt").write_text(
        FRONT.replace("demo-opinion-001", "demo-policy-002"), encoding="utf-8"
    )
    results = InternalDocumentsReader(tmp_path, [provision()]).interpretations()
    assert len(results) == 2
    assert results[0].position == "internal-only"
    assert results[0].provenance["provision_hashes"]["17 CFR 240.10b-5"] == provision().content_hash


def test_reads_checked_in_fixture():
    folder = Path(__file__).parent / "fixtures" / "internal"
    results = InternalDocumentsReader(folder, [provision()]).interpretations()
    assert results[0].owner == "Example Firm Compliance"


def test_json_and_jsonl_hash_each_record(tmp_path):
    one, two = row(), row(doc_id="demo-json-002", text="Other text.")
    (tmp_path / "list.json").write_text(json.dumps([one, two]), encoding="utf-8")
    (tmp_path / "rows.jsonl").write_text(
        json.dumps(one) + "\n" + json.dumps(two) + "\n", encoding="utf-8"
    )
    results = InternalDocumentsReader(tmp_path, [provision()]).interpretations()
    assert len(results) == 4
    assert results[0].provenance["sha256"] != results[1].provenance["sha256"]
    assert results[2].provenance["line"] == 1
    assert results[3].provenance["line"] == 2


def test_resolves_text_ref(tmp_path):
    (tmp_path / "body.txt").write_text("Referenced text.", encoding="utf-8")
    data = row()
    data.pop("text")
    data["text_ref"] = "body.txt"
    (tmp_path / "opinion.json").write_text(json.dumps(data), encoding="utf-8")
    result = InternalDocumentsReader(tmp_path, [provision()]).interpretations()[0]
    assert result.text == "Referenced text."
    assert result.text_ref == "body.txt"
    assert len(InternalDocumentsReader(tmp_path, [provision()]).interpretations()) == 1


def test_rejects_text_ref_outside_root(tmp_path):
    (tmp_path.parent / "outside.txt").write_text("Not allowed.", encoding="utf-8")
    data = row()
    data.pop("text")
    data["text_ref"] = "../outside.txt"
    (tmp_path / "opinion.json").write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(SourceError, match="outside"):
        InternalDocumentsReader(tmp_path, [provision()]).interpretations()


@pytest.mark.parametrize("changes, message", [
    ({"interprets": None}, "interprets"),
    ({"interprets": ["UNKNOWN"]}, "unknown provision_id"),
    ({"confidentiality": None}, "confidentiality"),
    ({"unexpected": True}, "unexpected"),
    ({"supersedes": 7}, "supersedes"),
    ({"interprets": ["17 CFR 240.10b-5", "17 CFR 240.10b-5"]}, "duplicate"),
])
def test_rejects_invalid_fields(tmp_path, changes, message):
    (tmp_path / "bad.json").write_text(json.dumps(row(**changes)), encoding="utf-8")
    with pytest.raises(SourceError, match=message):
        InternalDocumentsReader(tmp_path, [provision()]).interpretations()


def test_rejects_unclosed_front_matter(tmp_path):
    (tmp_path / "bad.md").write_text("---\ndoc_id: broken\n", encoding="utf-8")
    with pytest.raises(SourceError, match="never closed"):
        InternalDocumentsReader(tmp_path, [provision()]).interpretations()


def test_rejects_front_matter_text_and_body(tmp_path):
    content = FRONT.replace(
        "confidentiality: internal", "confidentiality: internal\ntext: inline"
    )
    (tmp_path / "bad.md").write_text(content, encoding="utf-8")
    with pytest.raises(SourceError, match="not both"):
        InternalDocumentsReader(tmp_path, [provision()]).interpretations()


def test_duplicate_doc_id_names_both_files(tmp_path):
    (tmp_path / "one.md").write_text(FRONT, encoding="utf-8")
    (tmp_path / "two.md").write_text(FRONT, encoding="utf-8")
    with pytest.raises(SourceError, match="first seen in"):
        InternalDocumentsReader(tmp_path, [provision()]).interpretations()


def test_provision_without_loaded_text_is_source_error(tmp_path):
    (tmp_path / "bad.json").write_text(json.dumps(row()), encoding="utf-8")
    with pytest.raises(SourceError, match="cannot hash provision_id"):
        InternalDocumentsReader(
            tmp_path, [provision(text=None, text_ref="missing.txt")]
        ).interpretations()


def test_refuses_direct_pdf_and_pdf_only_folder(tmp_path):
    direct = tmp_path / "policy.pdf"
    direct.write_bytes(b"%PDF-1.4")
    with pytest.raises(SourceError, match="PDF"):
        InternalDocumentsReader(direct, [provision()]).interpretations()
    folder = tmp_path / "pdfs"
    folder.mkdir()
    (folder / "policy.pdf").write_bytes(b"%PDF-1.4")
    with pytest.raises(SourceError, match="holds only PDF files"):
        InternalDocumentsReader(folder, [provision()]).interpretations()


def test_jsonl_errors_include_line_number(tmp_path):
    (tmp_path / "bad.jsonl").write_text('{"ok":true}\n{bad}\n', encoding="utf-8")
    with pytest.raises(SourceError, match=r"bad.jsonl:2"):
        InternalDocumentsReader(tmp_path, [provision()]).interpretations()


def test_reader_source_has_no_http_client_dependency():
    module = importlib.reload(sys.modules["regllm.sources.internal"])
    source = inspect.getsource(module)
    assert "regllm.sources.http" not in source
    assert "HttpClient" not in source
