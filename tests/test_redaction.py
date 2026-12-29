"""Use fictional clients only. The JVM integration runs with a local Regulus distribution."""

import json
import os
import re
import sys
from dataclasses import asdict
from unittest.mock import Mock

import pytest

from regllm.redaction import RedactedMemo, RedactionError, local_redactor
from regllm.schema import text_hash

_POLICY = dict(names=r"Ada Example|Bo Example", accounts=r"BRK-\d{5}")


def test_redacted_digest_and_repr():
    memo = RedactedMemo("Client review", "Ask <NAME_1>.", {"redaction": "regulus"})
    assert memo.digest == text_hash("Ask <NAME_1>.")
    assert memo.title not in repr(memo)
    assert memo.text not in repr(memo)


def test_missing_extra(monkeypatch):
    monkeypatch.setitem(sys.modules, "jpype", None)
    with pytest.raises(RedactionError, match="Install"):
        local_redactor(classpath=["local.jar"], version="test", **_POLICY)


@pytest.mark.parametrize("key", ["names", "accounts", "version", "classpath"])
def test_incomplete_configuration(key):
    options = dict(classpath=["local.jar"], version="test", **_POLICY)
    options[key] = ""
    with pytest.raises(RedactionError, match="local policy"):
        local_redactor(**options)


def test_empty_pattern_reports_specific_error(monkeypatch):
    bridge = Mock()
    bridge.isJVMStarted.return_value = False

    def compile_rule(rule):
        compiled = Mock()
        compiled.matcher.return_value.find.return_value = re.search(rule, "") is not None
        return compiled

    bridge.JClass.return_value.compile.side_effect = compile_rule
    monkeypatch.setitem(sys.modules, "jpype", bridge)
    with pytest.raises(RedactionError, match=r"^Empty matches are not supported\.$"):
        local_redactor(classpath=["local.jar"], version="test", names="a*", accounts="BRK")


def test_failed_redaction_stops_without_echoing_input(monkeypatch):
    bridge = Mock()
    bridge.isJVMStarted.return_value = False
    plugin = bridge.JClass.return_value
    plugin.compile.return_value.matcher.return_value.find.return_value = False
    engine = plugin.withPatterns.return_value.build.return_value.redactor.return_value
    engine.newScope.return_value.redact.side_effect = ValueError("Ada Example")
    monkeypatch.setitem(sys.modules, "jpype", bridge)
    redact = local_redactor(classpath=["local.jar"], version="test", **_POLICY)
    with pytest.raises(RedactionError, match="could not redact") as error:
        redact("Ada Example", "Client review")
    assert "Ada Example" not in str(error.value)
    assert error.value.__suppress_context__


def test_local_regulus(tmp_path):
    runtime = os.getenv("REGLLM_TEST_REGULUS")
    if not runtime:
        pytest.skip("Set REGLLM_TEST_REGULUS to the local Regulus classpath")
    version = os.environ["REGLLM_TEST_REGULUS_VERSION"]
    redact = local_redactor(classpath=runtime.split(os.pathsep), version=version, **_POLICY)
    identifiers = [
        "ada@example.org",
        "BRK-12345",
        "0x" + "ab" * 20,
        "bc1q" + "a" * 38,
        "1" + "B" * 32,
        "AKIA" + "X" * 16,
        "sk-" + "y" * 25,
        "f" * 64,
        "Zxy+" * 12 + "==",
    ]
    text = "Ask Ada Example to contact Bo Example.\n" + "\n".join(identifiers)
    memo = redact("Ada Example", text)
    assert memo.title == "<NAME_1>"
    assert memo.text.startswith("Ask <NAME_1> to contact <NAME_2>.")
    assert redact("Bo Example", "Bo Example").text == "<NAME_1>"
    assert memo.digest == text_hash(memo.text) != text_hash(text)
    assert memo.metadata == {"redaction": "regulus", "regulus_version": version}
    payload = json.dumps({**asdict(memo), "digest": memo.digest})
    (tmp_path / "memo.json").write_text(payload, encoding="utf-8")
    for identifier in ["Ada Example", "Bo Example", *identifiers]:
        assert identifier not in payload
