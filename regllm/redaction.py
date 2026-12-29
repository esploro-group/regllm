"""Local Regulus adapter for internal memo text. No JVM on the ordinary build path."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from regllm.schema import text_hash


@dataclass(frozen=True)
class RedactedMemo:
    title: str = field(repr=False)
    text: str = field(repr=False)
    metadata: dict[str, str]

    @property
    def digest(self) -> str:
        return text_hash(self.text)


# Regulus handles matching, overlap and token numbering. Names and client IDs
# depend on the firm and must come from its local policy.
_PATTERNS = (
    ("WALLET", r"\b0x[0-9a-fA-F]{40}\b"),
    ("WALLET", r"\b[13][a-km-zA-HJ-NP-Z1-9]{25,34}\b"),
    ("WALLET", r"(?i)\bbc1[ac-hj-np-z02-9]{11,87}\b"),
    ("KEY", r"\b(?:AKIA[A-Z0-9]{16}|sk-[a-zA-Z0-9_-]{16,})"),
    ("SECRET", r"[A-Za-z0-9+/]{40,}={0,2}"),
)


class RedactionError(RuntimeError):
    """The caller must stop the build without writing the original memo."""


def local_redactor(
    *, classpath: list[str], version: str, names: str, accounts: str
) -> Callable[[str, str], RedactedMemo]:
    """Load a trusted local Regulus runtime once and return a per-memo callable.

    Supply the version of the local distribution and Java regular expressions
    for the firm's names and account identifiers. Never send text to a server.
    """
    if not all((classpath, version.strip(), names.strip(), accounts.strip())):
        raise RedactionError("Regulus requires a classpath, version and local policy.")
    try:
        import jpype
    except ImportError:
        raise RedactionError("Install regllm[redact] for local redaction.") from None

    try:
        if jpype.isJVMStarted():
            raise RedactionError("Start the adapter in a fresh process.")
        jpype.startJVM(classpath=classpath)
        plugin = jpype.JClass("group.esploro.regulus.adk.plugins.RegulusPrivacyPlugin")
        pattern = jpype.JClass("java.util.regex.Pattern")
        builder = plugin.withPatterns(plugin.BuiltInPattern.EMAIL)
        for label, rule in (*_PATTERNS, ("NAME", names), ("ACCOUNT", accounts)):
            compiled = pattern.compile(rule)
            if compiled.matcher("").find():
                raise RedactionError("Empty matches are not supported.")
            builder.pattern(label, compiled)
        engine = builder.build().redactor()
    except RedactionError:
        raise
    except Exception:
        raise RedactionError("Cannot load Regulus or its local policy.") from None

    def redact(title: str, text: str) -> RedactedMemo:
        try:
            scope = engine.newScope()
            return RedactedMemo(
                str(scope.redact(title).text()),
                str(scope.redact(text).text()),
                {"redaction": "regulus", "regulus_version": version},
            )
        except Exception:
            raise RedactionError("Regulus could not redact the memo.") from None

    return redact
