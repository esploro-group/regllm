# Local Regulus adapter for internal memos

> **Warning:** Pattern matching can miss sensitive text. A human must review
> the output before it leaves the firm.

This is the library part of #57. The ordinary build command does not invoke
the adapter. Do not pass private material to the existing public source
readers. The internal reader and its output schema are still under design
in #49 and #50.

Install the optional bridge with `uv sync --extra redact`. Use Java 21 and
a trusted local copy of the Regulus ADK plugins JAR with all of its runtime
dependencies. Set JAVA_HOME to your JDK. Start a fresh Python process for a
given runtime and policy. The JVM is shared within that process.

```python
from regllm.redaction import local_redactor

redact = local_redactor(
    classpath=["/path/to/regulus-runtime/*"],
    version="replace-with-your-local-build-revision",
    names=r"Ada Example|Bo Example",
    accounts=r"BRK-[0-9]{5}",
)
memo = redact("Review for Ada Example", "Ask Ada Example about BRK-12345.")
assert memo.title == "Review for <NAME_1>"
assert memo.text == "Ask <NAME_1> about <ACCOUNT_1>."
```

The caller supplies the local build version and two trusted Java regular
expressions. Regulus applies them alongside its email rule and patterns for
common wallet, key and secret shapes. Each call starts a new token scope.
The title and body share that scope. Use `memo.digest` for the redacted body
and retain `memo.metadata` alongside it. A redaction error must stop the build.

Pattern matches can miss identifiers or mask innocent text. Names outside
the configured policy may survive. No file names, paths or other metadata
are sanitised by this adapter. Review synthetic output before considering
any use with real data.

To run the adapter test, set `REGLLM_TEST_REGULUS` to the runtime classpath
(entries separated by a semicolon on Windows or a colon on Unix) and
`REGLLM_TEST_REGULUS_VERSION` to the corresponding build revision. Run
`uv run --extra redact python -I -m pytest tests/test_redaction.py`.
