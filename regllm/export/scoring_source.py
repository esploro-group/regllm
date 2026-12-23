"""Generate a self-contained copy of the scoring core for platform graders.

Hosted graders (the OpenAI/Azure ``python`` grader, the Bedrock grader Lambda,
the TRL reward file, the MLflow scorer, the Fireworks evaluator) run where
regllm is not installed. Each of them embeds the source produced here, which is
assembled at export time from the live :mod:`regllm.graders` and
:mod:`regllm.text` functions with :func:`inspect.getsource`. The copy therefore
cannot drift from the real scoring core; the parity tests run the embedded
copy against :func:`regllm.graders.grade` on real records.

The generated module exposes one entry point::

    score(task, reference, citations, answer) -> dict
        # {"score", "citation", "grounding", "verdict"}
"""

from __future__ import annotations

import inspect
import sys
import textwrap
import types

from regllm import graders, text

_HEADER = """\
# --- regllm scoring core (generated from regllm.graders; do not edit) ---
# Deterministic: no network, no model, standard library only.
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
"""

_RECORD_SHIM = '''\
class Record:
    """The three record fields the scoring core reads."""

    def __init__(self, task, reference, citations):
        self.task = task
        self.reference = reference or ""
        self.citations = citations
'''

_ENTRY = '''\
# Bound here so that a platform entry point named ``grade`` (the OpenAI python
# grader convention) can be defined below without shadowing the scoring core.
_regllm_grade = grade


def score(task, reference, citations, answer):
    """Score ``answer`` exactly as ``regllm.graders.grade`` does; returns a dict."""
    return _regllm_grade(Record(task, reference, citations), answer or "").to_dict()
# --- end of regllm scoring core ---
'''


def scoring_core_source() -> str:
    """Return the scoring core as standalone Python source (standard library only)."""
    parts = [
        _HEADER,
        f"WEIGHTS = {graders.WEIGHTS!r}",
        f"_YES_NO = re.compile({graders._YES_NO.pattern!r}, {int(graders._YES_NO.flags)})",
        "",
        _RECORD_SHIM,
    ]
    for obj in (
        text.word_tokens,
        graders.Grade,
        graders._norm_citation,
        graders._citation_list,
        graders.citation_score,
        graders.grounding_score,
        graders.verdict_score,
        graders.grade,
    ):
        parts.append(textwrap.dedent(inspect.getsource(obj)))
    parts.append(_ENTRY)
    return "\n\n\n".join(p.rstrip("\n") for p in parts) + "\n"


def load_module(source: str, name: str = "regllm_generated") -> types.ModuleType:
    """Execute generated source as a module (used to test generated grader files).

    The module is registered in :data:`sys.modules` while it executes, because
    :mod:`dataclasses` looks its defining module up there.
    """
    module = types.ModuleType(name)
    module.__file__ = f"<{name}>"
    previous = sys.modules.get(name)
    sys.modules[name] = module
    try:
        exec(compile(source, module.__file__, "exec"), module.__dict__)
    finally:
        if previous is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = previous
    return module
