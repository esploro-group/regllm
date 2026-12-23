"""Build pipeline: sources -> provisions -> records -> heuristic checks -> JSONL.

Every stage fails loudly: no provisions, no generated records, or every record
rejected by the checks raises :class:`~regllm.errors.EmptyOutputError` instead
of writing an empty file. Model failures are counted per provision; usable
records are written even when the model failure limit is exceeded.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from regllm.checks import CheckReport, run_checks
from regllm.errors import EmptyOutputError, SourceError
from regllm.generate.templates import TemplateConfig, TemplateGenerator
from regllm.schema import Provision, Record, strictest_position, write_jsonl
from regllm.sources.base import SourceAdapter

if TYPE_CHECKING:
    from regllm.generate.llm import LLMReport

RECORDS_FILE = "records.jsonl"
PROVISIONS_FILE = "provisions.jsonl"
REJECTED_FILE = "rejected.jsonl"


@dataclass
class BuildConfig:
    templates: TemplateConfig = field(default_factory=TemplateConfig)
    #: Share of provisions held out for evaluation. Splits are assigned per
    #: provision, so no eval provision is ever seen in training.
    eval_fraction: float = 0.2
    #: Optional model name for LLM enrichment (needs the ``llm`` extra).
    llm_model: str | None = None
    #: Allowed dropped model calls; None fails only when none are kept.
    llm_max_failures: int | None = None

    def __post_init__(self) -> None:
        limit = self.llm_max_failures
        if limit is not None and (type(limit) is not int or limit < 0):
            raise ValueError("--llm-max-failures must be a non-negative integer")


@dataclass
class BuildResult:
    provisions: list[Provision]
    records: list[Record]
    report: CheckReport
    out_dir: Path | None = None
    llm_report: LLMReport | None = None
    llm_failed: bool = False


def load_provisions(adapters: Iterable[SourceAdapter]) -> list[Provision]:
    provisions: list[Provision] = []
    seen: set[str] = set()
    for adapter in adapters:
        for prov in adapter.provisions():
            if prov.citation in seen:
                raise SourceError(f"duplicate provision {prov.citation!r} across sources")
            if not prov.text or not prov.text.strip():
                raise SourceError(
                    f"adapter {adapter.name!r} returned {prov.citation!r} without text"
                )
            seen.add(prov.citation)
            provisions.append(prov)
    return provisions


def assign_splits(records: list[Record], eval_fraction: float) -> None:
    """Assign train/eval per provision, by a stable hash of the citation.

    A record goes to eval if any provision it cites is held out, so no eval
    provision appears in a training record.
    """
    if not 0.0 <= eval_fraction < 1.0:
        raise ValueError("eval_fraction must be in [0, 1)")
    citations = sorted({c for r in records for c in r.citations})

    def bucket(citation: str) -> float:
        digest = hashlib.sha256(citation.encode("utf-8")).hexdigest()
        return int(digest[:8], 16) / 0xFFFFFFFF

    eval_set = {c for c in citations if bucket(c) < eval_fraction}
    # Small corpora can hash every provision into train; keep at least one
    # provision out for evaluation whenever that still leaves training data.
    if eval_fraction > 0 and not eval_set and len(citations) > 1:
        eval_set = {min(citations, key=bucket)}
    # A high fraction can hold out every provision; keep at least one for training.
    elif len(eval_set) == len(citations) > 1:
        eval_set.remove(max(citations, key=bucket))
    for r in records:
        r.split = "eval" if any(c in eval_set for c in r.citations) else "train"


def _language_metadata(record: Record, cited: list[Provision]) -> None:
    """Record the source language and whether any cited text is a translation."""
    languages = sorted({p.language for p in cited if p.language})
    if languages:
        record.metadata["language"] = languages[0] if len(languages) == 1 else languages
    flags = [p.translation for p in cited if p.translation is not None]
    if flags:
        record.metadata["translation"] = any(flags)


def build(
    adapters: Iterable[SourceAdapter],
    config: BuildConfig | None = None,
    out_dir: str | Path | None = None,
) -> BuildResult:
    config = config or BuildConfig()
    provisions = load_provisions(adapters)
    if not provisions:
        raise EmptyOutputError("no provisions found in the given sources")

    records = TemplateGenerator(config.templates).generate(provisions)
    llm_report = None
    if config.llm_model:
        from regllm.generate.llm import LLMGenerator

        generator = LLMGenerator(config.llm_model, include_context=config.templates.include_context)
        records.extend(generator.generate(provisions))
        llm_report = generator.report
    if not records:
        raise EmptyOutputError(
            f"{len(provisions)} provision(s) loaded but no records were generated; "
            "check that the provision text contains full sentences"
        )

    by_id = {p.citation: p for p in provisions}
    for r in records:
        r.metadata["position"] = strictest_position(
            by_id[c].position if c in by_id else "user-files" for c in r.citations
        )
        _language_metadata(r, [by_id[c] for c in r.citations if c in by_id])

    report = run_checks(records, provisions)
    if llm_report is not None:
        # A reply only counts as kept if its record survives the same checks as
        # templates. Detailed check failures remain in rejected.jsonl.
        rejected_scenarios = sum(r.generator.startswith("llm:") for r, _ in report.failed)
        llm_report.kept -= rejected_scenarios
        if rejected_scenarios:
            llm_report.failures["checks_failed"] += rejected_scenarios
    if not report.passed:
        reasons = ", ".join(f"{k} x{v}" for k, v in report.failure_counts().most_common())
        raise EmptyOutputError(
            f"all {report.total} generated record(s) failed the heuristic checks ({reasons})"
        )
    assign_splits(report.passed, config.eval_fraction)

    result = BuildResult(
        provisions=provisions,
        records=report.passed,
        report=report,
        llm_report=llm_report,
        llm_failed=llm_report is not None and llm_report.failed(config.llm_max_failures),
    )
    if out_dir is not None:
        out = Path(out_dir)
        write_jsonl(out / PROVISIONS_FILE, provisions)
        write_jsonl(out / RECORDS_FILE, report.passed)
        rejected = [
            {
                "record": r.to_dict(),
                "failures": [{"check": f.check, "detail": f.detail} for f in fails],
            }
            for r, fails in report.failed
        ]
        rejected_path = out / REJECTED_FILE
        if rejected:
            write_jsonl(rejected_path, rejected)
        elif rejected_path.exists():
            rejected_path.unlink()
        result.out_dir = out
    return result
