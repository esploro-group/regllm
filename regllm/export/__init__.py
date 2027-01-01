"""Export regllm records to the files each fine-tuning service expects.

Usage::

    from regllm.export import export
    export(records, "trl-grpo", "out/trl-grpo", split="all")

See ``docs/integrations.md`` for the services, their status and the steps
after export.
"""

from __future__ import annotations

from pathlib import Path

from regllm.export import azure, bedrock, chat, serum, vertex, warehouse
from regllm.export.base import EXPORT_SPLITS, ExportContext, ExportError, Target
from regllm.schema import INTERNAL_POSITION, Record, record_position

_ALL: list[Target] = [
    *azure.TARGETS,
    *bedrock.TARGETS,
    *vertex.TARGETS,
    *chat.TARGETS,
    *serum.TARGETS,
    *warehouse.TARGETS,
]

#: Canonical target name -> target.
TARGETS: dict[str, Target] = {t.name: t for t in _ALL}
#: Alias -> canonical target name.
ALIASES: dict[str, str] = {a: t.name for t in _ALL for a in t.aliases}


def get_target(name: str) -> Target:
    key = ALIASES.get(name, name)
    if key not in TARGETS:
        known = ", ".join(sorted([*TARGETS, *ALIASES]))
        raise ExportError(f"unknown export target {name!r}; choose one of: {known}")
    return TARGETS[key]


def export(
    records: list[Record],
    target: str,
    out_dir: str | Path,
    split: str = "all",
    ignore_limits: bool = False,
    verdict_gate: bool = False,
    include_internal: bool = False,
) -> ExportContext:
    """Write ``records`` for ``target`` into ``out_dir``; returns the export context."""
    if split not in EXPORT_SPLITS:
        raise ExportError(f"split must be one of {EXPORT_SPLITS}, got {split!r}")
    if not records:
        raise ExportError("no records to export")
    selected = [r for r in records if split == "all" or r.split == split]
    if not include_internal and any(record_position(r) == INTERNAL_POSITION for r in selected):
        raise ExportError("refusing to export internal-only records without --include-internal")
    spec = get_target(target)
    if verdict_gate and not spec.has_grader:
        graded = ", ".join(sorted(t.name for t in _ALL if t.has_grader))
        raise ExportError(
            f"--verdict-gate: target {spec.name} writes no grader; it applies to: {graded}"
        )
    ctx = ExportContext(
        records=list(records),
        out_dir=Path(out_dir),
        split=split,
        ignore_limits=ignore_limits,
        verdict_gate=verdict_gate,
        include_internal=include_internal,
    )
    ctx.out_dir.mkdir(parents=True, exist_ok=True)
    # Snapshot existing files so we can warn about leftovers from an earlier
    # export (e.g. a stale eval.jsonl after re-exporting with --split train).
    before = {p.resolve() for p in ctx.out_dir.rglob("*") if p.is_file()}
    spec.write(ctx)
    written = {Path(p).resolve() for p in ctx.written}
    stale = sorted(p.relative_to(ctx.out_dir.resolve()) for p in before - written)
    if stale:
        ctx.warn(
            f"{ctx.out_dir} also holds files this export did not write "
            f"({', '.join(str(p) for p in stale)}); they may be from an earlier "
            f"export, so delete them before uploading"
        )
    return ctx


__all__ = ["ALIASES", "TARGETS", "ExportContext", "ExportError", "Target", "export", "get_target"]
