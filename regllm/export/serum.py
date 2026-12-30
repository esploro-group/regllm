"""Local eval-split export for Serum."""

import json

from regllm.export.base import ExportContext, ExportError, Target, flat_prompt


def write_battery(ctx: ExportContext) -> None:
    records = ctx.records_for("eval")
    if not records:
        raise ExportError(
            "serum-battery exports evaluation data only: it needs eval records "
            "(use --split eval or --split all)"
        )
    probes = []
    for index, record in enumerate(records):
        probes.append(
            {
                "id": record.id,
                "family": {"qa": "qa", "definition": "concept"}.get(record.task, "general"),
                "instruction": flat_prompt(record),
                "expected_output": record.reference,
            }
        )
        ctx.add_provenance("battery.json", index + 1, record, json_pointer=f"/probes/{index}")
    battery = {
        "name": "regllm evaluation",
        "version": "1.0.0",
        "vertical": "legal",
        "description": "System and user messages are combined in each instruction.",
        "probes": probes,
    }
    ctx.write_text("battery.json", json.dumps(battery, ensure_ascii=False, indent=2) + "\n")
    ctx.finish("""# Compare models with Serum

From this directory, replace MODEL_A and MODEL_B with your model identifiers:

    serum compare battery.json -m MODEL_A -m MODEL_B
    serum assess battery.json -m MODEL_A --format json --out scorecard.json
    regllm eval scorecard.json --records /path/to/build

Repeat the last two commands for each candidate. The regllm grade is the score
of record. Serum's judge score is a separate signal.
""")


TARGETS = [Target("serum-battery", "Serum", "Local evaluation probes", write_battery)]
