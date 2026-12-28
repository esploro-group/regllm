"""Trace one of demo 5's fictional predictions to the provision text used at build time."""

import argparse
from pathlib import Path

from regllm.graders import grade
from regllm.schema import iter_jsonl, read_provisions, read_records


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path, help="output directory of the fictional rules build")
    parser.add_argument("record_id", help="ID from fictional-predictions.jsonl")
    args = parser.parse_args(argv)

    predictions = Path(__file__).with_name("fictional-predictions.jsonl")
    answers = {row["id"]: row["answer"] for row in iter_jsonl(predictions)}
    if args.record_id not in answers:
        parser.error(f"no fictional prediction for {args.record_id}")
    records = read_records(args.build / "records.jsonl")
    record = next((r for r in records if r.id == args.record_id and r.split == "eval"), None)
    if record is None:
        parser.error(f"no evaluation record for {args.record_id} in {args.build}")

    answer = answers[record.id]
    result = grade(record, answer)
    print("Record:", record.id)
    print("Question:", record.prompt.splitlines()[-1])
    print("Answer:", answer)
    print("Reference:", record.reference)
    print(
        f"Score: {result.score:.3f}  Citation: {result.citation:.3f}  "
        f"Grounding: {result.grounding:.3f}"
    )

    sources = {p.citation: p for p in read_provisions(args.build / "provisions.jsonl")}
    for citation in record.citations:
        if citation not in sources:
            parser.error(f"missing provision {citation}")
        source = sources[citation]
        print(f"Source: {citation} ({source.title})")
        print(source.text)
        if source.content_hash != record.provenance[citation]:
            parser.error(f"provenance mismatch for {citation}")
        print("Hash matches:", source.content_hash)


if __name__ == "__main__":
    main()
