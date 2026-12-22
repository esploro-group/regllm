#!/usr/bin/env bash
# Run the commands of docs/demos 1 to 3, in order and offline, and stop at the
# first failure. CI runs this so the demo pages cannot go stale; demo 4 is
# covered by tests/test_demos.py. Nothing is uploaded, trained or published.
# Everything is written under out/ (remove it with `make clean`).
set -euo pipefail
cd "$(dirname "$0")/.."
export REGLLM_OFFLINE=1
rm -rf out/try out/demo

echo "== Demo 1: five-minute tour"
make try
uv run python -I -c 'import json
r = json.loads(open("out/try/records/records.jsonl").readlines()[4])
for key in ("id", "task", "split", "citations", "provenance"): print(f"{key}: {r[key]}")
print("question:", r["messages"][-1]["content"].splitlines()[-1])
print("reference:", r["reference"])'
uv run python -I -c 'import json
from regllm.schema import text_hash
texts = {p["provision_id"]: p["text"] for p in map(json.loads, open("out/try/records/provisions.jsonl"))}
for r in map(json.loads, open("out/try/records/records.jsonl")):
    for c, h in r["provenance"].items(): assert h == text_hash(texts[c]), (r["id"], c)
print("every provenance hash matches the provision text it names")'
head -n 1 out/try/trl-sft/provenance.jsonl
uv run regllm stats out/try/records
uv run python -I -c 'import json
from collections import Counter
seen = Counter()
for r in map(json.loads, open("out/try/records/records.jsonl")):
    for c in r["citations"]: seen[c, r["split"]] += 1
for (c, split), n in sorted(seen.items()): print(f"{c:20} {split:5} {n} records")'

echo "== Demo 2: your own regulation files"
cat docs/demos/fictional-rules/ncr-4-1.md
uv run regllm build docs/demos/fictional-rules -o out/demo/my-rules
uv run regllm validate out/demo/my-rules
uv run regllm stats out/demo/my-rules
uv run python -I -c 'import json
for r in map(json.loads, open("out/demo/my-rules/records.jsonl")):
    print(r["split"], r["task"], r["citations"][0], "|", r["messages"][-1]["content"].splitlines()[-1][:70])'
uv run python -I -c 'import json
r = [json.loads(l) for l in open("out/demo/my-rules/records.jsonl")][6]
print(json.dumps({k: r[k] for k in ("id", "task", "split", "citations", "provenance", "reference")}, indent=2, ensure_ascii=False))
print("source_url:", r["metadata"]["source_urls"][0])'
cp -R docs/demos/fictional-rules out/demo/changed-rules
sed -i.bak 's/within five business days/within ten business days/' out/demo/changed-rules/ncr-4-1.md
rm out/demo/changed-rules/ncr-4-1.md.bak
uv run regllm build out/demo/changed-rules -o out/demo/changed-build
grep -o '"NCR 4.1": "sha256:[0-9a-f]*"' out/demo/my-rules/records.jsonl | sort -u
grep -o '"NCR 4.1": "sha256:[0-9a-f]*"' out/demo/changed-build/records.jsonl | sort -u
# The old records must now fail the provenance check.
if uv run regllm validate out/demo/my-rules --provisions out/demo/changed-build/provisions.jsonl; then
  echo "demo.sh: expected validate to flag the changed source text" >&2
  exit 1
fi

echo "== Demo 3: one dataset, many services"
uv run regllm export out/try/records --to azure-foundry-rft -o out/demo/exports/azure-foundry-rft
uv run regllm export out/try/records --to bedrock-rft -o out/demo/exports/bedrock-rft --ignore-limits
uv run regllm export out/try/records --to vertex-gemini-rlft -o out/demo/exports/vertex-gemini-rlft
uv run regllm export out/try/records --to trl-grpo -o out/demo/exports/trl-grpo
find out/demo/exports -type f | sort
head -n 3 out/demo/exports/*/README.md
for f in out/demo/exports/azure-foundry-rft/grader.py \
         out/demo/exports/bedrock-rft/lambda_grader/regllm_scoring.py \
         out/demo/exports/vertex-gemini-rlft/reward.py \
         out/demo/exports/trl-grpo/reward.py; do
  sed -n '/--- regllm scoring core/,/--- end of regllm scoring core/p' "$f" | uv run python -I -c 'import hashlib, sys; print(hashlib.sha256(sys.stdin.buffer.read()).hexdigest(), sys.argv[1])' "$f"
done | tee out/demo/core-hashes.txt
# The four graders must hold the same scoring code.
test "$(cut -d' ' -f1 out/demo/core-hashes.txt | sort -u | wc -l)" -eq 1

echo "demo.sh: demos 1 to 3 ran offline"
