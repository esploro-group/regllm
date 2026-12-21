# Demo 3: One dataset, many services

**For:** platform architects. **Time:** 10 minutes. **Needs:** uv, and the
records from [demo 1](01-five-minute-tour.md) in `out/try/records` (run
`make try` first). No cloud account, no credentials, no network after the
first install.

**Nothing is uploaded in this demo.** regllm only writes files to your disk.
Uploading them and starting a training job are steps you take yourself, on
your own account with the service.

You will export the same 21 records for four services that train with a
grader (reinforcement fine-tuning), and see that each export carries the same
scoring code.

## 1. Export for four services

```bash
uv run regllm export out/try/records --to azure-foundry-rft -o out/demo/exports/azure-foundry-rft
uv run regllm export out/try/records --to bedrock-rft -o out/demo/exports/bedrock-rft --ignore-limits
uv run regllm export out/try/records --to vertex-gemini-rlft -o out/demo/exports/vertex-gemini-rlft
uv run regllm export out/try/records --to trl-grpo -o out/demo/exports/trl-grpo
```

Expected output (trimmed to the first two exports; the others look the same):

```text
target:     azure-foundry-rft
written to: out/demo/exports/azure-foundry-rft
  train.jsonl
  validation.jsonl
  grader.json
  grader_score_model.json
  grader.py
  provenance.jsonl
  README.md
next steps: out/demo/exports/azure-foundry-rft/README.md
regllm: warning: Bedrock RFT needs at least 100 training records; this export has 10
target:     bedrock-rft
written to: out/demo/exports/bedrock-rft
  train.jsonl
  validation.jsonl
  lambda_grader/regllm_scoring.py
  lambda_grader/handler.py
  lambda_grader/rlaif_handler.py
  provenance.jsonl
  README.md
next steps: out/demo/exports/bedrock-rft/README.md
...
```

About the Bedrock warning: Bedrock RFT accepts 100 to 20,000 training
records, and the example corpus has only 10. Without `--ignore-limits`,
regllm refuses to write the files, because the service would reject them.
The flag is used here only so the demo can show the files. With your own
rulebook, build enough records and leave the flag off.

The same records can also go to the supervised (SFT) formats, for example
`--to azure-foundry-sft`, `--to vertex-gemini` or `--to trl-sft`. Run
`uv run regllm export --help` for every target, and see
[integrations.md](../integrations.md) for each service's status.

## 2. The folder tree

```bash
find out/demo/exports -type f | sort
```

```text
out/demo/exports/azure-foundry-rft/grader.json
out/demo/exports/azure-foundry-rft/grader.py
out/demo/exports/azure-foundry-rft/grader_score_model.json
out/demo/exports/azure-foundry-rft/provenance.jsonl
out/demo/exports/azure-foundry-rft/README.md
out/demo/exports/azure-foundry-rft/train.jsonl
out/demo/exports/azure-foundry-rft/validation.jsonl
out/demo/exports/bedrock-rft/lambda_grader/handler.py
out/demo/exports/bedrock-rft/lambda_grader/regllm_scoring.py
out/demo/exports/bedrock-rft/lambda_grader/rlaif_handler.py
out/demo/exports/bedrock-rft/provenance.jsonl
out/demo/exports/bedrock-rft/README.md
out/demo/exports/bedrock-rft/train.jsonl
out/demo/exports/bedrock-rft/validation.jsonl
out/demo/exports/trl-grpo/eval.jsonl
out/demo/exports/trl-grpo/provenance.jsonl
out/demo/exports/trl-grpo/README.md
out/demo/exports/trl-grpo/reward.py
out/demo/exports/trl-grpo/train.jsonl
out/demo/exports/vertex-gemini-rlft/cloud_run/main.py
out/demo/exports/vertex-gemini-rlft/cloud_run/Procfile
out/demo/exports/vertex-gemini-rlft/cloud_run/requirements.txt
out/demo/exports/vertex-gemini-rlft/provenance.jsonl
out/demo/exports/vertex-gemini-rlft/README.md
out/demo/exports/vertex-gemini-rlft/reward.py
out/demo/exports/vertex-gemini-rlft/train.jsonl
out/demo/exports/vertex-gemini-rlft/validation.jsonl
```

Every folder has the same kinds of file:

| File | What it is |
| --- | --- |
| `train.jsonl` | The 10 training rows, in that service's format |
| `validation.jsonl` or `eval.jsonl` | The 11 test rows. They never appear in `train.jsonl` |
| a grader (`grader.py`, `lambda_grader/`, `reward.py`) | The scoring code the service runs while it trains |
| `provenance.jsonl` | For each row: its citations, source hashes and source URLs |
| `README.md` | The upload and training steps for that service |

## 3. Each export's upload README

```bash
head -n 3 out/demo/exports/*/README.md
```

```text
==> out/demo/exports/azure-foundry-rft/README.md <==
# Azure AI Foundry reinforcement fine-tuning (RFT)

| File | What it is |

==> out/demo/exports/bedrock-rft/README.md <==
# AWS Bedrock reinforcement fine-tuning (RFT)

| File | What it is |

==> out/demo/exports/trl-grpo/README.md <==
# TRL GRPO with the regllm reward

| File | What it is |

==> out/demo/exports/vertex-gemini-rlft/README.md <==
# Vertex AI Gemini reinforcement fine-tuning (RLFT, pre-GA)

RLFT is a pre-GA Google feature (checked 2026-12-20: Gemini 3.5 Flash and
```

Open each README to read its steps. In short:

| Export | What its README tells you to do (on your own account) |
| --- | --- |
| Azure AI Foundry | Upload `train.jsonl` and `validation.jsonl`, validate `grader.json` with the grader validation call, then create a reinforcement fine-tuning job |
| Amazon Bedrock RFT | Zip `lambda_grader/` and deploy it as a Lambda function, copy `train.jsonl` to S3, then create a model customization job that calls the Lambda |
| Vertex AI | Copy the files to Cloud Storage, then create a reinforcement learning tuning job in the console with `reward.py` as a code execution reward (RLFT is pre-GA at Google) |
| Hugging Face TRL | Load the files with `datasets` and pass `regllm_reward` from `reward.py` to `GRPOTrainer`, on hardware you run |

Every README ends with the same **Evaluate** step: collect the tuned model's
answers to the test rows and score them with `regllm eval`. That is
[demo 4](04-same-score-everywhere.md).

The READMEs use placeholders such as `<account>`, `<bucket>` and `<key>`.
regllm never asks for or stores credentials.

## 4. The same grader in every folder

Each grader file holds a copy of regllm's scoring code between two marker
lines. This command takes that block out of each file and fingerprints it:

```bash
for f in out/demo/exports/azure-foundry-rft/grader.py \
         out/demo/exports/bedrock-rft/lambda_grader/regllm_scoring.py \
         out/demo/exports/vertex-gemini-rlft/reward.py \
         out/demo/exports/trl-grpo/reward.py; do
  sed -n '/--- regllm scoring core/,/--- end of regllm scoring core/p' "$f" | uv run python -I -c 'import hashlib, sys; print(hashlib.sha256(sys.stdin.buffer.read()).hexdigest(), sys.argv[1])' "$f"
done
```

```text
b4c97758d27176acc62f5f14724d19ea44f1d90f2e2e09efed25435d440f91df out/demo/exports/azure-foundry-rft/grader.py
b4c97758d27176acc62f5f14724d19ea44f1d90f2e2e09efed25435d440f91df out/demo/exports/bedrock-rft/lambda_grader/regllm_scoring.py
b4c97758d27176acc62f5f14724d19ea44f1d90f2e2e09efed25435d440f91df out/demo/exports/vertex-gemini-rlft/reward.py
b4c97758d27176acc62f5f14724d19ea44f1d90f2e2e09efed25435d440f91df out/demo/exports/trl-grpo/reward.py
```

Four identical fingerprints: the scoring code is the same, byte for byte. Only
the few lines around it differ, because each service calls its grader in its
own way. The scoring code uses the Python standard library only, so it needs
no network and no extra packages. The fingerprint may change between regllm
versions; what matters is that the four match.

> **What to say**
>
> From one set of records, regllm wrote ready-to-upload folders for four
> services, each with its own README of upload steps. Every folder carries
> the same scoring code, byte for byte, so a model is graded the same way
> whichever service trains it. Nothing left this machine: the upload and the
> training are steps you take on your own account.

## Use it from Claude Code or Codex

> In this repository, run `make try`, then export `out/try/records` for
> Azure AI Foundry RFT, Bedrock RFT (with `--ignore-limits`, and explain why
> it is needed here), Vertex AI Gemini RLFT and TRL GRPO, into
> `out/demo/exports/<target>`. Show me the folder tree, summarise each
> export's README in two sentences, and check that the scoring-core block in
> each grader file is identical. Do not upload anything and do not start any
> training job.

Next: [Demo 4: Same score everywhere](04-same-score-everywhere.md).
