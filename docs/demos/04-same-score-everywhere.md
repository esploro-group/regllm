# Demo 4: Same score everywhere

**For:** model risk, compliance and platform teams. **Time:** 5 minutes.
**Needs:** uv, the records from [demo 1](01-five-minute-tour.md) and the
exports from [demo 3](03-one-dataset-many-services.md). No cloud account, no
credentials, no network after the first install.

A score is only useful if it means the same thing wherever it was computed.
This demo scores one set of answers with `regllm eval` and with the four
graders exported in demo 3, and gets the same numbers. Every grader runs here,
on this machine. Nothing is uploaded.

If you have not run demos 1 and 3, run these first:

```bash
make try
uv run regllm export out/try/records --to azure-foundry-rft -o out/demo/exports/azure-foundry-rft
uv run regllm export out/try/records --to bedrock-rft -o out/demo/exports/bedrock-rft --ignore-limits
uv run regllm export out/try/records --to vertex-gemini-rlft -o out/demo/exports/vertex-gemini-rlft
uv run regllm export out/try/records --to trl-grpo -o out/demo/exports/trl-grpo
```

## 1. Score the sample answers with regllm eval

`examples/try/predictions.jsonl` holds hand-written answers to the 11 test
records, one JSON line per answer: `{"id": "<record id>", "answer": "..."}`.
After a real training run, you would collect the tuned model's answers in the
same shape.

```bash
uv run regllm eval examples/try/predictions.jsonl --records out/try/records
```

```text
task                  n   score  citation  grounding  verdict
comparison            1   0.538     1.000      0.077        -
compliance_check      8   0.517     0.500      0.224    0.750
qa                    2   0.396     0.500      0.291        -
all                  11   0.497     0.545      0.223    0.750
```

The average score over all 11 answers is **0.497**.

## 2. Score the same answers with the four exported graders

[`score_with_exported_graders.py`](score_with_exported_graders.py) loads the
grader file from each export folder and calls it the way that service does:
Azure AI Foundry's `grade(sample, item)`, the Bedrock Lambda's
`lambda_handler(event)`, Vertex AI's `evaluate(example, response)` and TRL's
`regllm_reward(completions, ...)`. It does not import regllm.

```bash
uv run python -I docs/demos/score_with_exported_graders.py out/demo/exports examples/try/predictions.jsonl
```

```text
record                                  azure  bedrock   vertex      trl
qa-3d44a2815ad66de6                     0.691    0.691    0.691    0.691
compliance_check-09ed12c03ffdeb16       0.775    0.775    0.775    0.775
compliance_check-7824a96847ec5972       0.719    0.719    0.719    0.719
compliance_check-88841105506189c0       0.486    0.486    0.486    0.486
compliance_check-4d01535cb86fc4fa       0.037    0.037    0.037    0.037
qa-2f8278128c92dde4                     0.100    0.100    0.100    0.100
compliance_check-cb19c29bfd9d9da4       0.794    0.794    0.794    0.794
compliance_check-34059e685e44d796       0.000    0.000    0.000    0.000
compliance_check-4159bebb23552b39       0.860    0.860    0.860    0.860
compliance_check-9d530496e5980c98       0.467    0.467    0.467    0.467
comparison-3f59e2e37b0e1bae             0.538    0.538    0.538    0.538
mean                                    0.497    0.497    0.497    0.497
all four graders gave the same score to each of the 11 answers
```

Each answer gets the same score from all four graders, and the mean, 0.497,
is the `all` score from `regllm eval`. So a score of 0.497 during Bedrock
training means the same as 0.497 during Vertex AI training, or on your laptop
afterwards. The test suite checks this for every grader regllm writes
(`tests/test_export_graders.py`).

Two rows show how the grader works:

- `compliance_check-34059e685e44d796` scores **0**. The statement in the
  question reverses the rule, so the right answer is "No". The sample answer
  is just "Yes.": wrong verdict, no citation, none of the source's words.
- `compliance_check-4d01535cb86fc4fa` scores **0.037**. It also says "Yes"
  where the answer is "No", and it does not name the citation.

## 3. What a high score does not prove

The grader is simple on purpose: it checks the citation, counts the reference
answer's key words, and compares Yes/No verdicts. That makes it repeatable,
but it cannot tell whether an answer is right about the law. Here is an
answer that copies the source and then adds a false sentence:

```bash
cat > out/demo/tricky.jsonl <<'EOF'
{"id": "qa-3d44a2815ad66de6", "answer": "31 CFR 1010.311: each financial institution other than a casino shall file a report of each deposit, withdrawal, exchange of currency or other payment or transfer involving a transaction in currency of more than $10,000. The U.S. Postal Service obligation does not apply to the purchase of postage or philatelic products. Banks may skip the report if the customer is known to them."}
EOF
uv run regllm eval out/demo/tricky.jsonl --records out/try/records
```

```text
task                  n   score  citation  grounding  verdict
qa                    1   0.777     1.000      0.553        -
all                   1   0.777     1.000      0.553        -
note: 10 records in the scored split(s) have no prediction
```

The last sentence is invented and wrong, yet this answer scores 0.777, higher
than the honest sample answer to the same question (0.691). A high score shows
that a model cites and repeats the source well. It does not show that the
model is right about the law, it does not make a model compliant, and it does
not replace review by your compliance and legal teams. See
[What regllm can and cannot do](../scope.md).

> **What to say**
>
> The same answers got the same scores from regllm and from the graders
> written for Azure AI Foundry, Bedrock, Vertex AI and TRL, so the number
> means the same thing on every service. The score checks citations, key
> words and Yes/No verdicts. A wrong answer that uses the right words can
> still score well, so the score is one signal for your reviewers, not a
> sign-off.

## Use it from Claude Code or Codex

> In this repository, run `make try`, export `out/try/records` for
> azure-foundry-rft, bedrock-rft (with `--ignore-limits`), vertex-gemini-rlft
> and trl-grpo into `out/demo/exports/<target>`, then score
> `examples/try/predictions.jsonl` with `regllm eval` and with
> `docs/demos/score_with_exported_graders.py`. Tell me whether the scores
> match, explain the two lowest-scoring answers, and explain in plain words
> why a high score does not mean an answer is legally correct. Do not upload
> anything and do not start any training job.

Back to [the demo index](README.md).
