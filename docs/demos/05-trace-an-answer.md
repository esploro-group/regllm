# Demo 5: Trace an answer

**For:** compliance reviewers. **Time:** 5 minutes. **Needs:** uv and the
[one-time setup](README.md#before-you-start). No credentials or network
access needed after setup.

A sample answer says a firm must keep complaint records for at least five
years. It cites the right rule. Did it cover everything the rule requires?

## 1. Build the fictional records

Run this from the repository root. It uses the made-up Northmere Conduct
Rules from [demo 2](02-your-own-regulation-files.md).

```bash
uv run --offline regllm build docs/demos/fictional-rules -o out/demo/trace
```

Expect three provisions and 18 records, six of them held back for evaluation.
The two hand-written answers in [fictional-predictions.jsonl](fictional-predictions.jsonl)
use IDs from this build. [Demo 4](04-same-score-everywhere.md) uses a different
set of rules and record IDs.

## 2. Follow one answer back to the rule

The last argument selects the complaint records question by ID.

```bash
uv run --offline python -X utf8 docs/demos/trace_answer.py out/demo/trace qa-96248b960413d775
```

The [script](trace_answer.py) finds the matching question and reference
answer in `records.jsonl` by ID. It scores the sample with the same grader
as `regllm eval`. It then looks up each citation from the record in
`provisions.jsonl` and checks the source text against the stored hash.

You should see the following output.

```text
Record: qa-96248b960413d775
Question: What does NCR 4.3 (Complaint records) require?
Answer: Under NCR 4.3, a firm must keep a record of each complaint and its final response for at least five years.
Reference: NCR 4.3 requires the following:
- “A firm must keep a record of each complaint and of its final response for at least five years.”
- “The firm is required to make these records available to the Northmere Conduct Office on request.”
Score: 0.750  Citation: 1.000  Grounding: 0.500
Source: NCR 4.3 (Complaint records)
A firm must keep a record of each complaint and of its final response for at
least five years.

The firm is required to make these records available to the Northmere Conduct
Office on request.
Hash matches: sha256:0cec6ca86c4892f625fc4e698ae750a6ceb81c03ac5e5f5e0c38c3e46d48a3e8
```

## 3. Review the missing duty

The answer names the expected rule (citation 1.000) and repeats half of
the reference answer's key words (grounding 0.500). This question has no
yes/no verdict, so the two scores count equally. Their average is 0.750.

Read the second paragraph of NCR 4.3. The firm must also make the records
available to the Northmere Conduct Office on request. The sample answer
leaves out that duty. A reviewer can now point to the exact sentence
that the answer needs to address.

To try a question with two sources, replace the ID in step 2 with
`comparison-49b858e6ed6ed587`. Expect separate hash checks for NCR 4.2
and NCR 4.3.

## What the check establishes

A matching hash means the saved provision still matches the text used
at build time, after regllm normalises whitespace and Unicode. A change
from "five years" to "six years" would fail the check. The hash cannot
tell you whether an answer interprets the rule correctly or completely.
That takes human review.

[Back to the demo index](README.md)

## Use it from Claude Code or Codex

> Run the two commands in demo 5 locally. Show me the answer, the score
> breakdown and the text of the cited rule. Explain which duty the answer
> missed and what the hash check tells me. Keep everything offline.
