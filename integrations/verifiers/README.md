# regllm-env: a verifiers environment for regllm records

A community integration by esploro-group. Not an official Prime Intellect
package.

This package turns the records that `regllm build` writes into a
[verifiers](https://github.com/PrimeIntellect-ai/verifiers) environment. A model
answers each record's own prompt once, and regllm's deterministic grader scores
the reply. The same environment feeds several trainers: prime-rl,
tinker-cookbook's `verifiers_rl` recipe, NeMo Gym's `verifiers_agent` and the
AWS Nova Forge starter kit.

## What the model is rewarded for

| Name | Weight | Meaning |
| --- | --- | --- |
| `regllm_score` | 1.0 | `regllm.graders.grade(record, reply).score`, from 0 to 1 |
| `citation` | 0 (metric) | Share of the record's citations that the reply names |
| `grounding` | 0 (metric) | Recall of the reference answer's content words |
| `verdict` | 0 (metric) | 1 or 0 for compliance checks with Yes/No or explicit labels (`metadata.labels`). 0 when the task has no verdict |

No LLM judge and no network calls are involved, so the same reply always gets
the same score. This is the same score you get on every other platform regllm
supports.

## Install

From GitHub, into the Python environment your trainer uses:

```bash
uv pip install "git+https://github.com/esploro-group/regllm#subdirectory=integrations/verifiers"
```

From a local checkout of this repository:

```bash
uv pip install -e . -e integrations/verifiers
```

`verifiers` itself is not a dependency. Your trainer supplies it, and each
trainer pins its own version. The environment uses the classic API
(`SingleTurnEnv` and `Rubric`). We tested it against:

- verifiers 0.1.9, which tinker-cookbook pins
- verifiers commit `b2e4e81`, which NeMo Gym pins and which serves the classic
  API from `verifiers.legacy`

The verifiers `main` branch now ships only the new `verifiers.v1`
Taskset/Task API, so a v1 port of this environment is planned.

## Use

```bash
regllm build examples/corpus -o out
```

```python
import verifiers as vf

env = vf.load_environment("regllm-env", records_path="out", split="train")
```

| Argument | Default | Meaning |
| --- | --- | --- |
| `records_path` | `$REGLLM_RECORDS`, then records packaged with the env | A `regllm build` output directory or `records.jsonl` |
| `split` | `"train"` | Records used for training: `train`, `eval` or `all` (`eval` and `all` include eval records in training, so use them only for smoke runs) |
| other keywords | | Passed to `SingleTurnEnv`, for example `max_concurrent` |

The `eval` split is always attached as the eval dataset. With the default
`--split-by citation` and `split="train"`, `regllm build` assigns splits per
provision so the provisions you evaluate on do not appear in training. With
`--split-by time` or `--split-by group:<field>`, splits work per record and the
same provision can appear in both splits. With `split="all"` or `split="eval"`,
eval records are included in the training dataset, so the attached eval dataset
is no longer held out.

Each dataset row has these columns:

- `prompt`: the record's messages
- `question`: the final user turn
- `answer`: the reference answer
- `task`
- `info`: holds `record_id`, `citations`, `split` and the full record as JSON,
  provenance hashes included

Every rollout can be traced back to the provisions it cites.

## Try it locally

No account, credentials or GPU are needed. From a checkout of this repository:

```bash
uv run --locked python -I -m pytest tests/test_environments_smoke.py -v -k verifiers
```

This builds the example corpus, scores it with fake policies through this
integration's reward path and checks every reward against
`regllm.graders.grade`. If verifiers is installed in the same environment, it also
runs through the verifiers library's own types.

## Train

See [docs/environments.md](../../docs/environments.md) for the exact commands for
each trainer.
