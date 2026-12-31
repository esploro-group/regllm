# RL training environments

[docs/integrations.md](integrations.md) covers services that take files: you
export, upload and start a job. This page covers services where your code
runs the rollouts. You give the trainer an environment, and the environment
scores each answer.

Every environment here scores answers with `regllm.graders.grade`, the same
deterministic function behind `regllm eval` and every exported grader:

- The reward is the total score, from 0 to 1.
- Citation, grounding and verdict are reported next to it as metrics.
- No judge model and no network calls are involved.
- The only exception is the Tinker rubric route, which is LLM-judged and
  labelled as such.

Every row an environment serves carries the record's id and citations, plus
the full record with its provenance hashes. Any reward can therefore be traced
back to the provisions it was graded against.

All of these are community integrations by esploro-group. None of them is
published, endorsed or maintained by the platform vendors.

```bash
regllm build examples/corpus -o out          # 1. records (train and eval splits)
# 2. install the integration for your trainer (below) and point it at out/
# 3. train, then run the tuned model on the eval records
regllm eval predictions.jsonl --records out/records.jsonl   # 4. same score as the reward
```

With the default `--split-by citation`, `regllm build` assigns splits per
provision, so eval provisions do not appear in training. With `--split-by time`
or `--split-by group:<field>`, splits are assigned per record and the same
provision can appear in both `train` and `eval`. Most integrations train on
`train` and evaluate on `eval`; the verifiers environment accepts a `split`
argument that can include `eval` records in training.

## Try any of them locally first

The smoke tests need no account, credentials, GPU or network. They build the
example corpus and run each integration's own reward path with fake policies:
an oracle, a cites-only policy, a flipped-verdict policy and a silent policy.
They then check every reward against `grade`.

```bash
uv run --locked python -I -m pytest tests/test_environments_smoke.py -v
```

With nothing extra installed, this tests regllm's side of each integration. If
the trainer's library is installed in the same environment, the test also runs
through the library's own types and skips nothing for it:

- verifiers' `Rubric`
- tinker-cookbook's `Env` and `StepResult`
- ART's `Trajectory`
- Eval Protocol's `@evaluation_test` rows

## Status

**Supported** means regllm's side is ready end to end:

- tested code
- a runnable command sequence
- docs you can follow

The "Tested against" column names the exact upstream code we ran. Training
itself needs your account on the service, and we did not run paid jobs.

| Platform | Route | Reward | Status | Tested against |
| --- | --- | --- | --- | --- |
| Any verifiers host (prime-rl, `vf-eval`, ...) | `integrations/verifiers` (`regllm-env`) | `grade` | Supported | verifiers 0.1.9; verifiers `b2e4e81` (`verifiers.legacy`) |
| Thinking Machines Tinker | native `Env` (`integrations/tinker`) | `grade` | Supported | tinker-cookbook `b5432cb` (`Env`, `StepResult`, `RLDatasetBuilder`) |
| Thinking Machines Tinker | cookbook `recipes/verifiers_rl` + `regllm-env` | `grade` | Supported | verifiers 0.1.9, which the cookbook pins |
| Thinking Machines Tinker | SFT via `FromConversationFileBuilder` | n/a | Supported | tinker-cookbook `b5432cb` |
| Thinking Machines Tinker | cookbook `recipes/rubric` | LLM judge | Supported (data); the reward is not `grade` | our JSONL parsed by the cookbook's own `RubricDatapointListBuilderFromJsonl` |
| Together AI post-training | Tinker-style loop | `grade` | Planned | Not run. Together describes Tinker-compatible scripts; we have not verified the import swap |
| Microsoft Foundry Programmed Training (preview) | Tinker-style loop | `grade` | Planned | Not run. Preview with an access form; API unverified |
| NVIDIA NeMo Gym | `verifiers_agent` + `regllm-env` | `grade` | Supported | verifiers `b2e4e81`, the commit Gym's `verifiers_agent` pins |
| NVIDIA NeMo Gym | `regllm` resources server and environment (`integrations/nemo-gym/gym`) | `grade` (embedded core) | Supported | Gym `227e117`: `gym env validate`, `gym env test` (fixture and server tests), 156 HTTP `/verify` calls and a 26-row `gym eval run` with an offline stub policy, all equal to `grade`. Not yet upstream; no real-model rollout |
| AWS Nova Forge multi-turn RL (HyperPod) | `integrations/aws-nova-forge` bundle | `grade` | Planned | Layout checked against the sample at `5a60e86` and the `amzn-nova-forge` 1.4.11 validator; installs with `pip` and loads with verifiers 0.1.9. Needs one real deployment with the starter kit's own verifiers build |
| SageMaker AI Nova RL / Bedrock RFT | reward Lambda | `grade` | see [integrations.md](integrations.md) | Same Lambda contract as Bedrock RFT; use `regllm export --to bedrock-rft`. HyperPod BYOO is the Nova Forge row above |
| OpenPipe ART / W&B Training (Serverless RL) | `integrations/openpipe-art` | `grade` | Supported | openpipe-art 0.5.24 (`Trajectory`, `TrajectoryGroup`, `ServerlessBackend.train`) |
| Eval Protocol (Fireworks Training API evaluators) | `integrations/eval-protocol` | `grade` | Supported | eval-protocol `f77c3d5` (`@evaluation_test`, `EvaluationRow`, `EvaluateResult`) |
| verifiers v1 (`Taskset` / `Task` API on verifiers `main`) | not yet | `grade` | Planned | verifiers `main` now ships only `verifiers.v1`. `regllm-env` needs the classic API, which every trainer above still pins |

## verifiers environment (`regllm-env`)

```bash
uv pip install "git+https://github.com/esploro-group/regllm#subdirectory=integrations/verifiers"
python -c "import verifiers as vf; print(vf.load_environment('regllm-env', records_path='out'))"
```

`load_environment(records_path=None, split="train", **kwargs)` returns a
`SingleTurnEnv`:

- The dataset has columns `prompt` (the record's messages), `question`,
  `answer` (the reference), `task` and `info` (`record_id`, `citations`,
  `split` and the record JSON). Keep `info` with each rollout. If records share
  a prompt but have different reference answers or citations, a prompt-only
  lookup raises `KeyError`; include `record_id` in `info` to select the right record.
- `eval_dataset` is the `eval` split.
- The rubric weights `regllm_score` at 1. It logs `citation`, `grounding` and
  `verdict` as zero-weight metrics. For compliance checks, `verdict` is 1
  when the answer opens with the expected Yes/No response or
  [explicit label](schema.md#explicit-compliance-verdicts) and 0 otherwise.
  Tasks without a verdict score 0 on this metric.
- `records_path` falls back to `$REGLLM_RECORDS`, then to records packaged with
  the environment.

See [integrations/verifiers/README.md](../integrations/verifiers/README.md).

## Thinking Machines Tinker

```bash
uv pip install "git+https://github.com/esploro-group/regllm#subdirectory=integrations/tinker"

# Native Env: StepResult(reward=grade(record, reply).score)
python -m regllm_tinker.train_rl records_path=out model_name=Qwen/Qwen3.5-4B

# Or through verifiers (also install integrations/verifiers)
python -m tinker_cookbook.recipes.verifiers_rl.train vf_env_id=regllm-env vf_env_args='{"records_path": "out"}'
python -m tinker_cookbook.recipes.verifiers_rl.evaluate vf_env_id=regllm-env vf_env_args='{"records_path": "out"}'

# SFT and rubric-RL data
regllm-tinker export out -o tinker_data
python -m tinker_cookbook.recipes.rubric.train \
    train_jsonl_path=tinker_data/rubric_train.jsonl test_jsonl_path=tinker_data/rubric_test.jsonl
```

After training, sample the eval records from the checkpoint and run
`regllm eval`. See [integrations/tinker/README.md](../integrations/tinker/README.md),
which includes the `FromConversationFileBuilder` snippet for SFT.

## NVIDIA NeMo Gym

To run through `verifiers_agent` (Supported):

1. Add `regllm-env` to `responses_api_agents/verifiers_agent/pyproject.toml`.
2. Copy `integrations/nemo-gym/verifiers_agent/regllm.yaml` into its
   `configs/`.
3. Create task rows with Gym's `scripts/create_dataset.py --env-id regllm-env`.
4. Run `gym env start` and then `gym eval run`.

To run the `regllm` resources server and environment (Supported):

1. Build records with `regllm build`.
2. Run `uv run python integrations/nemo-gym/install.py out --gym-dir <Gym>`.
   This copies `resources_servers/regllm` and `environments/regllm` into your
   Gym checkout. It also writes the task rows and `scoring_core.py`, a
   generated, standard-library copy of the scoring core
   (`regllm.export.scoring_source`), so the server runs without regllm
   installed.
3. Run `gym env test regllm`, then `gym env start --environment regllm` and
   `gym eval run`.

See [integrations/nemo-gym/README.md](../integrations/nemo-gym/README.md) for
the exact commands and what was tested.

## AWS Nova Forge multi-turn RL on SageMaker HyperPod

```bash
python integrations/aws-nova-forge/bundle.py out --dest sample-nova-multi-turn-rl-infra
# in cdk.json: "use_custom_env": "true", "custom_env_id": "regllm-env"
cd sample-nova-multi-turn-rl-infra && cdk deploy --require-approval never
aws s3 cp training-data.jsonl s3://BUCKET_NAME/training-data/training-data.jsonl
```

`bundle.py` writes `custom-environments/regllm-env/` in the layout that
aws-samples/sample-nova-multi-turn-rl-infra and the Nova Forge SDK's validator
expect. The bundle includes the verifiers environment, the records and a
vendored copy of regllm, so the reward workers need no GitHub access.
`bundle.py` also writes the training data in the SDK's
`{"id", "metadata": {"prompt", "answer", "task", "info"}}` format. See
[integrations/aws-nova-forge/README.md](../integrations/aws-nova-forge/README.md).

## OpenPipe ART and W&B Training (Serverless RL)

```bash
uv pip install openpipe-art "git+https://github.com/esploro-group/regllm#subdirectory=integrations/openpipe-art"
WANDB_API_KEY=... python -m regllm_art.train out --base-model Qwen/Qwen3.8-27B   # hosted
python -m regllm_art.train out --backend local --base-model Qwen/Qwen2.5-7B-Instruct
```

`rollout(model, record)` returns an `art.Trajectory` with
`reward = grade(record, reply).score`. Hosted runs need a W&B account. See
[integrations/openpipe-art/README.md](../integrations/openpipe-art/README.md).

## Eval Protocol

```bash
uv pip install eval-protocol "git+https://github.com/esploro-group/regllm#subdirectory=integrations/eval-protocol"
REGLLM_RECORDS=out REGLLM_EP_MODEL=<model id> pytest integrations/eval-protocol/eval_regllm.py
```

`records_to_rows` is an `@evaluation_test` `dataset_adapter` over the `eval`
split. `grade_row` sets `evaluation_result` from `grade`. See
[integrations/eval-protocol/README.md](../integrations/eval-protocol/README.md).

## Installing from a checkout

Each integration declares `regllm @ git+https://github.com/esploro-group/regllm`.
Inside a checkout, `[tool.uv.sources]` points uv at the checkout instead, so
this works offline:

```bash
uv pip install -e . -e integrations/verifiers
```

None of these packages is published to a registry. Training libraries
(verifiers, tinker-cookbook, ART, Eval Protocol, NeMo Gym) are never
dependencies of regllm itself.
