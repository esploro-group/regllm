# regllm on NVIDIA NeMo Gym

A community integration by esploro-group. It is not part of NeMo Gym and
NVIDIA does not endorse it.

[NeMo Gym](https://github.com/NVIDIA-NeMo/Gym) serves RL environments to
trainers such as NeMo RL. regllm offers two ways in. Both reward the policy
with `regllm.graders.grade`, so a score here means the same thing as anywhere
else regllm runs.

| Route | Status | What it is |
| --- | --- | --- |
| A. `verifiers_agent` | Supported | Gym's built-in agent runs the verifiers environment `regllm-env` |
| B. `regllm` resources server | Supported | `gym/`: a Gym resources server and environment whose `verify()` returns the grade |

## Try it locally

No account, credentials or GPU are needed. From a checkout of this repository:

```bash
uv run --locked python -I -m pytest tests/test_environments_smoke.py -v -k nemo_gym
uv run --locked python -I -m pytest integrations/nemo-gym -v
```

The smoke test builds the example corpus and runs `install.py` into a
temporary directory. It then scores every row with the generated
`scoring_core.py` for each fake policy and checks every reward against
`regllm.graders.grade`. The `integrations/nemo-gym` tests check the rows, the
header swap, the configs and the verifier fixture cases. The `verifiers_agent`
route is covered by `-k verifiers`. The server's own tests,
`gym/resources_servers/regllm/tests/`, import `nemo_gym`, so they run inside a
Gym checkout (route B below).

## A. Through `verifiers_agent`

Gym's `responses_api_agents/verifiers_agent` loads any installed verifiers
environment by id. Gym pins verifiers at commit `b2e4e81`, and regllm-env is
tested against that commit.

```bash
# 1. Records
regllm build examples/corpus -o /abs/path/out

# 2. In your Gym checkout: install the environment into the agent server.
#    Add this line to responses_api_agents/verifiers_agent/pyproject.toml
#    under [project] dependencies:
#      "regllm-env @ git+https://github.com/esploro-group/regllm#subdirectory=integrations/verifiers",
cp <regllm>/integrations/nemo-gym/verifiers_agent/regllm.yaml \
   responses_api_agents/verifiers_agent/configs/regllm.yaml
#    edit vf_env_args.records_path in that file to /abs/path/out

# 3. Task rows, made in a separate venv as Gym's verifiers_agent README advises
#    (with verifiers and regllm-env installed)
cd responses_api_agents/verifiers_agent
python scripts/create_dataset.py --env-id regllm-env \
    --env-args '{"records_path": "/abs/path/out"}' --output data/regllm.jsonl
cd ../..

# 4. Serve and roll out (env.yaml points policy_base_url at your model)
gym env start --config responses_api_agents/verifiers_agent/configs/regllm.yaml \
    --model-type vllm_model
gym eval run --no-serve --agent verifiers_agent \
    --input responses_api_agents/verifiers_agent/data/regllm.jsonl \
    --output responses_api_agents/verifiers_agent/data/regllm-rollouts.jsonl --limit 5
```

From there, train with NeMo RL, or any trainer Gym supports, on the same
config. Check the trained model on the held-out split with `regllm eval`.

## B. The `regllm` resources server and environment

`gym/` mirrors the paths of a Gym checkout:

- `resources_servers/regllm/`
  - `app.py`: `RegllmResourcesServer`. Its `verify()` reads the row's
    `task_type`, `reference`, `citations`, and optional `labels`, `expected_label`
    and `citation_jurisdictions`, and scores the reply's output text. It returns
    `reward` with `citation`, `grounding` and `verdict`; the verdict is `null`
    for tasks without a Yes/No or labelled verdict.
  - `task_data.py`: the row schema.
  - `configs/regllm.yaml`: the resources server.
  - `tests/`: the server's tests and the verifier fixture (`verifier_cases.jsonl`).
  - `pyproject.toml` and `README.md`.
- `environments/regllm/`: the manifest, the config (`simple_agent` plus the
  train, validation and example datasets) and a README.
- `ruff.toml`: Gym's lint settings for these files. It is not copied.

`install.py` copies the tree into a Gym checkout and writes the files that
are generated:

- `scoring_core.py`: the standard-library copy of `regllm.graders` from
  `regllm.export.scoring_source`. It is the same embedded core that regllm's
  exported graders use, so the server needs no regllm install and its scores
  match `grade` exactly.
- `data/example.jsonl`: five rows, one per task type.
- `data/train.jsonl` and `data/validation.jsonl`.

Each row is `responses_create_params.input` (the record's messages) plus
`record_id`, `task_type`, `reference`, `citations` and `citation_hashes` (the
record's provenance hashes), with optional `labels` and `expected_label` for
labelled compliance checks and `citation_jurisdictions` for cross-jurisdiction
records.

```bash
regllm build examples/corpus -o out
uv run python integrations/nemo-gym/install.py out --gym-dir /path/to/Gym

cd /path/to/Gym                      # with Gym's venv active (uv sync --extra dev)
uv lock --project resources_servers/regllm
gym env validate regllm
gym env test regllm                  # verifier fixture
gym env test --resources-server regllm

# Terminal 1
gym env start --environment regllm --model-type openai_model \
    --model-url "$POLICY_URL" --model "$POLICY_MODEL" --model-api-key "$POLICY_API_KEY"
# Terminal 2
gym eval run --no-serve --environment regllm --model-type openai_model \
    --model-url "$POLICY_URL" --model "$POLICY_MODEL" --model-api-key "$POLICY_API_KEY" \
    --input resources_servers/regllm/data/validation.jsonl --output results/regllm.jsonl
```

### What was tested

Tested against Gym `227e1177403bb675933d2d9252a5713b7bd02d69` (main on
2026-12-20), Python 3.13:

- `gym env validate regllm`, `gym env test regllm` (4 fixture cases) and
  `gym env test --resources-server regllm` (12 tests) pass.
  `pre-commit run` passes on the files.
- `gym env start --resources-server regllm`, then 156 `POST /verify` calls
  built from all 26 example-corpus rows. Each row got a correct answer, an
  empty answer, a citation-only answer, a partial answer, a wrong citation
  and, for compliance checks, a flipped or bare verdict. Every reward and
  component equalled `grade`.
- `gym env start --environment regllm` with `openai_model` pointed at an
  offline stub endpoint, then `gym eval run` over all 26 rows: no failures,
  and every reward equalled `grade`. Gym ships no mock policy model, so the
  stub stood in for one. No real model has been run.

### Upstream

To prepare the contribution to Gym, run `install.py` with `--nvidia-header`.
This swaps regllm's MIT header for the Apache-2.0 SPDX header that Gym
requires on new files. Then run `ruff format resources_servers/regllm`, which
reformats the generated core to Gym's style, and `uv lock`. Commit with
`git commit -s` (DCO). The contribution has not been submitted yet.
