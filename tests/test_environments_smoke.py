"""Local smoke tests for every RL environment integration.

No credentials, no GPU, no network and no model are needed. Each test runs one
integration's own reward path over the whole example corpus. It uses fake
policies (an oracle that answers with the reference, one that only cites, one
that flips the verdict and one that says nothing) and checks every reward
against ``regllm.graders.grade``. When the integration's training library is
installed, the test also goes through the library's own types; otherwise that
part is skipped.

Run them with::

    uv run --locked python -I -m pytest tests/test_environments_smoke.py -v
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from regllm.environments import load_split, record_from_json
from regllm.graders import grade
from regllm.pipeline import build
from regllm.schema import Record
from regllm.sources import LocalTextAdapter

ROOT = Path(__file__).resolve().parent.parent
INTEGRATIONS = ROOT / "integrations"
for _pkg in ("verifiers", "tinker", "openpipe-art", "eval-protocol"):
    if str(INTEGRATIONS / _pkg) not in sys.path:
        sys.path.insert(0, str(INTEGRATIONS / _pkg))


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _flip(reference: str) -> str:
    if reference.startswith("Yes"):
        return "No" + reference[3:]
    if reference.startswith("No"):
        return "Yes" + reference[2:]
    return reference


#: Fake policies: record -> reply.
POLICIES = {
    "oracle": lambda r: r.reference,
    "cites_only": lambda r: "See " + "; ".join(r.citations) + ".",
    "flipped_verdict": lambda r: _flip(r.reference),
    "silent": lambda r: "",
}


@pytest.fixture(scope="module")
def corpus(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("smoke-build")
    build([LocalTextAdapter(ROOT / "examples" / "corpus")], out_dir=out)
    return out


@pytest.fixture(scope="module")
def records(corpus) -> list[Record]:
    recs = load_split(corpus, "all")
    assert {r.split for r in recs} == {"train", "eval"}
    return recs


def _expected(record: Record, reply: str) -> dict[str, float]:
    g = grade(record, reply)
    return {
        "score": g.score,
        "citation": g.citation,
        "grounding": g.grounding,
        "verdict": g.verdict or 0.0,
    }


def test_policies_spread_scores(records):
    """The fake policies must actually exercise different rewards."""
    means = {
        name: sum(grade(r, policy(r)).score for r in records) / len(records)
        for name, policy in POLICIES.items()
    }
    assert means["oracle"] == 1.0
    assert means["silent"] == 0.0
    assert means["oracle"] > means["flipped_verdict"] > means["silent"]
    assert 0.0 < means["cites_only"] < 1.0


@pytest.mark.parametrize("policy", POLICIES)
def test_verifiers_env_smoke(corpus, records, policy):
    from regllm_env import build_rows, make_reward_funcs

    from regllm.environments import RecordIndex

    funcs = {f.__name__: f for f, _ in make_reward_funcs(RecordIndex(records))}
    for record, row in zip(records, build_rows(records), strict=True):
        reply = POLICIES[policy](record)
        completion = [{"role": "assistant", "content": reply}]
        got = {
            name: funcs[fn](completion, prompt=row["prompt"], info=row["info"])
            for name, fn in (
                ("score", "regllm_score"),
                ("citation", "citation"),
                ("grounding", "grounding"),
                ("verdict", "verdict"),
            )
        }
        assert got == _expected(record, reply)


def test_verifiers_env_smoke_with_library(corpus):
    vf = pytest.importorskip("verifiers")
    if not hasattr(vf, "load_environment"):
        # A bare integrations/verifiers directory on sys.path imports as an empty
        # namespace package; newer verifiers builds without the classic API too.
        pytest.skip("the classic verifiers API (load_environment) is not installed")
    pytest.importorskip("datasets")
    import contextlib
    import inspect

    env = vf.load_environment("regllm-env", records_path=str(corpus))
    params = inspect.signature(env.rubric.score_rollout).parameters
    for row in env.dataset:
        record = record_from_json(row["info"]["record"])
        reply = POLICIES["cites_only"](record)
        state = {
            "prompt": row["prompt"],
            "completion": [{"role": "assistant", "content": reply}],
            "answer": row["answer"],
            "task": row["task"],
            "info": row["info"],
            "example_id": 0,
            "timing": {"generation_ms": 0, "scoring_ms": 0, "total_ms": 0},
            "trajectory": [],
            "responses": [],
        }
        args = (state, contextlib.nullcontext()) if "score_sem" in params else (state,)
        asyncio.run(env.rubric.score_rollout(*args))
        assert state["reward"] == grade(record, reply).score


@pytest.mark.parametrize("policy", POLICIES)
def test_tinker_smoke(records, policy):
    from regllm_tinker.scoring import score_reply

    for record in records:
        reply = POLICIES[policy](record)
        reward, metrics = score_reply(record, reply)
        assert reward == grade(record, reply).score
        assert metrics == _expected(record, reply)


def test_tinker_env_smoke_with_library(records):
    pytest.importorskip("tinker_cookbook")
    from regllm_tinker.env import RegllmEnv

    class FakeRenderer:
        """Stands in for a tokenizer-backed renderer; the 'tokens' are the reply text."""

        def get_stop_sequences(self):
            return []

        def build_generation_prompt(self, convo):
            return convo

        def parse_response(self, action):
            return {"role": "assistant", "content": action}, SimpleNamespace(is_clean=True)

    for record in records:
        env = RegllmEnv(record, FakeRenderer())
        observation, _ = asyncio.run(env.initial_observation())
        assert observation == record.messages
        reply = POLICIES["flipped_verdict"](record)
        result = asyncio.run(env.step(reply))
        assert result.episode_done
        assert result.reward == grade(record, reply).score
        assert result.metrics == _expected(record, reply)


@pytest.mark.parametrize("policy", POLICIES)
def test_nemo_gym_resources_server_smoke(corpus, records, policy, tmp_path):
    install = _load(INTEGRATIONS / "nemo-gym" / "install.py", "regllm_nemo_install")
    install.install(corpus, tmp_path, commit="test")
    server_dir = tmp_path / "resources_servers" / "regllm"
    # The server scores with the generated scoring_core.py, which needs only the standard library.
    core = _load(server_dir / "scoring_core.py", "regllm_nemo_scoring_core")
    rows = [
        json.loads(line)
        for name in ("train.jsonl", "validation.jsonl")
        for line in (server_dir / "data" / name).read_text().splitlines()
    ]
    assert len(rows) == len(records)
    for row in rows:
        record = next(r for r in records if r.id == row["record_id"])
        reply = POLICIES[policy](record)
        # app.py passes exactly these row fields and the reply's output text.
        got = core.score(row["task_type"], row["reference"], row["citations"], reply)
        assert got == grade(record, reply).to_dict()


@pytest.mark.parametrize("policy", POLICIES)
def test_nova_forge_bundle_smoke(corpus, policy, tmp_path, monkeypatch):
    bundler = _load(INTEGRATIONS / "aws-nova-forge" / "bundle.py", "regllm_nova_bundle")
    env_dir = bundler.bundle(corpus, tmp_path)
    monkeypatch.delenv("REGLLM_RECORDS", raising=False)
    bundled = _load(env_dir / "regllm_env" / "regllm_env.py", "regllm_nova_bundled_env")
    # load_environment() is called with no arguments on the reward workers.
    assert bundled.resolve_records_path() == env_dir / "regllm_env" / "data" / "records.jsonl"

    from regllm.environments import RecordIndex

    records = load_split(bundled.resolve_records_path(), "all")
    funcs = dict(bundled.make_reward_funcs(RecordIndex(records)))
    score = next(f for f in funcs if f.__name__ == "regllm_score")
    for name in ("training-data.jsonl", "eval-data.jsonl"):
        for line in (tmp_path / name).read_text().splitlines():
            meta = json.loads(line)["metadata"]  # what the SDK hands the env per sample
            record = record_from_json(meta["info"]["record"])
            reply = POLICIES[policy](record)
            completion = [{"role": "assistant", "content": reply}]
            assert score(completion, prompt=meta["prompt"], info=meta["info"]) == (
                grade(record, reply).score
            )


@pytest.mark.parametrize("policy", POLICIES)
def test_openpipe_art_smoke(records, policy):
    from regllm_art import prompt_messages, score_reply

    for record in records:
        assert prompt_messages(record) == record.messages
        reply = POLICIES[policy](record)
        reward, metrics = score_reply(record, reply)
        assert reward == grade(record, reply).score
        assert metrics == _expected(record, reply)


def test_openpipe_art_smoke_with_library(records):
    pytest.importorskip("art")
    from openai.types.chat import ChatCompletionMessage
    from openai.types.chat.chat_completion import ChatCompletion, Choice
    from regllm_art.train import rollout

    class FakeCompletions:
        def __init__(self, reply):
            self.reply = reply

        async def create(self, **kwargs):
            message = ChatCompletionMessage(role="assistant", content=self.reply)
            choice = Choice(index=0, finish_reason="stop", message=message)
            return ChatCompletion(
                id="fake", created=0, model="fake", object="chat.completion", choices=[choice]
            )

    class FakeModel:
        def __init__(self, reply):
            self.client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions(reply)))

        def openai_client(self):
            return self.client

        def get_inference_name(self):
            return "fake"

    for record in records:
        reply = POLICIES["cites_only"](record)
        trajectory = asyncio.run(rollout(FakeModel(reply), record))
        assert trajectory.reward == grade(record, reply).score
        assert trajectory.metadata["record_id"] == record.id


@pytest.mark.parametrize("policy", POLICIES)
def test_eval_protocol_smoke(records, policy):
    from regllm_eval_protocol import row_payload, score_payload

    for record in records:
        payload = row_payload(record)
        assert payload["input_metadata"]["row_id"] == record.id
        reply = POLICIES[policy](record)
        assert score_payload(payload["ground_truth"], reply) == _expected(record, reply)


def test_eval_protocol_smoke_with_library(records):
    pytest.importorskip("eval_protocol")
    from eval_protocol.models import Message
    from regllm_eval_protocol import grade_row, records_to_rows

    rows = records_to_rows([r.to_dict() for r in records])
    evals = {r.id: r for r in records if r.split == "eval"}
    assert {row.input_metadata.row_id for row in rows} == set(evals)
    for row in rows:
        record = evals[row.input_metadata.row_id]
        reply = POLICIES["flipped_verdict"](record)
        row.messages.append(Message(role="assistant", content=reply))
        assert grade_row(row).evaluation_result.score == grade(record, reply).score
