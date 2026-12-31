"""regllm-env: a verifiers environment over regllm records.

Install it next to the trainer that runs verifiers environments, then load it
by id::

    import verifiers as vf
    env = vf.load_environment("regllm-env", records_path="out")

The environment is single-turn: the model sees the record's own prompt
(system and user turns) and its reply is scored by
:func:`regllm.graders.grade`. The reward is the grader's total score; the
citation, grounding and verdict components are reported as zero-weight metrics.

This is a community integration by esploro-group, not an official
verifiers or Prime Intellect package. It targets the classic verifiers API
(``SingleTurnEnv`` + ``Rubric``) that tinker-cookbook, NeMo Gym and the Nova
Forge starter kit load.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from regllm.environments import (
    RecordIndex,
    load_split,
    record_to_row,
    response_text,
    score_metrics,
)
from regllm.schema import Record

__all__ = [
    "ENV_ID",
    "RECORDS_ENV_VAR",
    "build_rows",
    "load_environment",
    "make_reward_funcs",
    "resolve_records_path",
]

ENV_ID = "regllm-env"

#: Environment variable read when ``records_path`` is not passed.
RECORDS_ENV_VAR = "REGLLM_RECORDS"

#: Records shipped inside the package by the Nova Forge bundler, if present.
PACKAGED_RECORDS = Path(__file__).parent / "data" / "records.jsonl"

RewardFunc = Callable[..., float]


def resolve_records_path(records_path: str | os.PathLike[str] | None = None) -> Path:
    """Pick the records to load: argument, then ``$REGLLM_RECORDS``, then packaged data."""
    if records_path:
        return Path(records_path)
    env_value = os.environ.get(RECORDS_ENV_VAR)
    if env_value:
        return Path(env_value)
    if PACKAGED_RECORDS.is_file():
        return PACKAGED_RECORDS
    raise ValueError(
        "regllm-env needs records: pass records_path (a `regllm build` output directory "
        f"or records.jsonl) or set ${RECORDS_ENV_VAR}"
    )


def build_rows(records: Sequence[Record]) -> list[dict[str, Any]]:
    """Dataset rows (``prompt``, ``question``, ``answer``, ``task``, ``info``)."""
    return [record_to_row(r) for r in records]


def make_reward_funcs(index: RecordIndex) -> list[tuple[RewardFunc, float]]:
    """Reward functions and their weights, in the classic verifiers signature.

    Each function takes ``completion`` (and optionally ``prompt`` and
    ``info``), finds the record through ``index`` and calls the grader. Only
    ``regllm_score`` carries weight; the components are logged as metrics.
    """

    def _metrics(completion: Any, prompt: Any = None, info: Any = None) -> dict[str, float]:
        record = index.resolve(info=info, prompt=prompt)
        return score_metrics(record, response_text(completion))

    def regllm_score(completion, prompt=None, info=None, **kwargs) -> float:
        return _metrics(completion, prompt, info)["score"]

    def citation(completion, prompt=None, info=None, **kwargs) -> float:
        return _metrics(completion, prompt, info)["citation"]

    def grounding(completion, prompt=None, info=None, **kwargs) -> float:
        return _metrics(completion, prompt, info)["grounding"]

    def verdict(completion, prompt=None, info=None, **kwargs) -> float:
        return _metrics(completion, prompt, info)["verdict"]

    return [(regllm_score, 1.0), (citation, 0.0), (grounding, 0.0), (verdict, 0.0)]


def load_environment(
    records_path: str | os.PathLike[str] | None = None,
    split: str = "train",
    **kwargs: Any,
):
    """Build a ``verifiers.SingleTurnEnv`` over regllm records.

    Args:
        records_path: a ``regllm build`` output directory or ``records.jsonl``.
            Defaults to ``$REGLLM_RECORDS``, then to records packaged with the
            environment (the Nova Forge bundle ships them).
        split: records used as the training dataset: ``"train"``, ``"eval"`` or
            ``"all"``. The ``eval`` split is always attached as the eval
            dataset when it has records. Held-out provisions stay held out only
            with the default ``--split-by citation`` and ``split="train"``;
            ``"all"`` and ``"eval"`` put eval records in the training dataset,
            so use them only for smoke runs.
        **kwargs: passed through to ``SingleTurnEnv`` (for example
            ``max_concurrent`` or ``sampling_args``).
    """
    import verifiers as vf
    from datasets import Dataset

    path = resolve_records_path(records_path)
    train = load_split(path, split)
    if not train:
        raise ValueError(f"no {split!r} records in {path}")
    evals = load_split(path, "eval")
    index = RecordIndex([*train, *evals])

    rubric = vf.Rubric()
    for func, weight in make_reward_funcs(index):
        if weight:
            rubric.add_reward_func(func, weight=weight)
        else:
            rubric.add_metric(func, weight=0.0)

    return vf.SingleTurnEnv(
        dataset=Dataset.from_list(build_rows(train)),
        eval_dataset=Dataset.from_list(build_rows(evals)) if evals else None,
        rubric=rubric,
        **kwargs,
    )
