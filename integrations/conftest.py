"""Shared fixtures for the integrations' pure-Python tests.

Run with ``uv run --locked python -I -m pytest integrations`` from the repository
root. The integration packages are not installed in regllm's own environment,
so their directories go on ``sys.path`` here. Optional training libraries
(verifiers, tinker-cookbook, ART, Eval Protocol, NeMo Gym) are never required;
tests that need one skip when it is missing.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

from regllm.pipeline import build
from regllm.sources import LocalTextAdapter

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
EXAMPLES = REPO / "examples" / "corpus"

for _pkg_dir in ("verifiers", "tinker", "openpipe-art", "eval-protocol"):
    _path = str(HERE / _pkg_dir)
    if _path not in sys.path:
        sys.path.insert(0, _path)


def load_script(relative: str, name: str):
    """Import a standalone script under ``integrations/`` by path."""
    path = HERE / relative
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def records_dir(tmp_path_factory) -> Path:
    """A ``regllm build`` of the example corpus (train and eval splits)."""
    out = tmp_path_factory.mktemp("regllm-build")
    build([LocalTextAdapter(EXAMPLES)], out_dir=out)
    return out


@pytest.fixture(scope="session")
def script():
    """``script(relative_path, module_name)`` imports a standalone integration script."""
    return load_script


# ``nemo-gym/gym/`` mirrors a NeMo Gym checkout: its tests import ``nemo_gym`` and the
# ``resources_servers`` package, so they run inside Gym (``gym env test``), not here.
collect_ignore = ["nemo-gym/gym"]
