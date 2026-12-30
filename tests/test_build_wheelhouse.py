"""A wheelhouse rerun keeps only the regllm wheel just built."""

import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "build-wheelhouse.sh"

pytestmark = pytest.mark.skipif(
    sys.platform == "win32" or shutil.which("bash") is None,
    reason="needs bash",
)


def _write_stub(path: Path, body: str) -> None:
    path.write_text(body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)


def test_rerun_replaces_the_previous_regllm_wheel(tmp_path):
    stubs = tmp_path / "bin"
    stubs.mkdir()
    _write_stub(
        stubs / "uv",
        """#!/usr/bin/env bash
set -euo pipefail
if [[ "${1:-}" == "build" ]]; then
  out=""
  while [[ $# -gt 0 ]]; do
    if [[ "$1" == "--out-dir" ]]; then
      out="$2"
      shift 2
      continue
    fi
    shift
  done
  : > "$out/regllm-9.9.9-py3-none-any.whl"
  exit 0
fi
if [[ "${1:-}" == "export" ]]; then
  out=""
  while [[ $# -gt 0 ]]; do
    if [[ "$1" == "-o" ]]; then
      out="$2"
      shift 2
      continue
    fi
    shift
  done
  : > "$out"
  exit 0
fi
exit 1
""",
    )
    _write_stub(stubs / "uvx", "#!/usr/bin/env bash\nexit 0\n")

    out = tmp_path / "wheelhouse"
    out.mkdir()
    (out / "regllm-0.0.1-py3-none-any.whl").write_bytes(b"old")
    (out / "dependency-1.0.0-py3-none-any.whl").write_bytes(b"dep")

    env = os.environ.copy()
    env["PATH"] = f"{stubs}{os.pathsep}{env.get('PATH', '')}"
    result = subprocess.run(
        ["bash", str(SCRIPT), str(out)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    wheels = sorted(path.name for path in out.glob("regllm-*.whl"))
    assert wheels == ["regllm-9.9.9-py3-none-any.whl"]
    assert (out / "dependency-1.0.0-py3-none-any.whl").exists()
    sums = (out / "SHA256SUMS").read_text(encoding="utf-8")
    assert "regllm-9.9.9-py3-none-any.whl" in sums
    assert "0.0.1" not in sums
