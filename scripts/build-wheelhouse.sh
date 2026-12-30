#!/usr/bin/env bash
# Build a wheelhouse: every wheel needed to install regllm with no network.
#
# Run it on a machine that can reach your package index (PyPI or your mirror),
# then copy the output directory into the air-gapped network.
#
#   scripts/build-wheelhouse.sh [OUT_DIR]          default OUT_DIR: wheelhouse
#
# Settings (environment variables):
#   REGLLM_EXTRAS   space-separated extras to include, e.g. "llm" (default: none)
#   TARGET_PYTHON   Python version of the target machines, e.g. 3.12 (default: 3.12)
#   TARGET_PLATFORMS space-separated pip platform tags of the targets. pip does not
#                   widen a tag to older compatible ones, so list each one you accept
#                   (default: "manylinux_2_28_x86_64 manylinux_2_17_x86_64", for
#                   x86-64 Linux with glibc 2.28 or later; for Arm use the _aarch64
#                   tags, for Windows "win_amd64", for Apple silicon "macosx_11_0_arm64")
#   UV_DEFAULT_INDEX / PIP_INDEX_URL   your internal package mirror, if any
#   HTTPS_PROXY, SSL_CERT_FILE / PIP_CERT   proxy and CA bundle, if needed
#
# A rerun replaces the regllm wheel and leaves the dependency wheels alone.
# The script reads uv.lock (--frozen) and never changes it. It writes:
#   OUT_DIR/regllm-<version>-py3-none-any.whl
#   OUT_DIR/requirements.txt   hash-pinned runtime dependencies from uv.lock
#   OUT_DIR/*.whl              those dependencies, for the target platform
#   OUT_DIR/SHA256SUMS
set -euo pipefail

cd "$(dirname "$0")/.."
OUT="${1:-wheelhouse}"
PY="${TARGET_PYTHON:-3.12}"
PLATFORMS="${TARGET_PLATFORMS:-manylinux_2_28_x86_64 manylinux_2_17_x86_64}"

extras=()
for e in ${REGLLM_EXTRAS:-}; do extras+=(--extra "$e"); done
platforms=()
for p in $PLATFORMS; do platforms+=(--platform "$p"); done

mkdir -p "$OUT"
# Drop a regllm wheel left by an earlier run so the install glob matches one file.
if compgen -G "$OUT/regllm-*.whl" > /dev/null; then
  rm -f "$OUT"/regllm-*.whl
  echo "removed older regllm wheel(s) from wheelhouse"
fi
uv build --wheel --out-dir "$OUT"
uv export --frozen --no-dev --no-emit-project --format requirements.txt \
  ${extras[@]+"${extras[@]}"} -o "$OUT/requirements.txt" >/dev/null

# uv has no `pip download`, so use pip itself (run through uvx, nothing installed
# globally). PIP_INDEX_URL defaults to UV_DEFAULT_INDEX when only that is set.
if [[ -n "${UV_DEFAULT_INDEX:-}" && -z "${PIP_INDEX_URL:-}" ]]; then
  export PIP_INDEX_URL="$UV_DEFAULT_INDEX"
fi
uvx pip download \
  --dest "$OUT" \
  --require-hashes -r "$OUT/requirements.txt" \
  --only-binary=:all: \
  --python-version "$PY" --implementation cp "${platforms[@]}"

(cd "$OUT" && sha256sum -- *.whl requirements.txt > SHA256SUMS)
echo "wheelhouse ready: $OUT ($(ls "$OUT"/*.whl | wc -l) wheels, Python $PY, $PLATFORMS)"
echo "install offline with:"
echo "  pip install --no-index --find-links $OUT --require-hashes -r $OUT/requirements.txt"
echo "  pip install --no-index --no-deps $OUT/regllm-*.whl"
