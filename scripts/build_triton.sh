#!/usr/bin/env bash
# Build the pinned Triton from source and install it into the project venv.
# Triton is never patched; Proton is not built; the wheel goes to .build/wheels/.
#
# Usage: scripts/build_triton.sh          build if no wheel for the pinned SHA exists, then install
#        FORCE=1 scripts/build_triton.sh  rebuild even if the wheel exists
set -euo pipefail

TRITON_TAG="v3.8.0"
TRITON_SHA="c01b6774b1865984607d89d89d3a10833de92037"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="$ROOT/.build/triton"
WHEELS="$ROOT/.build/wheels"
LOG="$ROOT/.build/triton-build.log"
VENV="$ROOT/.venv"
PY="$VENV/bin/python"

export UV_SYSTEM_CERTS=1   # uv trusts the macOS keychain (TLS-intercepting networks)

die() { echo "build_triton: $*" >&2; exit 1; }

[[ "$(uname -s)" == "Darwin" && "$(uname -m)" == "arm64" ]] || die "macOS arm64 only"
command -v uv >/dev/null || die "uv not found (brew install uv)"
[[ -x "$PY" ]] || uv venv "$VENV" --python 3.12

short_sha="${TRITON_SHA:0:8}"
wheel="$(ls "$WHEELS"/triton-*+git"$short_sha"-*.whl 2>/dev/null | head -n 1 || true)"

if [[ -n "$wheel" && "${FORCE:-0}" != "1" ]]; then
  # A wheel for the pinned SHA exists (locally or from the CI cache).
  echo "build_triton: reusing $(basename "$wheel")"
else
  # 1. Source at the pinned tag, verified against the pinned SHA.
  if [[ ! -d "$SRC/.git" ]]; then
    mkdir -p "$(dirname "$SRC")"
    git clone --quiet --depth 1 --branch "$TRITON_TAG" \
      https://github.com/triton-lang/triton.git "$SRC"
  fi
  head_sha="$(git -C "$SRC" rev-parse HEAD)"
  [[ "$head_sha" == "$TRITON_SHA" ]] || die "$SRC is at $head_sha, expected $TRITON_SHA ($TRITON_TAG)"
  [[ -z "$(git -C "$SRC" status --porcelain --untracked-files=no)" ]] \
    || die "$SRC has local modifications; Triton is never patched"

  # 2. Build dependencies (Triton's pyproject.toml; cmake must be < 4.0).
  uv pip install --quiet --python "$PY" \
    "setuptools>=40.8.0" wheel "cmake>=3.20,<4.0" "ninja>=1.11.1" "pybind11>=2.13.1" lit pip

  # 3. Wheel.
  mkdir -p "$WHEELS"
  rm -f "$WHEELS"/triton-*+git"$short_sha"-*.whl
  jobs="$(sysctl -n hw.perflevel0.physicalcpu 2>/dev/null || sysctl -n hw.ncpu)"
  echo "build_triton: building $TRITON_TAG ($short_sha) with MAX_JOBS=$jobs; log: $LOG"
  start=$(date +%s)
  (
    cd "$SRC"
    PATH="$VENV/bin:$PATH" TRITON_BUILD_PROTON=OFF MAX_JOBS="$jobs" \
      "$PY" -m pip wheel . --no-build-isolation --no-deps -w "$WHEELS" -v
  ) >"$LOG" 2>&1 || { tail -n 50 "$LOG" >&2; die "build failed; see $LOG"; }
  echo "build_triton: built in $(( $(date +%s) - start )) s"
  wheel="$(ls "$WHEELS"/triton-*+git"$short_sha"-*.whl | head -n 1)"
fi

# 4. Install.
uv pip install --quiet --python "$PY" --reinstall-package triton "$wheel"
"$PY" -c "import triton; print('build_triton: installed triton', triton.__version__)"
