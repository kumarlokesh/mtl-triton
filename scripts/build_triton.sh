#!/usr/bin/env bash
# Build the pinned Triton from source and install it into the project venv.
# Triton is never patched; Proton is not built; the wheel goes to .build/wheels/.
#
# Usage: scripts/build_triton.sh            build if no wheel for the pinned SHA exists, then install
#        FORCE=1 scripts/build_triton.sh    rebuild even if the wheel exists
#        PROGRESS=1 scripts/build_triton.sh print build progress (always on in CI)
set -euo pipefail

# Everything that changes the built wheel is a TRITON_* line here; CI keys its
# wheel cache on exactly these lines, so other edits to this script reuse it.
TRITON_TAG="v3.9.0"
TRITON_SHA="b7ddcf86c095de79527ba3098503e73158bb94bd"
TRITON_BUILD_PROTON="OFF"
TRITON_MACOSX_DEPLOYMENT_TARGET="26.0"   # the oldest supported macOS; sets the wheel tag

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
wheel_glob="triton-*+git$short_sha-*-macosx_${TRITON_MACOSX_DEPLOYMENT_TARGET//./_}_arm64.whl"
wheel="$(ls "$WHEELS"/$wheel_glob 2>/dev/null | head -n 1 || true)"
recipe="$(grep -E '^TRITON_[A-Z_]+=' "${BASH_SOURCE[0]}")"
stamp="$SRC/build/.mtl-triton-recipe"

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
  [[ -z "$(git -C "$SRC" status --porcelain --untracked-files=no)" ]] \
    || die "$SRC has local modifications; Triton is never patched"
  if [[ "$(git -C "$SRC" rev-parse HEAD)" != "$TRITON_SHA" ]]; then
    # The pin moved: fetch the new tag into the existing clone.
    git -C "$SRC" fetch --quiet --depth 1 origin tag "$TRITON_TAG" --no-tags
    git -C "$SRC" checkout --quiet "$TRITON_SHA"
  fi
  # CMake caches the LLVM package and the deployment target on first configure,
  # so a build tree made with other TRITON_* settings is discarded.
  if [[ -d "$SRC/build" && "$(cat "$stamp" 2>/dev/null)" != "$recipe" ]]; then
    rm -rf "$SRC/build"
  fi
  head_sha="$(git -C "$SRC" rev-parse HEAD)"
  [[ "$head_sha" == "$TRITON_SHA" ]] || die "$SRC is at $head_sha, expected $TRITON_SHA ($TRITON_TAG)"

  # 2. Build dependencies: the [build-system] requires of Triton's own
  #    pyproject.toml at the pinned tag (the wheel is built without isolation).
  build_reqs=()
  while IFS= read -r req; do build_reqs+=("$req"); done < <(
    "$PY" -c 'import sys, tomllib
print("\n".join(tomllib.load(open(sys.argv[1], "rb"))["build-system"]["requires"]))' \
      "$SRC/pyproject.toml")
  uv pip install --quiet --python "$PY" "${build_reqs[@]}" wheel lit pip

  # 3. Wheel.
  mkdir -p "$WHEELS"
  rm -f "$WHEELS"/triton-*+git"$short_sha"-*.whl
  jobs="$(sysctl -n hw.perflevel0.physicalcpu 2>/dev/null || sysctl -n hw.ncpu)"
  echo "build_triton: building $TRITON_TAG ($short_sha) with MAX_JOBS=$jobs; log: $LOG"
  start=$(date +%s)
  build() {
    cd "$SRC"
    PATH="$VENV/bin:$PATH" TRITON_BUILD_PROTON="$TRITON_BUILD_PROTON" MAX_JOBS="$jobs" \
      MACOSX_DEPLOYMENT_TARGET="$TRITON_MACOSX_DEPLOYMENT_TARGET" \
      "$PY" -m pip wheel . --no-build-isolation --no-deps -w "$WHEELS" -v
  }
  if [[ -n "${CI:-}" || "${PROGRESS:-0}" == "1" ]]; then
    # Full output to the log; downloads, errors and every 5% of compile steps
    # (ninja's [done/total] counter) to the console, so a long build is visibly alive.
    set +e
    (build) 2>&1 | tee "$LOG" | awk -v start="$start" '
      /downloading|[Ee]rror:/ { print "build_triton: " $0; fflush(); next }
      match($0, /\[[0-9]+\/[0-9]+\]/) {
        split(substr($0, RSTART + 1, RLENGTH - 2), n, "/")
        if (n[2] != total) { total = n[2]; last = -5 }   # a new ninja run
        pct = int(100 * n[1] / n[2])
        if (pct >= last + 5 || n[1] == n[2]) {
          last = pct
          clock = "date +%s"; clock | getline now; close(clock)   # macOS awk has no systime()
          printf "build_triton: %3d%% (%s/%s compile steps, %d s)\n", pct, n[1], n[2], now - start
          fflush()
        }
      }'
    status="${PIPESTATUS[0]}"
    set -e
    [[ "$status" == 0 ]] || { tail -n 50 "$LOG" >&2; die "build failed; see $LOG"; }
  else
    (build) >"$LOG" 2>&1 || { tail -n 50 "$LOG" >&2; die "build failed; see $LOG"; }
  fi
  echo "build_triton: built in $(( $(date +%s) - start )) s"
  echo "$recipe" > "$stamp"
  wheel="$(ls "$WHEELS"/$wheel_glob 2>/dev/null | head -n 1 || true)"
  [[ -n "$wheel" ]] || die "no wheel matching $wheel_glob in $WHEELS"
fi

# 4. Install.
uv pip install --quiet --python "$PY" --reinstall-package triton "$wheel"
"$PY" -c "import triton; print('build_triton: installed triton', triton.__version__)"
