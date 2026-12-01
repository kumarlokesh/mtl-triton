#!/usr/bin/env bash
# Check the built wheel before it is published: for each torch version the
# wheel allows, a clean venv gets only the wheel, the pinned Triton build and
# the test dependencies, and the full test suite (all three tiers) runs from
# this checkout against the installed package. Run on a Mac with a Metal GPU.
#
# Usage: scripts/check_wheel.sh             (after `make wheel`)
#        TORCH_VERSIONS="2.14.1" scripts/check_wheel.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK="$ROOT/.build/wheel-check"
TORCH_VERSIONS="${TORCH_VERSIONS:-2.14.1 2.15.0}"
export UV_SYSTEM_CERTS=1

die() { echo "check_wheel: $*" >&2; exit 1; }

wheel="$(ls "$ROOT"/dist/mtl_triton-*-cp312-abi3-macosx_26_0_arm64.whl 2>/dev/null | tail -n 1)"
[[ -n "$wheel" ]] || die "no wheel in dist/; run make wheel"
sha="$(grep -E '^TRITON_SHA=' "$ROOT/scripts/build_triton.sh" | cut -d'"' -f2)"
triton="$(ls "$ROOT"/.build/wheels/triton-*+git"${sha:0:8}"-*.whl 2>/dev/null | head -n 1)"
[[ -n "$triton" ]] || die "no Triton wheel for ${sha:0:8} in .build/wheels; run make build-triton"
kvkernels="$(grep -E '"kvkernels==' "$ROOT/pyproject.toml" | tr -d ' ",')"

for torch in $TORCH_VERSIONS; do
  venv="$WORK/torch-$torch"
  rm -rf "$venv"
  uv venv --quiet --python 3.12 "$venv"
  # --no-config: the development torch pin in pyproject.toml does not apply.
  VIRTUAL_ENV="$venv" uv pip install --quiet --no-config "torch==$torch" "$triton" "$wheel" \
    pytest pytest-timeout numpy scipy "$kvkernels"
  echo "check_wheel: $(basename "$wheel") with torch $torch"
  # From outside src/, so `mtl_triton` is the installed wheel; the development
  # environment's own torch pin is the one test that does not apply.
  (cd "$ROOT" && "$venv/bin/python" -m pytest -q -p no:cacheprovider \
    --deselect tests/test_toolchain.py::test_torch_is_pinned)
  "$venv/bin/python" -c "import mtl_triton; assert '/site-packages/' in mtl_triton.__file__"
done
echo "check_wheel: passed for torch $TORCH_VERSIONS"
