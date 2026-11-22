#!/usr/bin/env bash
# Build mtl_triton._C (csrc/) against the Triton SDK that build_triton.sh exported,
# and copy it into src/mtl_triton/.
#
# Usage: scripts/build_ext.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SDK="$ROOT/.build/triton-sdk"
BUILD="$ROOT/.build/ext"
VENV="$ROOT/.venv"

die() { echo "build_ext: $*" >&2; exit 1; }

[[ -f "$SDK/lib/libTritonCore.a" ]] || die "no Triton SDK in $SDK; run make build-triton"
llvm_dir="$(cat "$SDK/llvm_dir")"
[[ -d "$llvm_dir" ]] || die "LLVM package $llvm_dir is missing; run FORCE=1 make build-triton"

PATH="$VENV/bin:$PATH" cmake -S "$ROOT/csrc" -B "$BUILD" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DTRITON_SDK="$SDK" \
  -DPython_EXECUTABLE="$VENV/bin/python" >/dev/null
PATH="$VENV/bin:$PATH" cmake --build "$BUILD"
rm -f "$ROOT"/src/mtl_triton/_C*.so
cp "$BUILD"/_C*.so "$ROOT/src/mtl_triton/"
echo "build_ext: $(basename "$BUILD"/_C*.so) ($(du -h "$BUILD"/_C*.so | cut -f1))"
