"""Generated MSL: its shape (host tier), that Metal compiles it (compile tier),
and the errors for features that are not supported yet (host tier)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import triton
import triton.language as tl

from mtl_triton.compiler import NotImplementedYetError
from tests.harness import compile_msl, metal_compile
from tests.kernels import COMPILE_CASES


@pytest.mark.compile
@pytest.mark.parametrize("case", sorted(COMPILE_CASES))
def test_generated_msl_compiles(case: str, tmp_path: Path) -> None:
    kernel, signature, constexprs = COMPILE_CASES[case]
    metal_compile(compile_msl(kernel, signature, constexprs), tmp_path)


@pytest.mark.compile
@pytest.mark.parametrize("num_warps", [1, 2, 8, 32])
def test_generated_msl_compiles_for_each_num_warps(num_warps: int, tmp_path: Path) -> None:
    kernel, signature, constexprs = COMPILE_CASES["add_fp32"]
    metal_compile(compile_msl(kernel, signature, constexprs, num_warps=num_warps), tmp_path)


def test_msl_is_readable() -> None:
    kernel, signature, constexprs = COMPILE_CASES["add_fp32"]
    msl = compile_msl(kernel, signature, constexprs)
    # Parameters are named after the Triton parameters, in order, one buffer each.
    assert re.search(
        r"kernel void add_kernel\(\n"
        r"    device float\* x_ptr \[\[buffer\(0\)\]\],\n"
        r"    device float\* y_ptr \[\[buffer\(1\)\]\],\n"
        r"    device float\* output_ptr \[\[buffer\(2\)\]\],\n"
        r"    constant int& n_elements \[\[buffer\(3\)\]\],\n",
        msl,
    ), msl
    # Source lines appear as comments, and values are named after Triton variables.
    assert re.search(r"// kernels\.py:\d+\n", msl), msl
    assert re.search(r"\bbool mask_\d+ = ", msl), msl
    # Triton's two scratch pointers are left out when unused.
    assert "buffer(4)" not in msl


@triton.jit
def atomic_kernel(x_ptr):
    tl.atomic_add(x_ptr, 1.0)


@triton.jit
def print_kernel(x_ptr):
    tl.device_print("x", tl.load(x_ptr))


@triton.jit
def fp64_kernel(x_ptr, out_ptr):
    tl.store(out_ptr, tl.load(x_ptr) * 2.0)


@pytest.mark.parametrize(
    ("kernel", "signature", "message"),
    [
        (atomic_kernel, {"x_ptr": "*fp32"}, "atomic"),
        (print_kernel, {"x_ptr": "*fp32"}, "device_print"),
        (fp64_kernel, {"x_ptr": "*fp64", "out_ptr": "*fp64"}, "fp64 is not supported"),
    ],
    ids=["atomic", "device_print", "fp64"],
)
def test_unsupported_features_fail_with_a_named_error(
    kernel: object, signature: dict[str, str], message: str
) -> None:
    with pytest.raises(NotImplementedYetError, match=message):
        compile_msl(kernel, signature, {})


def test_shared_memory_size_reaches_metadata() -> None:
    @triton.jit
    def row_sum(x_ptr, out_ptr, BLOCK: tl.constexpr):
        cols = tl.arange(0, BLOCK)
        tl.store(out_ptr, tl.sum(tl.load(x_ptr + cols), axis=0))

    from triton.compiler import ASTSource

    from tests.harness import COMPILE_TARGET

    src = ASTSource(
        fn=row_sum,
        signature={"x_ptr": "*fp32", "out_ptr": "*fp32", "BLOCK": "constexpr"},
        constexprs={"BLOCK": 256},
    )
    compiled = triton.compile(src, target=COMPILE_TARGET)
    # A cross-SIMD-group reduction goes through threadgroup memory.
    assert compiled.metadata.shared > 0
    assert f"{compiled.metadata.shared} bytes of shared memory" in compiled.asm["msl"].decode()
