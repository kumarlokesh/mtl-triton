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
def atomic_add_i64_used_kernel(x_ptr, out_ptr):
    tl.store(out_ptr, tl.atomic_add(x_ptr, 1))


@triton.jit
def atomic_cas_i64_kernel(x_ptr):
    tl.atomic_cas(x_ptr, tl.cast(0, tl.int64), tl.cast(1, tl.int64))


@triton.jit
def atomic_max_i64_kernel(x_ptr):
    tl.atomic_max(x_ptr, -1)


@triton.jit
def atomic_xchg_i64_kernel(x_ptr):
    tl.atomic_xchg(x_ptr, 1)


@triton.jit
def atomic_poll_timeout_kernel(x_ptr):
    tl.atomic_poll(x_ptr, 1, timeout_ns=1000)


@triton.jit
def fp64_kernel(x_ptr, out_ptr):
    tl.store(out_ptr, tl.load(x_ptr) * 2.0)


@pytest.mark.parametrize(
    ("kernel", "signature", "message"),
    [
        (
            atomic_add_i64_used_kernel,
            {"x_ptr": "*i64", "out_ptr": "*i64"},
            "64-bit atomic whose result is used",
        ),
        (atomic_cas_i64_kernel, {"x_ptr": "*i64"}, "64-bit atomic_cas"),
        (atomic_max_i64_kernel, {"x_ptr": "*i64"}, "signed 64-bit atomic max and min"),
        (atomic_xchg_i64_kernel, {"x_ptr": "*i64"}, "64-bit atomic_xchg"),
        (atomic_poll_timeout_kernel, {"x_ptr": "*i32"}, "atomic_poll with a timeout"),
        (fp64_kernel, {"x_ptr": "*fp64", "out_ptr": "*fp64"}, "fp64 is not supported"),
    ],
    ids=[
        "atomic_add_i64_used",
        "atomic_cas_i64",
        "atomic_max_i64",
        "atomic_xchg_i64",
        "atomic_poll_timeout",
        "fp64",
    ],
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


def test_bf16_needs_a_measured_gpu_family() -> None:
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    from tests.kernels import max_kernel

    src = ASTSource(
        fn=max_kernel,
        signature={"x_ptr": "*bf16", "out_ptr": "*bf16", "BLOCK": "constexpr"},
        constexprs={"BLOCK": 1024},
    )
    with pytest.raises(NotImplementedYetError, match="bfloat16 is not supported on apple8"):
        triton.compile(src, target=GPUTarget("metal", "apple8", 32))
