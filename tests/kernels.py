"""Kernels shared by the tests, and the cases the compile tier compiles.

Every kernel the gpu tier launches appears in COMPILE_CASES, so CI (which has no
GPU) still compiles its generated MSL.
"""

from __future__ import annotations

from typing import Any

import triton
import triton.language as tl


# From Triton's python/tutorials/01-vector-add.py at v3.9.0 (MIT License),
# unchanged apart from the comments.
@triton.jit
def add_kernel(x_ptr, y_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    output = x + y
    tl.store(output_ptr + offsets, output, mask=mask)


@triton.jit
def float_ops_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=1.0)
    y = tl.load(y_ptr + offs, mask=mask, other=1.0)
    a = (x * y - x) / (y + 2.0)
    b = tl.where(x > y, a, -a)
    c = tl.maximum(b, x - y)
    tl.store(out_ptr + offs, c, mask=mask)


@triton.jit
def int_ops_kernel(x_ptr, y_ptr, out_ptr, cmp_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    a = x * y + x - y  # wraps on overflow
    b = (a ^ (x << 3)) & ~(y >> 2)
    c = tl.minimum(b, x) + tl.maximum(b, y)
    tl.store(out_ptr + offs, c, mask=mask)
    tl.store(cmp_ptr + offs, (x < y) | (x == 7), mask=mask)


@triton.jit
def grid_kernel(out_ptr):
    # Each program writes its linear id, so every program must run exactly once.
    pid_x = tl.program_id(0)
    pid_y = tl.program_id(1)
    pid_z = tl.program_id(2)
    nx = tl.num_programs(0)
    ny = tl.num_programs(1)
    linear = (pid_z * ny + pid_y) * nx + pid_x
    tl.store(out_ptr + linear, linear)


@triton.jit
def scalars_kernel(ints_ptr, floats_ptr, a, b, c, d, e, f):
    tl.store(ints_ptr + 0, a.to(tl.int64))
    tl.store(ints_ptr + 1, b.to(tl.int64))
    tl.store(ints_ptr + 2, c.to(tl.int64))
    tl.store(ints_ptr + 3, e.to(tl.int64))
    tl.store(floats_ptr + 0, d)
    tl.store(floats_ptr + 1, f)


@triton.jit
def scale_kernel(x_ptr, out_ptr, n, SCALE: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    tl.store(out_ptr + offs, tl.load(x_ptr + offs, mask=mask) * SCALE, mask=mask)


@triton.jit
def transpose_kernel(x_ptr, out_ptr, M: tl.constexpr, N: tl.constexpr):
    # A layout conversion through threadgroup memory, with vector stores.
    rows = tl.arange(0, M)[:, None]
    cols = tl.arange(0, N)[None, :]
    x = tl.load(x_ptr + rows * N + cols)
    tl.store(out_ptr + cols * M + rows, x)


@triton.jit
def max_kernel(x_ptr, out_ptr, BLOCK: tl.constexpr):
    # A reduction across lanes with simdgroup shuffles.
    tl.store(out_ptr, tl.max(tl.load(x_ptr + tl.arange(0, BLOCK)), axis=0))


@triton.jit
def range_sum_kernel(out_ptr, lo, hi, STEP: tl.constexpr):
    acc = 0
    acc = acc.to(tl.int64)  # type: ignore[attr-defined]  # a Triton scalar in the kernel
    for i in range(lo, hi, STEP):
        acc += i
    tl.store(out_ptr, acc)


VECTOR = {"BLOCK": 1024}

COMPILE_CASES: dict[str, tuple[Any, dict[str, str], dict[str, Any]]] = {
    "add_fp32": (
        add_kernel,
        {
            "x_ptr": "*fp32",
            "y_ptr": "*fp32",
            "output_ptr": "*fp32",
            "n_elements": "i32",
            "BLOCK_SIZE": "constexpr",
        },
        {"BLOCK_SIZE": 1024},
    ),
    **{
        f"float_ops_{name}": (
            float_ops_kernel,
            {"x_ptr": ty, "y_ptr": ty, "out_ptr": ty, "n": "i32", "BLOCK": "constexpr"},
            VECTOR,
        )
        for name, ty in [("fp32", "*fp32"), ("fp16", "*fp16")]
    },
    **{
        f"int_ops_{name}": (
            int_ops_kernel,
            {
                "x_ptr": ty,
                "y_ptr": ty,
                "out_ptr": ty,
                "cmp_ptr": "*i1",
                "n": "i32",
                "BLOCK": "constexpr",
            },
            VECTOR,
        )
        for name, ty in [("i32", "*i32"), ("i64", "*i64"), ("i16", "*i16"), ("i8", "*i8")]
    },
    **{
        f"transpose_{name}": (
            transpose_kernel,
            {"x_ptr": ty, "out_ptr": ty, "M": "constexpr", "N": "constexpr"},
            {"M": 32, "N": 64},
        )
        for name, ty in [("i8", "*i8"), ("fp16", "*fp16"), ("fp32", "*fp32")]
    },
    **{
        f"max_{name}": (max_kernel, {"x_ptr": ty, "out_ptr": ty, "BLOCK": "constexpr"}, VECTOR)
        for name, ty in [("i64", "*i64"), ("bf16", "*bf16"), ("i8", "*i8"), ("fp32", "*fp32")]
    },
    **{
        f"range_sum_{name}_step{step}": (
            range_sum_kernel,
            {"out_ptr": "*i64", "lo": ty, "hi": ty, "STEP": "constexpr"},
            {"STEP": step},
        )
        for name, ty in [("i32", "i32"), ("i64", "i64")]
        for step in (1, -3)
    },
    "grid": (grid_kernel, {"out_ptr": "*i32"}, {}),
    "scalars": (
        scalars_kernel,
        {
            "ints_ptr": "*i64",
            "floats_ptr": "*fp32",
            "a": "i32",
            "b": "u32",
            "c": "i64",
            "d": "fp32",
            "e": "i1",
            "f": "fp16",
        },
        {},
    ),
    "scale": (
        scale_kernel,
        {
            "x_ptr": "*fp32",
            "out_ptr": "*fp32",
            "n": "i32",
            "SCALE": "constexpr",
            "BLOCK": "constexpr",
        },
        {"SCALE": 3.0, "BLOCK": 256},
    ),
}
