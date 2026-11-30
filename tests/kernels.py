"""Kernels shared by the tests, and the cases the compile tier compiles.

Every kernel the gpu tier launches appears in COMPILE_CASES, so CI (which has no
GPU) still compiles its generated MSL.
"""

from __future__ import annotations

from typing import Any

import triton
import triton.language as tl
from triton.language.extra import libdevice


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


# Early returns: Triton writes an `if` that contains a `return` as branches
# between blocks, which the backend structures again.


@triton.jit
def guarded_sum_kernel(x_ptr, out_ptr, num_rows, BLOCK: tl.constexpr):
    # Programs past the last row return before a reduction (and its barrier).
    row = tl.program_id(0)
    if row >= num_rows:
        return
    offs = row * BLOCK + tl.arange(0, BLOCK)
    tl.store(out_ptr + row, tl.sum(tl.load(x_ptr + offs), axis=0))


@triton.jit
def nested_return_kernel(cond_ptr, val_ptr, out_ptr):
    # The shape of Triton's test_nested_if_else_return, one combination of the
    # three conditions per program; `val` reaches the store from two paths.
    c = cond_ptr + 3 * tl.program_id(0)
    val = 0
    if tl.load(c):
        if tl.load(c + 1):
            val = tl.load(val_ptr)
        else:
            return
    else:
        if tl.load(c + 2):  # noqa: SIM108  # an scf.if inside a branch, as in Triton's test
            val = tl.load(val_ptr + 1)
        else:
            val = tl.load(val_ptr + 2)
    tl.store(out_ptr + tl.program_id(0), val)


@triton.jit
def returns_in_arms_kernel(x_ptr, out_ptr, BLOCK: tl.constexpr):
    # Both arms of the outer `if` can return; only odd rows not divisible by 3
    # reach the last store.
    row = tl.program_id(0)
    x = tl.load(x_ptr + row * BLOCK + tl.arange(0, BLOCK))
    if row % 2 == 0:
        tl.store(out_ptr + row, tl.sum(x, axis=0))
        return
    else:
        if row % 3 == 0:
            tl.store(out_ptr + row, tl.max(x, axis=0))
            return
    tl.store(out_ptr + row, tl.min(x, axis=0))


@triton.jit
def tensor_through_join_kernel(x_ptr, out_ptr, mode_ptr, BLOCK: tl.constexpr):
    # A whole tensor reaches the store from two paths; a third returns.
    offs = tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs)
    mode = tl.load(mode_ptr)
    y = x + 1
    if mode == 1:
        y = x * 2
    elif mode == 2:
        return
    tl.store(out_ptr + offs, y)


@triton.jit
def _compare(x, y):
    if x < y:
        return -1
    elif x == y:
        return 0
    else:
        return 1


@triton.jit
def map_compare_kernel(x_ptr, y_ptr, out_ptr, BLOCK: tl.constexpr):
    # Returns in a mapped function: one branch goes to the same block with
    # either of two values.
    offs = tl.arange(0, BLOCK)
    z = tl.map_elementwise(_compare, tl.load(x_ptr + offs), tl.load(y_ptr + offs))
    tl.store(out_ptr + offs, z)


# Atomics (tests/test_atomics.py)


@triton.jit
def atomic_add_kernel(out, x, n, BINS: tl.constexpr, SEM: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    tl.atomic_add(out + offs % BINS, tl.load(x + offs, mask=m), mask=m, sem=SEM)


@triton.jit
def atomic_add_old_kernel(out, old, n, BINS: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    one = tl.full((BLOCK,), 1, tl.int32)
    tl.store(old + offs, tl.atomic_add(out + offs % BINS, one, mask=m), mask=m)


@triton.jit
def atomic_rmw_kernel(out, x, n, OP: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    v = tl.load(x + offs, mask=m)
    p = out + offs % 2
    if OP == "max":
        tl.atomic_max(p, v, mask=m)
    elif OP == "min":
        tl.atomic_min(p, v, mask=m)
    elif OP == "and":
        tl.atomic_and(p, v, mask=m)
    elif OP == "or":
        tl.atomic_or(p, v, mask=m)
    else:
        tl.atomic_xor(p, v, mask=m)


@triton.jit
def atomic_xchg_kernel(out, old, x, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    tl.store(old + offs, tl.atomic_xchg(out + offs % 4, tl.load(x + offs, mask=m), mask=m), mask=m)


@triton.jit
def lock_kernel(lock, counter, BLOCK: tl.constexpr):
    # The lock pattern of Triton's layer-norm tutorial: mutual exclusion
    # between running programs.
    while tl.atomic_cas(lock, 0, 1) == 1:
        pass
    offs = tl.arange(0, BLOCK)
    tl.store(counter + offs, tl.load(counter + offs) + 1)
    tl.debug_barrier()
    tl.atomic_xchg(lock, 0)


@triton.jit
def atomic_cas_kernel(out, old, n, DTYPE: tl.constexpr, BLOCK: tl.constexpr):
    # Each element is set once, by the first program whose CAS sees zero.
    offs = tl.arange(0, BLOCK)
    m = offs < n
    zero = tl.full((BLOCK,), 0, DTYPE)
    mine = tl.full((BLOCK,), tl.program_id(0) + 1, DTYPE)
    got = tl.atomic_cas(out + offs, zero, mine)
    tl.store(old + tl.program_id(0) * BLOCK + offs, got, mask=m)


@triton.jit
def atomic_load_store_kernel(flag, data, out, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    tl.atomic_store(data + offs, offs + 7, sem="release")
    tl.atomic_store(flag, 1, sem="release")
    seen = tl.atomic_load(flag, sem="acquire")
    tl.store(out + offs, tl.atomic_load(data + offs, sem="acquire") * seen)


@triton.jit
def atomic_poll_kernel(flag, out, BLOCK: tl.constexpr):
    tl.atomic_poll(flag, 5, sem="acquire")
    offs = tl.arange(0, BLOCK)
    tl.store(out + offs, tl.load(flag) + offs)


@triton.jit
def histogram_kernel(x, out, BINS: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    tl.store(out + tl.arange(0, BINS), tl.histogram(tl.load(x + offs), BINS))


@triton.jit
def atomic_use_result_kernel(index_ptr, out_ptr, SIZE: tl.constexpr):
    # The old values index a store: the result changes layout, and with it the
    # pointers, which cross SIMD-group lanes.
    rows = tl.arange(0, SIZE)[:, None]
    old = tl.atomic_add(index_ptr + rows, rows.to(index_ptr.dtype.element_ty), sem="relaxed")
    tl.store(out_ptr + old.to(tl.uint32) * SIZE + tl.arange(0, SIZE)[None, :], 5)


@triton.jit
def atomic_load_store_small_kernel(p, out, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    tl.atomic_store(p + offs, (offs * 3).to(p.dtype.element_ty), sem="release")
    tl.store(out + offs, tl.atomic_load(p + offs, sem="acquire"))


# device_print and device_assert (tests/test_debug.py)


@triton.jit
def print_kernel(x_ptr, BLOCK: tl.constexpr):
    x = tl.load(x_ptr + tl.arange(0, BLOCK))
    tl.device_print("x: ", x)
    tl.device_print("h: ", x, hex=True)
    print("pid:", tl.program_id(0))


@triton.jit(debug=True)
def assert_kernel(x_ptr, limit, BLOCK: tl.constexpr):
    x = tl.load(x_ptr + tl.arange(0, BLOCK))
    tl.device_assert(x < limit, "x below limit")


# libdevice (tests/test_libdevice.py): FN names a libdevice function.


@triton.jit
def libdevice_unary_kernel(x_ptr, out_ptr, n, FN: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m)
    tl.store(out_ptr + offs, getattr(libdevice, FN)(x), mask=m)


@triton.jit
def libdevice_binary_kernel(x_ptr, y_ptr, out_ptr, n, FN: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m)
    y = tl.load(y_ptr + offs, mask=m)
    tl.store(out_ptr + offs, getattr(libdevice, FN)(x, y), mask=m)


@triton.jit
def libdevice_ternary_kernel(
    x_ptr, y_ptr, z_ptr, out_ptr, n, FN: tl.constexpr, BLOCK: tl.constexpr
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m)
    y = tl.load(y_ptr + offs, mask=m)
    z = tl.load(z_ptr + offs, mask=m)
    tl.store(out_ptr + offs, getattr(libdevice, FN)(x, y, z), mask=m)


@triton.jit
def libdevice_quaternary_kernel(
    x_ptr, y_ptr, z_ptr, w_ptr, out_ptr, n, FN: tl.constexpr, BLOCK: tl.constexpr
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m)
    y = tl.load(y_ptr + offs, mask=m)
    z = tl.load(z_ptr + offs, mask=m)
    w = tl.load(w_ptr + offs, mask=m)
    tl.store(out_ptr + offs, getattr(libdevice, FN)(x, y, z, w), mask=m)


_LIBDEVICE_KERNELS = [
    libdevice_unary_kernel,
    libdevice_binary_kernel,
    libdevice_ternary_kernel,
    libdevice_quaternary_kernel,
]
_POINTER = {
    "fp32": "*fp32",
    "fp16": "*fp16",
    "bf16": "*bf16",
    "int32": "*i32",
    "int64": "*i64",
    "uint32": "*u32",
    "uint64": "*u64",
}


def _libdevice_cases() -> dict[str, tuple[Any, dict[str, str], dict[str, Any]]]:
    """One compile case per libdevice function, at its first signature."""
    from mtl_triton.libdevice import _SIGNATURES

    cases = {}
    for fn, sigs in _SIGNATURES.items():
        args, ret = sigs[0]
        names = ["x_ptr", "y_ptr", "z_ptr", "w_ptr"][: len(args)]
        signature = {name: _POINTER[a] for name, a in zip(names, args, strict=True)}
        signature.update(out_ptr=_POINTER[ret], n="i32", FN="constexpr", BLOCK="constexpr")
        cases[f"libdevice_{fn}"] = (
            _LIBDEVICE_KERNELS[len(args) - 1],
            signature,
            {"FN": fn, "BLOCK": 1024},
        )
    return cases


# tl.dot -----------------------------------------------------------------------


@triton.jit
def dot_kernel(
    a,
    b,
    c,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    OUT: tl.constexpr,
    TRANS_A: tl.constexpr,
    TRANS_B: tl.constexpr,
    ACC: tl.constexpr,
):
    """c = a @ b (+ c with ACC), each contiguous; with TRANS_A (TRANS_B) the
    operand is stored transposed and loaded with tl.trans."""
    m = tl.arange(0, M)
    n = tl.arange(0, N)
    k = tl.arange(0, K)
    if TRANS_A:
        x = tl.trans(tl.load(a + k[:, None] * M + m[None, :]))
    else:
        x = tl.load(a + m[:, None] * K + k[None, :])
    if TRANS_B:
        y = tl.trans(tl.load(b + n[:, None] * K + k[None, :]))
    else:
        y = tl.load(b + k[:, None] * N + n[None, :])
    out = c + m[:, None] * N + n[None, :]
    z = tl.dot(x, y, tl.load(out), out_dtype=OUT) if ACC else tl.dot(x, y, out_dtype=OUT)
    tl.store(out, z)


@triton.jit
def dot_loop_kernel(a, b, c, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """A tiled matmul with masked tails: the accumulator is carried through the
    K loop."""
    pm = tl.program_id(0)
    pn = tl.program_id(1)
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0, tl.float32)  # tl.zeros: not under the harness interpreter
    for k0 in range(0, K, BK):
        x = tl.load(
            a + rm[:, None] * K + (k0 + rk)[None, :],
            mask=(rm[:, None] < M) & ((k0 + rk)[None, :] < K),
            other=0.0,
        )
        y = tl.load(
            b + (k0 + rk)[:, None] * N + rn[None, :],
            mask=((k0 + rk)[:, None] < K) & (rn[None, :] < N),
            other=0.0,
        )
        acc = tl.dot(x, y, acc)
    tl.store(c + rm[:, None] * N + rn[None, :], acc, mask=(rm[:, None] < M) & (rn[None, :] < N))


@triton.jit
def dot3d_kernel(
    a, b, c, B: tl.constexpr, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, OUT: tl.constexpr
):
    """A batched (rank-3) dot."""
    i = tl.arange(0, B)[:, None, None]
    m = tl.arange(0, M)
    n = tl.arange(0, N)
    k = tl.arange(0, K)
    x = tl.load(a + i * M * K + m[None, :, None] * K + k[None, None, :])
    y = tl.load(b + i * K * N + k[None, :, None] * N + n[None, None, :])
    tl.store(c + i * M * N + m[None, :, None] * N + n[None, None, :], tl.dot(x, y, out_dtype=OUT))


DOT_TYPES = {"fp32": tl.float32, "fp16": tl.float16, "bf16": tl.bfloat16, "i8": tl.int8}


def _dot_cases() -> dict[str, tuple[Any, dict[str, str], dict[str, Any]]]:
    cases: dict[str, tuple[Any, dict[str, str], dict[str, Any]]] = {}
    flags = {"TRANS_A": False, "TRANS_B": False, "ACC": False}
    for name, out in [
        ("fp32", "fp32"),
        ("fp16", "fp32"),
        ("bf16", "fp32"),
        ("fp16", "fp16"),
        ("i8", "i32"),
    ]:
        for m, n, k in [(16, 16, 16), (64, 32, 64), (1, 16, 16)]:
            sig = {"a": f"*{name}", "b": f"*{name}", "c": f"*{out}"}
            sig.update({x: "constexpr" for x in ("M", "N", "K", "OUT", *flags)})
            consts = {
                "M": m,
                "N": n,
                "K": k,
                "OUT": DOT_TYPES.get(out, tl.int32),
                **flags,
            }
            cases[f"dot_{name}_{out}_{m}x{n}x{k}"] = (dot_kernel, sig, consts)
    cases["dot_fp16_trans_acc"] = (
        dot_kernel,
        {
            "a": "*fp16",
            "b": "*fp16",
            "c": "*fp32",
            **{x: "constexpr" for x in ("M", "N", "K", "OUT", *flags)},
        },
        {
            "M": 32,
            "N": 32,
            "K": 32,
            "OUT": tl.float32,
            "TRANS_A": True,
            "TRANS_B": True,
            "ACC": True,
        },
    )
    cases["dot_loop_fp16"] = (
        dot_loop_kernel,
        {
            "a": "*fp16",
            "b": "*fp16",
            "c": "*fp32",
            "M": "i32",
            "N": "i32",
            "K": "i32",
            "BM": "constexpr",
            "BN": "constexpr",
            "BK": "constexpr",
        },
        {"BM": 64, "BN": 64, "BK": 32},
    )
    cases["dot3d_fp32"] = (
        dot3d_kernel,
        {
            "a": "*fp32",
            "b": "*fp32",
            "c": "*fp32",
            "B": "constexpr",
            "M": "constexpr",
            "N": "constexpr",
            "K": "constexpr",
            "OUT": "constexpr",
        },
        {"B": 2, "M": 16, "N": 16, "K": 16, "OUT": tl.float32},
    )
    cases["dot3d_fp16_fp16"] = (
        dot3d_kernel,
        {"a": "*fp16", "b": "*fp16", "c": "*fp16"}
        | {x: "constexpr" for x in ("B", "M", "N", "K", "OUT")},
        {"B": 2, "M": 32, "N": 32, "K": 64, "OUT": tl.float16},
    )
    return cases


def _tutorial_cases() -> dict[str, tuple[Any, dict[str, str], dict[str, Any]]]:
    """The fused-softmax and layer-norm tutorial kernels (tests/test_tutorials.py)."""
    from tests.tutorial_kernels import (
        _attn_fwd,
        _layer_norm_bwd_dwdb,
        _layer_norm_bwd_dx_fused,
        _layer_norm_fwd_fused,
        matmul_kernel,
        softmax_kernel,
    )

    cases: dict[str, tuple[Any, dict[str, str], dict[str, Any]]] = {}
    for name, ty in [("fp32", "*fp32"), ("fp16", "*fp16"), ("bf16", "*bf16")]:
        cases[f"softmax_{name}"] = (
            softmax_kernel,
            {
                "output_ptr": ty,
                "input_ptr": ty,
                "input_row_stride": "i32",
                "output_row_stride": "i32",
                "n_rows": "i32",
                "n_cols": "i32",
                "BLOCK_SIZE": "constexpr",
                "num_stages": "constexpr",
            },
            {"BLOCK_SIZE": 1024, "num_stages": 2},
        )
        cases[f"layer_norm_fwd_{name}"] = (
            _layer_norm_fwd_fused,
            {
                "X": ty,
                "Y": ty,
                "W": ty,
                "B": ty,
                "Mean": "*fp32",
                "Rstd": "*fp32",
                "stride": "i32",
                "N": "i32",
                "eps": "fp32",
                "BLOCK_SIZE": "constexpr",
            },
            {"BLOCK_SIZE": 1024},
        )
        cases[f"layer_norm_bwd_dx_{name}"] = (
            _layer_norm_bwd_dx_fused,
            {
                "DX": ty,
                "DY": ty,
                "DW": ty,
                "DB": ty,
                "X": ty,
                "W": ty,
                "Mean": "*fp32",
                "Rstd": "*fp32",
                "Lock": "*i32",
                "stride": "i32",
                "N": "i32",
                "GROUP_SIZE_M": "constexpr",
                "BLOCK_SIZE_N": "constexpr",
            },
            {"GROUP_SIZE_M": 128, "BLOCK_SIZE_N": 1024},
        )
        cases[f"layer_norm_bwd_dwdb_{name}"] = (
            _layer_norm_bwd_dwdb,
            {
                "DW": ty,
                "DB": ty,
                "FINAL_DW": ty,
                "FINAL_DB": ty,
                "M": "i32",
                "N": "i32",
                "BLOCK_SIZE_M": "constexpr",
                "BLOCK_SIZE_N": "constexpr",
            },
            {"BLOCK_SIZE_M": 32, "BLOCK_SIZE_N": 128},
        )
    cases["matmul_fp16"] = (
        matmul_kernel.fn,
        {
            "a_ptr": "*fp16",
            "b_ptr": "*fp16",
            "c_ptr": "*fp16",
            **{x: "i32" for x in ("M", "N", "K", "stride_am", "stride_ak", "stride_bk")},
            **{x: "i32" for x in ("stride_bn", "stride_cm", "stride_cn")},
            **{x: "constexpr" for x in ("BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K")},
            "GROUP_SIZE_M": "constexpr",
            "ACTIVATION": "constexpr",
        },
        {
            "BLOCK_SIZE_M": 64,
            "BLOCK_SIZE_N": 64,
            "BLOCK_SIZE_K": 64,
            "GROUP_SIZE_M": 4,
            "ACTIVATION": "leaky_relu",
        },
    )
    for causal in (False, True):
        cases[f"attention_fwd_{'causal' if causal else 'full'}"] = (
            _attn_fwd.fn,
            {
                "sm_scale": "fp32",
                "M": "*fp32",
                "Z": "i32",
                "H": "i32",
                **{x: "*fp16" for x in ("desc_q", "desc_k", "desc_v", "desc_o")},
                "N_CTX": "i32",
                **{x: "constexpr" for x in ("HEAD_DIM", "BLOCK_M", "BLOCK_N", "FP8_OUTPUT")},
                **{x: "constexpr" for x in ("STAGE", "warp_specialize", "IS_HOPPER")},
            },
            {
                "HEAD_DIM": 64,
                "BLOCK_M": 128,
                "BLOCK_N": 64,
                "FP8_OUTPUT": False,
                "STAGE": 3 if causal else 1,
                "warp_specialize": False,
                "IS_HOPPER": False,
            },
        )
    return cases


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
    "guarded_sum": (
        guarded_sum_kernel,
        {"x_ptr": "*fp32", "out_ptr": "*fp32", "num_rows": "i32", "BLOCK": "constexpr"},
        {"BLOCK": 256},
    ),
    "nested_return": (
        nested_return_kernel,
        {"cond_ptr": "*i32", "val_ptr": "*i32", "out_ptr": "*i32"},
        {},
    ),
    "returns_in_arms": (
        returns_in_arms_kernel,
        {"x_ptr": "*fp32", "out_ptr": "*fp32", "BLOCK": "constexpr"},
        {"BLOCK": 128},
    ),
    "map_compare": (
        map_compare_kernel,
        {"x_ptr": "*i32", "y_ptr": "*i32", "out_ptr": "*i32", "BLOCK": "constexpr"},
        {"BLOCK": 128},
    ),
    "tensor_through_join": (
        tensor_through_join_kernel,
        {"x_ptr": "*fp32", "out_ptr": "*fp32", "mode_ptr": "*i32", "BLOCK": "constexpr"},
        {"BLOCK": 256},
    ),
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
    **{
        f"atomic_add_{name}": (
            atomic_add_kernel,
            {
                "out": ty,
                "x": ty,
                "n": "i32",
                "BINS": "constexpr",
                "SEM": "constexpr",
                "BLOCK": "constexpr",
            },
            {"BINS": 3, "SEM": "acq_rel", "BLOCK": 256},
        )
        for name, ty in [
            ("i32", "*i32"),
            ("fp32", "*fp32"),
            ("fp16", "*fp16"),
            ("bf16", "*bf16"),
            ("i64", "*i64"),
        ]
    },
    "atomic_add_old": (
        atomic_add_old_kernel,
        {"out": "*i32", "old": "*i32", "n": "i32", "BINS": "constexpr", "BLOCK": "constexpr"},
        {"BINS": 3, "BLOCK": 512},
    ),
    **{
        f"atomic_{op}_{name}": (
            atomic_rmw_kernel,
            {"out": ty, "x": ty, "n": "i32", "OP": "constexpr", "BLOCK": "constexpr"},
            {"OP": op, "BLOCK": 128},
        )
        for op, types in [
            ("max", [("i32", "*i32"), ("fp32", "*fp32"), ("u32", "*u32")]),
            ("min", [("i32", "*i32"), ("fp32", "*fp32"), ("u32", "*u32")]),
            ("and", [("i32", "*i32"), ("i64", "*i64")]),
            ("or", [("i32", "*i32"), ("i64", "*i64")]),
            ("xor", [("i32", "*i32"), ("i64", "*i64")]),
        ]
        for name, ty in types
    },
    **{
        f"atomic_xchg_{name}": (
            atomic_xchg_kernel,
            {"out": ty, "old": ty, "x": ty, "n": "i32", "BLOCK": "constexpr"},
            {"BLOCK": 128},
        )
        for name, ty in [("i32", "*i32"), ("fp32", "*fp32")]
    },
    "lock": (
        lock_kernel,
        {"lock": "*i32", "counter": "*i32", "BLOCK": "constexpr"},
        {"BLOCK": 128},
    ),
    **{
        f"atomic_cas_{name}": (
            atomic_cas_kernel,
            {"out": ty, "old": ty, "n": "i32", "DTYPE": "constexpr", "BLOCK": "constexpr"},
            {"DTYPE": dt, "BLOCK": 32},
        )
        for name, ty, dt in [("i32", "*i32", tl.int32), ("i16", "*i16", tl.int16)]
    },
    "atomic_load_store": (
        atomic_load_store_kernel,
        {"flag": "*i32", "data": "*i32", "out": "*i32", "BLOCK": "constexpr"},
        {"BLOCK": 64},
    ),
    "atomic_poll": (
        atomic_poll_kernel,
        {"flag": "*i32", "out": "*i32", "BLOCK": "constexpr"},
        {"BLOCK": 32},
    ),
    "histogram": (
        histogram_kernel,
        {"x": "*i32", "out": "*i32", "BINS": "constexpr", "BLOCK": "constexpr"},
        {"BINS": 16, "BLOCK": 1024},
    ),
    **_libdevice_cases(),
    **{
        f"print_{name}": (print_kernel, {"x_ptr": ty, "BLOCK": "constexpr"}, {"BLOCK": 128})
        for name, ty in [
            ("i32", "*i32"),
            ("i64", "*i64"),
            ("u8", "*u8"),
            ("fp32", "*fp32"),
            ("fp16", "*fp16"),
        ]
    },
    "assert": (
        assert_kernel,
        {"x_ptr": "*i32", "limit": "i32", "BLOCK": "constexpr"},
        {"BLOCK": 128},
    ),
    **_tutorial_cases(),
    **_dot_cases(),
    **{
        f"atomic_use_result_{name}": (
            atomic_use_result_kernel,
            {"index_ptr": ty, "out_ptr": ty, "SIZE": "constexpr"},
            {"SIZE": 16},
        )
        for name, ty in [("i32", "*i32"), ("fp16", "*fp16")]
    },
    **{
        f"atomic_load_store_{name}": (
            atomic_load_store_small_kernel,
            {"p": ty, "out": ty, "BLOCK": "constexpr"},
            {"BLOCK": 64},
        )
        for name, ty in [("i8", "*i8"), ("u8", "*u8"), ("i16", "*i16")]
    },
}
