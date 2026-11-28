"""tl.dot: the SIMD-group-matrix path and the FMA path, against float64 CPU
references; which path a dot takes; and that a matrix-path accumulator stays
in registers through its K loop."""

from __future__ import annotations

import re

import pytest
import torch
import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from mtl_triton.native import native
from tests.harness import DEVICES, assert_close, assert_exact, compile_msl, generator, kernel_on
from tests.kernels import COMPILE_CASES, dot3d_kernel, dot_kernel, dot_loop_kernel

DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
OUT = {torch.float32: tl.float32, torch.float16: tl.float16}


def operands(m: int, n: int, k: int, dtype: torch.dtype, seed: int) -> tuple[torch.Tensor, ...]:
    g = generator(seed)
    a = torch.randn(m, k, generator=g).to(dtype)
    b = torch.randn(k, n, generator=g).to(dtype)
    c = torch.randn(m, n, generator=g)
    return a, b, c


def fp16_accumulation(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor | None) -> torch.Tensor:
    """a @ b (+ c) accumulated in fp16, rounding after every step: a same-dtype
    reference for dots with an fp16 accumulator."""
    acc = torch.zeros(a.shape[0], b.shape[1], dtype=torch.float16) if c is None else c.half()
    for kk in range(a.shape[1]):
        acc = (acc.float() + a[:, kk, None].float() * b[None, kk, :].float()).half()
    return acc


def run_dot(
    device: str,
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    out_dtype: torch.dtype,
    trans: bool = False,
    acc: bool = False,
    num_warps: int = 4,
) -> torch.Tensor:
    m, k = a.shape
    n = b.shape[1]
    # Transposed operands are stored transposed and loaded with tl.trans.
    a_in = a.t().contiguous() if trans else a
    b_in = b.t().contiguous() if trans else b
    out = (
        c.to(out_dtype).to(device).clone()
        if acc
        else torch.empty(m, n, dtype=out_dtype, device=device)
    )
    kernel_on(dot_kernel, device)[(1,)](
        a_in.to(device), b_in.to(device), out, m, n, k, OUT[out_dtype], trans, trans, acc,
        num_warps=num_warps,
    )  # fmt: skip
    return out


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", list(DTYPES))
@pytest.mark.parametrize("shape", [(16, 16, 16), (64, 32, 64), (32, 128, 8), (8, 8, 64)])
@pytest.mark.parametrize("num_warps", [1, 4, 8])
def test_dot(device: str, dtype: str, shape: tuple[int, int, int], num_warps: int) -> None:
    if device == "cpu" and dtype == "bf16":
        pytest.skip("the interpreter has no bf16 dot")
    m, n, k = shape
    a, b, c = operands(m, n, k, DTYPES[dtype], seed=m * n + k)
    out = run_dot(device, a, b, c, torch.float32, num_warps=num_warps)
    assert_close(out, a.double() @ b.double(), a.float() @ b.float())


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", list(DTYPES))
def test_dot_transposed_operands_accumulating(device: str, dtype: str) -> None:
    if device == "cpu" and dtype == "bf16":
        pytest.skip("the interpreter has no bf16 dot")
    a, b, c = operands(32, 64, 32, DTYPES[dtype], seed=7)
    out = run_dot(device, a, b, c, torch.float32, trans=True, acc=True)
    assert_close(out, a.double() @ b.double() + c.double(), a.float() @ b.float() + c)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("acc", [False, True])
def test_dot_fp16_accumulator(device: str, acc: bool) -> None:
    a, b, c = operands(32, 32, 64, torch.float16, seed=11)
    out = run_dot(device, a, b, c, torch.float16, acc=acc)
    ref = a.double() @ b.double() + (c.half().double() if acc else 0)
    assert_close(out, ref, fp16_accumulation(a, b, c if acc else None))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("shape", [(16, 16, 16), (64, 32, 64)])
def test_dot_int8_is_exact(device: str, shape: tuple[int, int, int]) -> None:
    m, n, k = shape
    g = generator(m + n + k)
    a = torch.randint(-128, 128, (m, k), generator=g, dtype=torch.int8)
    b = torch.randint(-128, 128, (k, n), generator=g, dtype=torch.int8)
    out = torch.empty(m, n, dtype=torch.int32, device=device)
    kernel_on(dot_kernel, device)[(1,)](
        a.to(device), b.to(device), out, m, n, k, tl.int32, False, False, False
    )
    assert_exact(out, a.int() @ b.int())


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", ["fp32", "fp16"])
def test_dot_shapes_below_a_fragment(device: str, dtype: str) -> None:
    # M = 1 and N = 4 take the FMA path.
    for m, n, k in [(1, 16, 16), (16, 4, 16)]:
        a, b, c = operands(m, n, k, DTYPES[dtype], seed=m + 2 * n)
        out = run_dot(device, a, b, c, torch.float32)
        assert_close(out, a.double() @ b.double(), a.float() @ b.float())


@pytest.mark.parametrize("device", DEVICES)
def test_batched_dot(device: str) -> None:
    g = generator(3)
    a, b = torch.randn(2, 16, 16, generator=g), torch.randn(2, 16, 16, generator=g)
    out = torch.empty(2, 16, 16, device=device)
    kernel_on(dot3d_kernel, device)[(1,)](
        a.to(device), b.to(device), out, 2, 16, 16, 16, tl.float32
    )
    assert_close(out, a.double() @ b.double(), a @ b)


@pytest.mark.parametrize("device", DEVICES)
def test_fma_path_fp16_accumulator_rounds_once(device: str) -> None:
    # A batched dot takes the FMA path. Its fp16 accumulator is computed in fp32
    # and rounded once, so a long K stays as accurate as one rounding: rounding
    # after every step misses this bound (Triton's test_dot3d found it).
    g = generator(5)
    a = torch.randn(2, 32, 64, generator=g).half()
    b = torch.randn(2, 64, 32, generator=g).half()
    out = torch.empty(2, 32, 32, dtype=torch.float16, device=device)
    kernel_on(dot3d_kernel, device)[(1,)](
        a.to(device), b.to(device), out, 2, 32, 32, 64, tl.float16
    )
    assert_close(out, a.double() @ b.double(), (a.float() @ b.float()).half())


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", list(DTYPES))
@pytest.mark.parametrize("shape", [(64, 64, 64), (333, 257, 129)])
def test_dot_in_a_k_loop_with_tails(device: str, dtype: str, shape: tuple[int, int, int]) -> None:
    if device == "cpu" and dtype == "bf16":
        pytest.skip("the interpreter has no bf16 dot")
    m, n, k = shape
    a, b, _ = operands(m, n, k, DTYPES[dtype], seed=k)
    out = torch.empty(m, n, device=device)
    grid = (triton.cdiv(m, 64), triton.cdiv(n, 64))
    kernel_on(dot_loop_kernel, device)[grid](a.to(device), b.to(device), out, m, n, k, 64, 64, 32)
    assert_close(out, a.double() @ b.double(), a.float() @ b.float())


# Which path a dot takes (host tier) -----------------------------------------


def dot_msl(case: str) -> str:
    kernel, signature, constexprs = COMPILE_CASES[case]
    return compile_msl(kernel, signature, constexprs)


@pytest.mark.parametrize(
    ("case", "matrix"),
    [
        ("dot_fp32_fp32_16x16x16", True),
        ("dot_fp16_fp32_64x32x64", True),
        ("dot_bf16_fp32_16x16x16", True),
        ("dot_fp16_fp16_16x16x16", True),
        ("dot_fp16_trans_acc", True),
        ("dot_i8_i32_16x16x16", False),
        ("dot_fp32_fp32_1x16x16", False),
        ("dot3d_fp32", False),
        ("dot3d_fp16_fp16", False),
    ],
)
def test_dots_that_fit_use_simdgroup_matrices(case: str, matrix: bool) -> None:
    msl = dot_msl(case)
    assert ("simdgroup_multiply_accumulate" in msl) == matrix


def test_matrix_path_accumulator_stays_in_registers_through_the_k_loop() -> None:
    kernel, signature, constexprs = COMPILE_CASES["dot_loop_fp16"]
    src = ASTSource(fn=kernel, signature=signature, constexprs=constexprs)
    compiled = triton.compile(src, target=GPUTarget("metal", "apple9", 32))
    result = native().rewrite_dots(compiled.asm["ttgir"])
    assert result["ok"], result["error"]
    assert result["matrix_dots"] == 1
    ttgir = result["ttgir"]
    loop = ttgir[ttgir.index("scf.for") : ttgir.index("scf.yield")]
    # The loop carries the accumulator in the fragment layout ...
    assert re.search(r"iter_args\(%\w+ = %\w+\) -> \(tensor<64x64xf32, #linear\d*>", loop)
    # ... and converts nothing to or from it inside.
    assert not any("convert_layout" in line and "xf32" in line for line in loop.splitlines()), loop
