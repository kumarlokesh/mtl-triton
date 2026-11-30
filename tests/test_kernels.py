"""Kernel tests: each runs under the interpreter on cpu (host tier) and on mps
(gpu tier), against a CPU reference."""

from __future__ import annotations

import pytest
import torch
import triton

from tests.harness import DEVICES, assert_close, assert_exact, generator, kernel_on
from tests.kernels import (
    add_kernel,
    float_ops_kernel,
    grid_kernel,
    guarded_sum_kernel,
    int_ops_kernel,
    map_compare_kernel,
    max_kernel,
    nested_return_kernel,
    range_sum_kernel,
    returns_in_arms_kernel,
    scalars_kernel,
    scale_kernel,
    tensor_through_join_kernel,
    transpose_kernel,
)

pytestmark = pytest.mark.parametrize("device", DEVICES)


@pytest.mark.parametrize("n", [0, 1, 127, 128, 1024, 98432, 1_000_003])
def test_vector_add(device: str, n: int) -> None:
    g = generator(n)
    x, y = torch.rand(n, generator=g), torch.rand(n, generator=g)
    out = torch.empty(n, device=device)
    kernel_on(add_kernel, device)[(triton.cdiv(n, 1024),)](
        x.to(device), y.to(device), out, n, BLOCK_SIZE=1024
    )
    assert_exact(out, x + y)


@pytest.mark.parametrize("offset", [0, 1, 2, 4])  # 0, 4, 8 and 16 bytes
def test_tensors_with_storage_offsets(device: str, offset: int) -> None:
    n = 5000
    g = generator(offset)
    xs, ys = torch.rand(n + offset, generator=g), torch.rand(n + offset, generator=g)
    out = torch.zeros(n + offset, device=device)
    x, y, o = xs.to(device)[offset:], ys.to(device)[offset:], out[offset:]
    kernel_on(add_kernel, device)[(triton.cdiv(n, 1024),)](x, y, o, n, BLOCK_SIZE=1024)
    assert_exact(out[offset:], xs[offset:] + ys[offset:])
    assert_exact(out[:offset], torch.zeros(offset))  # nothing written before the view


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_float_arithmetic(device: str, dtype: torch.dtype) -> None:
    n = 3000
    g = generator(1)
    # y + 2 stays in [1, 3], so no output is ill-conditioned: with a*b+c
    # contracted to an FMA (Triton's default), results differ from the
    # reference by rounding only.
    x = (torch.rand(n, generator=g) * 4 - 2).to(dtype)
    y = (torch.rand(n, generator=g) * 2 - 1).to(dtype)

    def reference(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        a = (x * y - x) / (y + 2.0)
        b = torch.where(x > y, a, -a)
        return torch.maximum(b, x - y)

    out = torch.empty(n, dtype=dtype, device=device)
    kernel_on(float_ops_kernel, device)[(triton.cdiv(n, 1024),)](
        x.to(device), y.to(device), out, n, BLOCK=1024
    )
    assert_close(out, reference(x.float(), y.float()), reference(x, y))


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64, torch.int16, torch.int8])
def test_integer_arithmetic(device: str, dtype: torch.dtype) -> None:
    n = 3000
    info = torch.iinfo(dtype)
    g = generator(2)
    x = torch.randint(info.min, info.max, (n,), generator=g, dtype=dtype)
    y = torch.randint(info.min, info.max, (n,), generator=g, dtype=dtype)
    x[:4] = torch.tensor([7, info.max, info.min, 0], dtype=dtype)

    a = x * y + x - y  # torch integer arithmetic wraps, like Triton's
    b = (a ^ (x << 3)) & ~(y >> 2)
    expected = torch.minimum(b, x) + torch.maximum(b, y)

    out = torch.empty(n, dtype=dtype, device=device)
    cmp = torch.empty(n, dtype=torch.bool, device=device)
    kernel_on(int_ops_kernel, device)[(triton.cdiv(n, 1024),)](
        x.to(device), y.to(device), out, cmp, n, BLOCK=1024
    )
    assert_exact(out, expected)
    assert_exact(cmp, (x < y) | (x == 7))


@pytest.mark.parametrize(
    "grid",
    [
        (1, 1, 1),
        (37, 1, 1),
        (5, 7, 3),
        # Past CUDA's 65,535 limit in y; too slow for the interpreter.
        pytest.param((1, 70_000, 1), id="y70000", marks=pytest.mark.gpu),
    ],
)
def test_grid_program_ids(device: str, grid: tuple[int, int, int]) -> None:
    if device == "cpu" and grid[1] > 1000:
        pytest.skip("the gpu-tier run covers it")
    total = grid[0] * grid[1] * grid[2]
    out = torch.full((total,), -1, dtype=torch.int32, device=device)
    kernel_on(grid_kernel, device)[grid](out)
    assert_exact(out, torch.arange(total, dtype=torch.int32))


def test_scalar_arguments(device: str) -> None:
    ints = torch.zeros(4, dtype=torch.int64, device=device)
    floats = torch.zeros(2, dtype=torch.float32, device=device)
    # -5: i32; 3_000_000_000: u32 (passed as the same-width signed bits);
    # 2**40: i64; True: i1.
    kernel_on(scalars_kernel, device)[(1,)](
        ints, floats, -5, 3_000_000_000, 2**40, 0.375, True, 1.5
    )
    assert_exact(ints, torch.tensor([-5, 3_000_000_000, 2**40, 1]))
    assert_exact(floats, torch.tensor([0.375, 1.5]))


def test_integer_one_is_specialised(device: str) -> None:
    # Triton specialises an integer argument equal to 1 as a constant; the
    # launcher must still bind the remaining arguments in order.
    x = torch.arange(1, dtype=torch.float32)
    out = torch.zeros(1, device=device)
    kernel_on(scale_kernel, device)[(1,)](x.to(device), out, 1, SCALE=3.0, BLOCK=256)
    assert_exact(out, x * 3.0)


@pytest.mark.parametrize("scale", [2.0, -0.5])
def test_constexpr_specialisation(device: str, scale: float) -> None:
    n = 1000
    x = torch.rand(n, generator=generator(3))
    out = torch.empty(n, device=device)
    kernel_on(scale_kernel, device)[(triton.cdiv(n, 256),)](
        x.to(device), out, n, SCALE=scale, BLOCK=256
    )
    assert_exact(out, x * scale)


@pytest.mark.parametrize("dtype", [torch.int8, torch.int32, torch.float16, torch.float32])
@pytest.mark.parametrize("shape", [(32, 64), (64, 16), (8, 8)])
def test_transpose(device: str, dtype: torch.dtype, shape: tuple[int, int]) -> None:
    m, n = shape
    x = torch.randint(-100, 100, (m, n), generator=generator(4)).to(dtype)
    out = torch.empty((n, m), dtype=dtype, device=device)
    kernel_on(transpose_kernel, device)[(1,)](x.to(device), out, M=m, N=n)
    assert_exact(out, x.t())


@pytest.mark.parametrize("dtype", [torch.int64, torch.bfloat16, torch.int8, torch.float32])
def test_max_reduction(device: str, dtype: torch.dtype) -> None:
    # int64 and bfloat16 values cross lanes as bits: MSL shuffles neither type.
    if device == "cpu":
        pytest.skip(
            "tl.max calls a @triton.jit combine function, which the interpreter "
            "runs only when TRITON_INTERPRET=1 is set before Triton is imported"
        )
    x = torch.randint(-100, 100, (1024,), generator=generator(5)).to(dtype)
    if dtype == torch.int64:
        x = x * (1 << 40) + 12345
    out = torch.empty(1, dtype=dtype, device=device)
    kernel_on(max_kernel, device)[(1,)](x.to(device), out, BLOCK=1024)
    assert_exact(out, x.max().reshape(1))


@pytest.mark.parametrize(
    "lo, hi, step",
    [(0, 100, 7), (22, 18, -1), (15, -16, -3), (2**35, 2**35 + 20, 1), (2**35, 2**35 + 20, 3)],
)
def test_loop_bounds(device: str, lo: int, hi: int, step: int) -> None:
    # Bounds beyond 32 bits make a 64-bit loop counter.
    out = torch.zeros(1, dtype=torch.int64, device=device)
    kernel_on(range_sum_kernel, device)[(1,)](out, lo, hi, STEP=step)
    assert out.item() == sum(range(lo, hi, step))


@pytest.mark.parametrize("num_rows", [0, 1, 5, 8])
def test_early_return_before_a_reduction(device: str, num_rows: int) -> None:
    if device == "cpu":
        pytest.skip(
            "tl.sum calls a @triton.jit combine function, which the interpreter "
            "runs only when TRITON_INTERPRET=1 is set before Triton is imported"
        )
    x = torch.randn(8 * 256, generator=generator(1))
    out = torch.full((8,), -1.0, device=device)
    kernel_on(guarded_sum_kernel, device)[(8,)](x.to(device), out, num_rows, BLOCK=256)
    ref32, ref_low = torch.full((8,), -1.0), torch.full((8,), -1.0)
    ref32[:num_rows] = x.view(8, 256)[:num_rows].double().sum(dim=1).float()
    ref_low[:num_rows] = x.view(8, 256)[:num_rows].sum(dim=1)
    assert_close(out, ref32, ref_low)


def test_nested_returns(device: str) -> None:
    combos = [(a, b, c) for a in (1, 0) for b in (1, 0) for c in (1, 0)]
    cond = torch.tensor(combos, dtype=torch.int32).flatten()
    vals = torch.tensor([1, 2, 3], dtype=torch.int32)
    out = torch.full((8,), -1, dtype=torch.int32, device=device)
    kernel_on(nested_return_kernel, device)[(8,)](cond.to(device), vals.to(device), out)
    expected = [(1 if b else -1) if a else (2 if c else 3) for a, b, c in combos]
    assert_exact(out, torch.tensor(expected, dtype=torch.int32))


def test_returns_in_both_arms(device: str) -> None:
    if device == "cpu":
        pytest.skip(
            "tl.sum calls a @triton.jit combine function, which the interpreter "
            "runs only when TRITON_INTERPRET=1 is set before Triton is imported"
        )
    x = torch.randn(12, 128, generator=generator(2))
    out = torch.empty(12, device=device)
    kernel_on(returns_in_arms_kernel, device)[(12,)](x.to(device), out, BLOCK=128)

    def ref(r: int, wide: bool) -> torch.Tensor:
        row = x[r].double() if wide else x[r]
        return (row.sum() if r % 2 == 0 else row.max() if r % 3 == 0 else row.min()).float()

    ref32 = torch.stack([ref(r, True) for r in range(12)])
    assert_close(out, ref32, torch.stack([ref(r, False) for r in range(12)]))


@pytest.mark.parametrize("mode", [0, 1, 2])
def test_tensor_reaches_the_join_from_two_paths(device: str, mode: int) -> None:
    x = torch.randn(256, generator=generator(3))
    out = torch.full((256,), 7.0, device=device)
    mode_t = torch.tensor([mode], dtype=torch.int32, device=device)
    kernel_on(tensor_through_join_kernel, device)[(1,)](x.to(device), out, mode_t, BLOCK=256)
    ref = {0: x + 1, 1: x * 2, 2: torch.full((256,), 7.0)}[mode]
    assert_exact(out, ref)


def test_returns_in_a_mapped_function(device: str) -> None:
    if device == "cpu":
        pytest.skip("the interpreter cannot run tl.map_elementwise (its builder has no new_block)")
    g = generator(4)
    x = torch.randint(-3, 3, (128,), generator=g, dtype=torch.int32)
    y = torch.randint(-3, 3, (128,), generator=g, dtype=torch.int32)
    out = torch.empty(128, dtype=torch.int32, device=device)
    kernel_on(map_compare_kernel, device)[(1,)](x.to(device), y.to(device), out, BLOCK=128)
    assert_exact(out, (x > y).int() - (x < y).int())
