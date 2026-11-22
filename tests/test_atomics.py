"""Atomics: each test runs under the interpreter on cpu (host tier) and on mps
(gpu tier), against a CPU reference.

Values are small integers, so float sums are exact whatever order the atomics
run in, and results can be compared exactly.
"""

from __future__ import annotations

import pytest
import torch
import triton
import triton.language as tl

from tests.harness import DEVICES, assert_exact, generator, kernel_on
from tests.kernels import (
    atomic_add_kernel,
    atomic_add_old_kernel,
    atomic_cas_kernel,
    atomic_load_store_kernel,
    atomic_load_store_small_kernel,
    atomic_poll_kernel,
    atomic_rmw_kernel,
    atomic_use_result_kernel,
    atomic_xchg_kernel,
    histogram_kernel,
    lock_kernel,
)

pytestmark = pytest.mark.parametrize("device", DEVICES)


def _sums(x: torch.Tensor, bins: int) -> torch.Tensor:
    return torch.stack([x[i::bins].double().sum() for i in range(bins)]).to(x.dtype)


@pytest.mark.parametrize(
    "dtype", [torch.int32, torch.float32, torch.float16, torch.bfloat16, torch.int64]
)
@pytest.mark.parametrize("sem", ["relaxed", "acq_rel"])
def test_atomic_add(device: str, dtype: torch.dtype, sem: str) -> None:
    if device == "cpu" and dtype == torch.bfloat16:
        pytest.skip("the interpreter has no bf16 atomics (numpy has no bf16)")
    # bf16 holds integers exactly up to 256, so each bin stays below that.
    n, bins = (600, 7) if dtype == torch.bfloat16 else (10_007, 3)
    x = (torch.randint(-3, 4, (n,), generator=generator(n))).to(dtype)
    out = torch.zeros(bins, dtype=dtype, device=device)
    kernel_on(atomic_add_kernel, device)[(triton.cdiv(n, 256),)](
        out, x.to(device), n, BINS=bins, SEM=sem, BLOCK=256
    )
    assert_exact(out, _sums(x, bins))


def test_atomic_add_returns_each_old_value_once(device: str) -> None:
    n, bins = 5000, 3
    out = torch.zeros(bins, dtype=torch.int32, device=device)
    old = torch.empty(n, dtype=torch.int32, device=device)
    kernel_on(atomic_add_old_kernel, device)[(triton.cdiv(n, 512),)](
        out, old, n, BINS=bins, BLOCK=512
    )
    old = old.cpu()
    for b in range(bins):
        seen = old[b::bins].sort().values
        assert torch.equal(seen, torch.arange(len(seen), dtype=torch.int32))


@pytest.mark.parametrize("op", ["max", "min"])
@pytest.mark.parametrize("dtype", [torch.int32, torch.float32, torch.uint32])
def test_atomic_max_min(device: str, op: str, dtype: torch.dtype) -> None:
    if device == "cpu" and dtype == torch.uint32:
        pytest.skip("torch has no uint32 arithmetic for the interpreter")
    n = 4099
    g = generator(3)
    start: float
    if dtype == torch.uint32:
        x = torch.randint(0, 2**31, (n,), generator=g).to(torch.int64) * 2
        x = x.to(torch.uint32)
        start = 0 if op == "max" else 2**32 - 1
        out = torch.full((2,), start, dtype=torch.int64).to(torch.uint32)
    else:
        x = (torch.randn(n, generator=g) * 1000).to(dtype)
        start = -1e9 if op == "max" else 1e9
        out = torch.full((2,), start).to(dtype)
    out = out.to(device)
    kernel_on(atomic_rmw_kernel, device)[(triton.cdiv(n, 128),)](
        out, x.to(device), n, OP=op, BLOCK=128
    )
    xi = x.to(torch.int64) if dtype == torch.uint32 else x
    pick = torch.max if op == "max" else torch.min
    ref = torch.stack([pick(xi[0::2]), pick(xi[1::2])])
    got = out.cpu().to(torch.int64) if dtype == torch.uint32 else out.cpu()
    assert_exact(got, ref)


@pytest.mark.parametrize("op", ["and", "or", "xor"])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_atomic_bitwise(device: str, op: str, dtype: torch.dtype) -> None:
    n = 3001
    bits = 62 if dtype == torch.int64 else 30
    x = torch.randint(0, 2**bits, (n,), generator=generator(4), dtype=torch.int64).to(dtype)
    start = -1 if op == "and" else 0
    out = torch.full((2,), start, dtype=dtype, device=device)
    kernel_on(atomic_rmw_kernel, device)[(triton.cdiv(n, 128),)](
        out, x.to(device), n, OP=op, BLOCK=128
    )
    ref = []
    for half in (x[0::2], x[1::2]):
        acc = start
        for v in half.tolist():
            acc = acc & v if op == "and" else acc | v if op == "or" else acc ^ v
        ref.append(acc)
    assert_exact(out, torch.tensor(ref, dtype=dtype))


@pytest.mark.parametrize("dtype", [torch.int32, torch.float32])
def test_atomic_xchg_keeps_every_value(device: str, dtype: torch.dtype) -> None:
    if device == "cpu" and dtype == torch.float32:
        pytest.skip("the interpreter has no float atomic_xchg")
    # Over all exchanges on one location, the old values returned plus the
    # final value are exactly the initial value plus every value stored.
    n = 2000
    x = torch.arange(1, n + 1).to(dtype)
    out = torch.zeros(4, dtype=dtype, device=device)
    old = torch.empty(n, dtype=dtype, device=device)
    kernel_on(atomic_xchg_kernel, device)[(triton.cdiv(n, 128),)](
        out, old, x.to(device), n, BLOCK=128
    )
    old, out = old.cpu(), out.cpu()
    for i in range(4):
        seen = torch.cat([old[i::4], out[i : i + 1]]).double().sort().values
        expect = torch.cat([torch.zeros(1), x[i::4].double()]).sort().values
        assert torch.equal(seen, expect)


def test_spin_lock_between_running_programs(device: str) -> None:
    lock = torch.zeros(1, dtype=torch.int32, device=device)
    counter = torch.zeros(128, dtype=torch.int32, device=device)
    kernel_on(lock_kernel, device)[(300,)](lock, counter, BLOCK=128, num_warps=4)
    assert_exact(counter, torch.full((128,), 300, dtype=torch.int32))
    assert_exact(lock, torch.zeros(1, dtype=torch.int32))


@pytest.mark.parametrize("dtype", [torch.int32, torch.int16])
def test_atomic_cas_sets_each_element_once(device: str, dtype: torch.dtype) -> None:
    n, programs, block = 30, 64, 32
    out = torch.zeros(block, dtype=dtype, device=device)
    old = torch.zeros(programs * block, dtype=dtype, device=device)
    dt = tl.int32 if dtype == torch.int32 else tl.int16
    kernel_on(atomic_cas_kernel, device)[(programs,)](out, old, n, DTYPE=dt, BLOCK=block)
    out, old = out.cpu()[:n], old.cpu().view(programs, block)[:, :n]
    assert bool((out > 0).all())
    for i in range(n):
        # Exactly one program saw zero, and it is the one whose id is stored.
        winners = (old[:, i] == 0).nonzero().flatten()
        assert winners.tolist() == [int(out[i]) - 1]


def test_atomic_load_store(device: str) -> None:
    flag = torch.zeros(1, dtype=torch.int32, device=device)
    data = torch.zeros(64, dtype=torch.int32, device=device)
    out = torch.zeros(64, dtype=torch.int32, device=device)
    kernel_on(atomic_load_store_kernel, device)[(1,)](flag, data, out, BLOCK=64)
    assert_exact(out, torch.arange(7, 71, dtype=torch.int32))


def test_atomic_poll_returns_once_the_value_is_there(device: str) -> None:
    flag = torch.full((1,), 5, dtype=torch.int32, device=device)
    out = torch.zeros(32, dtype=torch.int32, device=device)
    kernel_on(atomic_poll_kernel, device)[(4,)](flag, out, BLOCK=32)
    assert_exact(out, torch.arange(5, 37, dtype=torch.int32))


def test_histogram(device: str) -> None:
    x = torch.randint(0, 16, (1024,), generator=generator(9), dtype=torch.int32)
    out = torch.zeros(16, dtype=torch.int32, device=device)
    kernel_on(histogram_kernel, device)[(1,)](x.to(device), out, BINS=16, BLOCK=1024)
    assert_exact(out, torch.bincount(x, minlength=16).to(torch.int32))


@pytest.mark.parametrize("size", [4, 16])
@pytest.mark.parametrize("dtype", [torch.int32, torch.float16])
def test_atomic_result_used_in_another_layout(device: str, dtype: torch.dtype, size: int) -> None:
    index = torch.arange(size, device=device).to(dtype)
    out = torch.zeros((size, size), device=device, dtype=dtype)
    kernel_on(atomic_use_result_kernel, device)[(1,)](index, out, SIZE=size)
    assert_exact(out, torch.full((size, size), 5, dtype=dtype))


@pytest.mark.parametrize("dtype", [torch.int8, torch.uint8, torch.int16])
def test_atomic_load_store_of_small_integers(device: str, dtype: torch.dtype) -> None:
    p = torch.zeros(64, dtype=dtype, device=device)
    out = torch.zeros(64, dtype=dtype, device=device)
    kernel_on(atomic_load_store_small_kernel, device)[(1,)](p, out, BLOCK=64)
    expect = (torch.arange(64) * 3).to(dtype)
    assert_exact(out, expect)
    assert_exact(p, expect)
