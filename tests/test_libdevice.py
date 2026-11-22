"""libdevice and math functions on the GPU (gpu tier), against CPU references.

The interpreter has no Metal libdevice module, so these tests run on mps only;
the compile tier compiles their kernels (tests/kernels.py).

Accuracy is measured in ulps of the float32 result, against float64 (scipy).
Where a function crosses zero (lgamma, the Bessel functions), relative error
is meaningless near the zeros, so their bound is on |error| / max(1, |ref|).
The bounds are the measured maxima on Apple9, rounded up; the user
documentation publishes the same numbers.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import pytest
import scipy.special as sp
import torch
import triton
import triton.language as tl
from triton.language import core
from triton.language.extra import libdevice

from mtl_triton.compiler import NotImplementedYetError
from tests.kernels import libdevice_binary_kernel, libdevice_unary_kernel

pytestmark = pytest.mark.gpu

TINY = float(np.finfo(np.float32).tiny)
BIG = float(np.finfo(np.float32).max)


def run(fn: str, *args: np.ndarray, out_dtype: torch.dtype | None = None) -> np.ndarray:
    xs = [torch.from_numpy(np.ascontiguousarray(a)).to("mps") for a in args]
    out = torch.empty(xs[-1].shape, dtype=out_dtype or xs[-1].dtype, device="mps")
    n = out.numel()
    kernel = libdevice_unary_kernel if len(xs) == 1 else libdevice_binary_kernel
    kernel[(triton.cdiv(n, 1024),)](*xs, out, n, FN=fn, BLOCK=1024)
    return out.cpu().numpy()


def ulps(got: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Error in ulps of the float32 result; the GPU's flush of subnormal
    results and float32 overflow are not errors."""
    ref = np.where(np.abs(ref) > BIG * (1 + 2**-25), np.sign(ref) * np.inf, ref)
    g = got.astype(np.float64)
    ok = (np.isnan(g) & np.isnan(ref)) | (g == ref) | ((np.abs(ref) < TINY) & (g == 0))
    ulp = np.exp2(np.floor(np.log2(np.maximum(np.abs(ref), TINY))) - 23)
    with np.errstate(invalid="ignore"):
        err = np.abs(g - ref) / ulp
    err = np.where(ok, 0.0, err)
    return np.where(np.isnan(err), np.inf, err)


rng = np.random.default_rng(2026)


def wide(n: int, lo: float, hi: float, positive: bool = False) -> np.ndarray:
    """Values spread over binary exponents lo..hi, with no subnormals."""
    v = rng.standard_normal(n) * np.exp2(rng.uniform(lo, hi, n))
    v = np.abs(v) if positive else v
    return np.where(np.abs(v) < TINY, 1.0, v).astype(np.float32)


def uniform(n: int, lo: float, hi: float) -> np.ndarray:
    return rng.uniform(lo, hi, n).astype(np.float32)


N = 1 << 16

# function: (inputs, float64 reference, bound in ulps)
ULP_CASES: dict[str, tuple[Callable[[], list[np.ndarray]], Callable[..., np.ndarray], float]] = {
    "erf": (lambda: [np.concatenate([wide(N, -20, 4), uniform(N, -6, 6)])], sp.erf, 4),
    "erfc": (lambda: [np.concatenate([wide(N, -20, 4), uniform(N, -2, 10)])], sp.erfc, 8),
    "erfcx": (lambda: [np.concatenate([wide(N, -20, 20), uniform(N, -9, 30)])], sp.erfcx, 6),
    "erfinv": (
        lambda: [
            np.concatenate(
                [
                    uniform(N, -1, 1),
                    (1 - np.exp2(-rng.uniform(1, 24, N))).astype(np.float32),
                    wide(N, -30, -2),
                ]
            )
        ],
        sp.erfinv,
        8,
    ),
    "erfcinv": (
        lambda: [
            np.concatenate([uniform(N, 0, 2), np.exp2(-rng.uniform(1, 125, N)).astype(np.float32)])
        ],
        sp.erfcinv,
        8,
    ),
    "normcdf": (lambda: [np.concatenate([uniform(N, -13, 8), wide(N, -20, 3)])], sp.ndtr, 16),
    "normcdfinv": (
        lambda: [
            np.concatenate([uniform(N, 0, 1), np.exp2(-rng.uniform(1, 125, N)).astype(np.float32)])
        ],
        sp.ndtri,
        8,
    ),
    "expm1": (lambda: [np.concatenate([wide(N, -30, 6), uniform(N, -100, 88)])], np.expm1, 6),
    "log1p": (lambda: [np.concatenate([wide(N, -30, 30, True), uniform(N, -1, 1)])], np.log1p, 6),
    "cbrt": (lambda: [wide(N, -120, 120)], np.cbrt, 2),
    "tgamma": (
        lambda: [np.concatenate([uniform(N, -30, 35), wide(N, -20, 5, True)])],
        sp.gamma,
        24,
    ),
    "cyl_bessel_i0": (lambda: [uniform(N, -90, 90)], sp.i0, 12),
    "cyl_bessel_i1": (lambda: [uniform(N, -90, 90)], sp.i1, 12),
}

# function: (inputs, float64 reference, bound on |error| / max(1, |ref|))
ABS_CASES: dict[str, tuple[Callable[[], list[np.ndarray]], Callable[..., np.ndarray], float]] = {
    "lgamma": (
        lambda: [np.concatenate([uniform(N, -20, 40), wide(N, -20, 20, True)])],
        sp.gammaln,
        4e-6,
    ),
    "j0": (lambda: [np.concatenate([uniform(N, -30, 30), wide(N, -20, 10)])], sp.j0, 3e-7),
    "j1": (lambda: [np.concatenate([uniform(N, -30, 30), wide(N, -20, 10)])], sp.j1, 3e-7),
    "y0": (lambda: [np.concatenate([uniform(N, 0, 30), wide(N, -20, 10, True)])], sp.y0, 1e-6),
    "y1": (lambda: [np.concatenate([uniform(N, 0, 30), wide(N, -20, 10, True)])], sp.y1, 1e-6),
}


@pytest.mark.parametrize("fn", sorted(ULP_CASES))
def test_math_prelude_accuracy_in_ulps(fn: str) -> None:
    make, reference, bound = ULP_CASES[fn]
    args = make()
    got = run(fn, *args)
    err = ulps(got, reference(*[a.astype(np.float64) for a in args]))
    worst = int(np.argmax(err))
    assert err[worst] <= bound, (
        f"{fn}: {err[worst]:.2f} ulps at x={[a[worst] for a in args]} (bound {bound})"
    )


@pytest.mark.parametrize("fn", sorted(ABS_CASES))
def test_math_prelude_accuracy_absolute(fn: str) -> None:
    make, reference, bound = ABS_CASES[fn]
    args = make()
    got = run(fn, *args).astype(np.float64)
    ref = reference(*[a.astype(np.float64) for a in args])
    finite = np.isfinite(ref) & (np.abs(ref) < BIG)
    assert np.array_equal(np.isnan(got[~finite]), np.isnan(ref[~finite]))
    err = np.abs(got - ref)[finite] / np.maximum(1.0, np.abs(ref[finite]))
    worst = int(np.argmax(err))
    assert err[worst] <= bound, f"{fn}: {err[worst]:.3g} (bound {bound})"


def test_two_argument_functions() -> None:
    x, y = wide(N, -60, 60), wide(N, -60, 60)
    assert ulps(run("hypot", x, y), np.hypot(x.astype(np.float64), y)).max() <= 2
    x, y = wide(N, -20, 20), wide(N, -20, 20)
    ref = np.array([math.remainder(a, b) for a, b in zip(x.tolist(), y.tolist(), strict=True)])
    assert ulps(run("remainder", x, y), ref).max() == 0


INF, NAN = float("inf"), float("nan")
SPECIAL = {
    "erf": [(INF, 1.0), (-INF, -1.0), (0.0, 0.0), (NAN, NAN)],
    "erfc": [(INF, 0.0), (-INF, 2.0), (0.0, 1.0), (NAN, NAN)],
    "erfcx": [(INF, 0.0), (-INF, INF), (0.0, 1.0)],
    "erfinv": [(1.0, INF), (-1.0, -INF), (0.0, 0.0), (1.5, NAN), (NAN, NAN)],
    "erfcinv": [(0.0, INF), (2.0, -INF), (1.0, 0.0), (-0.5, NAN)],
    "normcdfinv": [(0.0, -INF), (1.0, INF), (0.5, 0.0)],
    "expm1": [(INF, INF), (-INF, -1.0), (0.0, 0.0), (NAN, NAN)],
    "log1p": [(INF, INF), (-1.0, -INF), (-2.0, NAN), (0.0, 0.0)],
    "cbrt": [(INF, INF), (-INF, -INF), (-8.0, -2.0), (0.0, 0.0), (NAN, NAN)],
    "lgamma": [(0.0, INF), (-3.0, INF), (1.0, 0.0), (2.0, 0.0), (INF, INF), (-INF, INF)],
    "tgamma": [(0.0, INF), (-1.0, NAN), (1.0, 1.0), (5.0, 24.0), (INF, INF), (40.0, INF)],
    "j0": [(0.0, 1.0), (INF, 0.0)],
    "j1": [(0.0, 0.0), (INF, 0.0)],
    "y0": [(0.0, -INF), (-1.0, NAN), (INF, 0.0)],
    "y1": [(0.0, -INF), (-1.0, NAN)],
    "cyl_bessel_i0": [(0.0, 1.0), (INF, INF), (-INF, INF)],
    "cyl_bessel_i1": [(0.0, 0.0), (INF, INF), (-INF, -INF)],
    "logb": [(0.0, -INF), (INF, INF), (8.0, 3.0), (-0.25, -2.0)],
}


@pytest.mark.parametrize("fn", sorted(SPECIAL))
def test_special_values(fn: str) -> None:
    xs, expected = zip(*SPECIAL[fn], strict=True)
    got = run(fn, np.array(xs, dtype=np.float32))
    for x, g, e in zip(xs, got.tolist(), expected, strict=True):
        assert (math.isnan(g) and math.isnan(e)) or g == e, f"{fn}({x}) = {g}, expected {e}"


def test_two_argument_special_values() -> None:
    x = np.array([INF, NAN, 3.0], dtype=np.float32)
    y = np.array([NAN, INF, 0.0], dtype=np.float32)
    assert run("hypot", x, y)[:2].tolist() == [INF, INF]  # an infinity wins over NaN
    assert math.isnan(run("remainder", x, y)[2])


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("fn", ["erf", "exp", "lgamma", "cbrt", "sin"])
def test_half_precision_rounds_the_float_result_once(fn: str, dtype: torch.dtype) -> None:
    x32 = uniform(4096, -4, 4)
    x = torch.from_numpy(x32).to(dtype)
    out = torch.empty_like(x, device="mps")
    libdevice_unary_kernel[(4,)](x.to("mps"), out, 4096, FN=fn, BLOCK=1024)
    expect = torch.from_numpy(run(fn, x.float().numpy())).to(dtype)
    assert torch.equal(out.cpu(), expect)


def test_integer_functions() -> None:
    a = rng.integers(-(2**31), 2**31, 4096).astype(np.int32)
    b = rng.integers(-(2**31), 2**31, 4096).astype(np.int32)
    a[:4] = [0, 1, -1, 2**31 - 1]
    ua, ub = a.view(np.uint32).astype(np.uint64), b.view(np.uint32).astype(np.uint64)
    i32 = torch.int32

    def bits(v: int) -> int:
        return v & 0xFFFFFFFF

    assert run("clz", a, out_dtype=i32).tolist() == [32 - bits(int(v)).bit_length() for v in a]
    assert run("popc", a, out_dtype=i32).tolist() == [bin(bits(int(v))).count("1") for v in a]
    assert run("ffs", a, out_dtype=i32).tolist() == [
        (bits(int(v)) & -bits(int(v))).bit_length() for v in a
    ]
    assert run("brev", a).view(np.uint32).tolist() == [
        int(f"{bits(int(v)):032b}"[::-1], 2) for v in a
    ]
    assert run("mulhi", a, b).tolist() == [
        (int(x) * int(y)) >> 32 for x, y in zip(a, b, strict=True)
    ]
    got = run("mulhi", a.view(np.uint32), b.view(np.uint32)).astype(np.uint64)
    assert got.tolist() == ((ua * ub) >> np.uint64(32)).tolist()
    assert run("hadd", a, b).tolist() == [(int(x) + int(y)) >> 1 for x, y in zip(a, b, strict=True)]
    assert run("rhadd", a, b).tolist() == [
        (int(x) + int(y) + 1) >> 1 for x, y in zip(a, b, strict=True)
    ]


def test_integer_functions_on_int64() -> None:
    a = rng.integers(-(2**63), 2**63, 2048, dtype=np.int64)
    b = rng.integers(-(2**63), 2**63, 2048, dtype=np.int64)
    a[:3] = [0, 1, -1]
    mask = (1 << 64) - 1
    assert run("clz", a, out_dtype=torch.int32).tolist() == [
        64 - (int(v) & mask).bit_length() for v in a
    ]
    assert run("popc", a, out_dtype=torch.int32).tolist() == [
        bin(int(v) & mask).count("1") for v in a
    ]
    assert run("mulhi", a, b).tolist() == [
        (int(x) * int(y)) >> 64 for x, y in zip(a, b, strict=True)
    ]


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_umulhi(dtype: torch.dtype) -> None:
    @triton.jit
    def umulhi_kernel(x, y, out, BLOCK: tl.constexpr):
        offs = tl.arange(0, BLOCK)
        tl.store(out + offs, tl.umulhi(tl.load(x + offs), tl.load(y + offs)))

    bits = 32 if dtype == torch.int32 else 64
    info = np.iinfo(np.int32 if bits == 32 else np.int64)
    a = rng.integers(info.min, info.max, 1024, dtype=np.int64 if bits == 64 else np.int32)
    b = rng.integers(info.min, info.max, 1024, dtype=np.int64 if bits == 64 else np.int32)
    out = torch.empty(1024, dtype=dtype, device="mps")
    umulhi_kernel[(1,)](
        torch.from_numpy(a).to("mps"), torch.from_numpy(b).to("mps"), out, BLOCK=1024
    )
    mask = (1 << bits) - 1
    expect = [((int(x) & mask) * (int(y) & mask)) >> bits for x, y in zip(a, b, strict=True)]
    got = [int(v) & mask for v in out.cpu().tolist()]
    assert got == expect


def test_float_to_int_rounding_modes() -> None:
    x = np.array([2.5, -2.5, 3.5, -0.5, 1.7, -1.7, 0.0], dtype=np.float32)
    i32 = torch.int32
    assert run("float2int_rn", x, out_dtype=i32).tolist() == [2, -2, 4, 0, 2, -2, 0]
    assert run("float2int_rz", x, out_dtype=i32).tolist() == [2, -2, 3, 0, 1, -1, 0]
    assert run("float2int_rd", x, out_dtype=i32).tolist() == [2, -3, 3, -1, 1, -2, 0]
    assert run("float2int_ru", x, out_dtype=i32).tolist() == [3, -2, 4, 0, 2, -1, 0]
    assert run("llrint", x, out_dtype=torch.int64).tolist() == [2, -2, 4, 0, 2, -2, 0]


def test_math_erf() -> None:
    @triton.jit
    def erf_kernel(x, out, BLOCK: tl.constexpr):
        offs = tl.arange(0, BLOCK)
        tl.store(out + offs, tl.math.erf(tl.load(x + offs)))

    x = uniform(1024, -5, 5)
    out = torch.empty(1024, device="mps")
    erf_kernel[(1,)](torch.from_numpy(x).to("mps"), out, BLOCK=1024)
    assert ulps(out.cpu().numpy(), sp.erf(x.astype(np.float64))).max() <= 4


def test_functions_metal_lacks_are_not_defined() -> None:
    for name in ("byte_perm", "add_rz", "double2float_rn", "isfinited"):
        assert not hasattr(libdevice, name) or libdevice.__name__ != "mtl_triton.libdevice"
    from mtl_triton import libdevice as metal_libdevice

    for name in ("byte_perm", "add_rz", "double2float_rn", "isfinited", "rcp64h"):
        assert not hasattr(metal_libdevice, name)
    with pytest.raises(Exception, match="byte_perm"):
        run("byte_perm", np.zeros(4, dtype=np.int32), np.zeros(4, dtype=np.int32))


@core.extern
def _nv_expf(x, _semantic=None):
    return core.extern_elementwise(
        "",
        "",
        [x],
        {(core.dtype("fp32"),): ("__nv_expf", core.dtype("fp32"))},
        is_pure=True,
        _semantic=_semantic,
    )


def test_other_extern_functions_fail_with_a_named_error() -> None:
    @triton.jit
    def extern_kernel(x, out):
        tl.store(out, _nv_expf(tl.load(x)))

    x = torch.zeros(1, device="mps")
    with pytest.raises(NotImplementedYetError, match="__nv_expf"):
        extern_kernel[(1,)](x, x)
