"""Measures, on this Mac's GPU, the features mtl-triton enables per GPU family.

bf16 and 64-bit atomic max/min are enabled only on GPU families where they
have been measured (Apple9 so far). Run this on another family and file its
JSON output, so they can be enabled there:

    uv run --inexact python scripts/probe_family.py > probe.json

What it measures:
- bf16: native `bfloat` add, sub, mul, div and fma against float computation
  rounded once (round to nearest even), on 2^20 random pairs over all
  exponents. Results differ only where float subnormals are flushed if
  `bf16_matches` is true.
- atomic_ulong max and min (non-returning) on device memory: whether they
  compile, and whether 4,096 threads leave the right maximum and minimum.
- Which other 64-bit atomics compile (`atomic<long>`, `atomic_ulong` add,
  exchange, compare-exchange), and whether threadgroup `atomic<float>` does.
"""

from __future__ import annotations

import json
import platform
import sys

import torch

HEADER = "#include <metal_stdlib>\nusing namespace metal;\n"


def compiles(body: str) -> bool:
    src = (
        HEADER
        + "kernel void k(device ulong* p [[buffer(0)]], uint t [[thread_position_in_grid]]) {"
        + body
        + "}"
    )
    try:
        torch.mps.compile_shader(src)
        return True
    except Exception:
        return False


def round_to_bf16(x: torch.Tensor) -> torch.Tensor:
    """float32 to bf16 bits, round to nearest even (NaN kept as NaN)."""
    bits = x.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16
    nan = torch.isnan(x)
    return torch.where(nan, torch.full_like(rounded, 0x7FC0), rounded).to(torch.int32)


def probe_bf16() -> dict[str, object]:
    src = (
        HEADER
        + """
kernel void ops(device const bfloat* a [[buffer(0)]], device const bfloat* b [[buffer(1)]],
                device const bfloat* c [[buffer(2)]], device bfloat* out [[buffer(3)]],
                uint i [[thread_position_in_grid]]) {
  uint n = 1u << 20;
  out[i] = a[i] + b[i];
  out[n + i] = a[i] - b[i];
  out[2 * n + i] = a[i] * b[i];
  out[3 * n + i] = a[i] / b[i];
  out[4 * n + i] = bfloat(fma(float(a[i]), float(b[i]), float(c[i])));
}"""
    )
    lib = torch.mps.compile_shader(src)
    n = 1 << 20
    g = torch.Generator().manual_seed(0)

    def operand() -> torch.Tensor:
        mant = torch.randint(0, 1 << 7, (n,), generator=g)
        exp = torch.randint(1, 255, (n,), generator=g)
        sign = torch.randint(0, 2, (n,), generator=g)
        return ((sign << 15) | (exp << 7) | mant).to(torch.int16).view(torch.bfloat16)

    a, b, c = operand(), operand(), operand()
    out = torch.empty(5 * n, dtype=torch.bfloat16, device="mps")
    lib.ops(a.to("mps"), b.to("mps"), c.to("mps"), out, threads=(n, 1, 1), group_size=(256, 1, 1))
    got = out.cpu().view(torch.int16).to(torch.int32) & 0xFFFF
    fa, fb, fc = a.float(), b.float(), c.float()
    refs = [fa + fb, fa - fb, fa * fb, fa / fb, (fa.double() * fb.double() + fc.double()).float()]
    tiny = torch.finfo(torch.float32).tiny
    mismatches = {}
    names = ("add", "sub", "mul", "div", "fma")
    parts = [got[i * n : (i + 1) * n] for i in range(len(names))]
    for name, ref, part in zip(names, refs, parts, strict=True):
        expect = round_to_bf16(ref)
        both_nan = torch.isnan(ref) & ((part & 0x7F80) == 0x7F80) & ((part & 0x7F) != 0)
        # results at or below the smallest normal: the GPU flushes subnormals,
        # including an exact fma result that would round up to the smallest normal
        flushed = (ref.abs() <= tiny) | (fa.abs() < tiny) | (fb.abs() < tiny)
        bad = (part != expect) & ~both_nan & ~flushed
        mismatches[name] = int(bad.sum())
    return {
        "bf16_mismatches_outside_subnormals": mismatches,
        "bf16_matches": all(v == 0 for v in mismatches.values()),
    }


def probe_ulong_max_min() -> dict[str, object]:
    src = (
        HEADER
        + """
kernel void mm(device atomic_ulong* out [[buffer(0)]], device const ulong* x [[buffer(1)]],
               uint i [[thread_position_in_grid]]) {
  atomic_max_explicit(out, x[i], memory_order_relaxed);
  atomic_min_explicit(out + 1, x[i], memory_order_relaxed);
}"""
    )
    try:
        lib = torch.mps.compile_shader(src)
    except Exception:
        return {"ulong_max_min_compiles": False, "ulong_max_min_correct": False}
    n = 4096
    x = torch.randint(0, 2**62, (n,), generator=torch.Generator().manual_seed(1)) * 3
    out = torch.tensor([0, -1], dtype=torch.int64, device="mps")
    lib.mm(out, x.to("mps"), threads=(n, 1, 1), group_size=(256, 1, 1))
    got = [v & (2**64 - 1) for v in out.cpu().tolist()]
    xs = [v & (2**64 - 1) for v in x.tolist()]
    return {"ulong_max_min_compiles": True, "ulong_max_min_correct": got == [max(xs), min(xs)]}


def main() -> None:
    if not torch.backends.mps.is_available():
        sys.exit("probe_family: no Metal device")
    sys.path.insert(0, "src")
    from mtl_triton.native import device_info

    info = device_info()
    result: dict[str, object] = {
        "device": info["name"],
        "family": info["family"],
        "macos": platform.mac_ver()[0],
        "torch": torch.__version__,
        **probe_bf16(),
        **probe_ulong_max_min(),
        "compiles": {
            "atomic_long_fetch_add": compiles(
                "atomic_fetch_add_explicit((device atomic<long>*)p, 1l, memory_order_relaxed);"
            ),
            "atomic_ulong_fetch_add": compiles(
                "atomic_fetch_add_explicit((device atomic_ulong*)p, 1ul, memory_order_relaxed);"
            ),
            "atomic_ulong_exchange": compiles(
                "atomic_exchange_explicit((device atomic_ulong*)p, 1ul, memory_order_relaxed);"
            ),
            "atomic_ulong_compare_exchange": compiles(
                "ulong e = 0; atomic_compare_exchange_weak_explicit((device atomic_ulong*)p, &e, "
                "1ul, memory_order_relaxed, memory_order_relaxed);"
            ),
            "threadgroup_atomic_float": compiles(
                "threadgroup atomic<float> f; "
                "atomic_fetch_add_explicit(&f, 1.0f, memory_order_relaxed); "
                "p[t] = ulong(atomic_load_explicit(&f, memory_order_relaxed));"
            ),
        },
    }
    json.dump(result, sys.stdout, indent=1)
    print()


if __name__ == "__main__":
    main()
