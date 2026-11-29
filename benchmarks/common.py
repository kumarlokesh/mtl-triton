"""What the benchmarks share: the timer's statistics, the machine's measured
ceilings, and how a result file is written."""

from __future__ import annotations

import datetime
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from env_report import report  # noqa: E402

from mtl_triton.testing import do_bench  # noqa: E402

METHOD = (
    "mtl_triton.testing.do_bench: batches of back-to-back calls of at least 5 ms, wall clock, "
    "median of the samples, warm cache"
)
METAL_TYPES = {"fp16": "half", "bf16": "bfloat", "fp32": "float"}
TORCH_TYPES = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}

MATRIX_PEAK_PROBE = """#include <metal_stdlib>
using namespace metal;
kernel void peak(device float* out [[buffer(0)]], uint tid [[thread_position_in_grid]]) {{
  simdgroup_matrix<{t}, 8, 8> a = simdgroup_matrix<{t}, 8, 8>({t}(0.001f * (tid & 7)));
  simdgroup_matrix<{t}, 8, 8> b = simdgroup_matrix<{t}, 8, 8>({t}(1.0f));
  simdgroup_float8x8 c[8];
  for (int i = 0; i < 8; ++i) c[i] = simdgroup_float8x8(0.0f);
  for (int it = 0; it < {iters}; ++it)
    for (int i = 0; i < 8; ++i) simdgroup_multiply_accumulate(c[i], a, b, c[i]);
  float s = 0;
  for (int i = 0; i < 8; ++i) s += c[i].thread_elements()[0];
  out[tid] = s;
}}"""

# Memory kernels: a float4 copy (each element read once and written once), a
# float4 sum (read only), and independent fma chains on float4 (no memory).
CEILING_KERNELS = """#include <metal_stdlib>
using namespace metal;
kernel void copy4(device const float4* x [[buffer(0)]], device float4* y [[buffer(1)]],
                  uint i [[thread_position_in_grid]]) { y[i] = x[i]; }
kernel void read4(device const float4* x [[buffer(0)]], device float* y [[buffer(1)]],
                  constant uint& n [[buffer(2)]], uint i [[thread_position_in_grid]],
                  uint g [[threads_per_grid]]) {
  float4 s = 0;
  for (uint j = i; j < n; j += g) s += x[j];
  if (s.x == 12345.0f) y[i] = s.y + s.z + s.w;  // keeps the loads; never true for the input
}
kernel void fma_peak(device float* out [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
  float4 a = float4(tid) * 1e-7f, b = a + 1.0f, c = a + 2.0f, d = a + 3.0f;
  float4 m = float4(0.999f), k = float4(1e-4f);
  for (int i = 0; i < 2048; ++i) {
    a = fma(a, m, k); b = fma(b, m, k); c = fma(c, m, k); d = fma(d, m, k);
  }
  out[tid] = dot(a + b + c + d, float4(1.0f));
}
"""


def stats(times: list[float]) -> dict[str, float]:
    ordered = sorted(times)

    def q(p: float) -> float:
        return ordered[min(len(ordered) - 1, int(p * len(ordered)))]

    return {"median_ms": q(0.5), "p10_ms": q(0.1), "p90_ms": q(0.9), "samples": len(times)}


def time_ms(fn: Callable[[], object], **kwargs: Any) -> dict[str, float]:
    return stats(do_bench(fn, return_mode="all", **kwargs))


def mlx_samples(make: Callable[[], Any]) -> list[float]:
    """Times `make()`, which builds an MLX computation, as the other
    implementations are timed: each call is queued without waiting, and a batch
    ends when all of its results are computed. The results are kept until then:
    ending a batch with mx.synchronize() after dropping them measured softmax
    above the machine's read bandwidth."""
    import mlx.core as mx

    pending: list[Any] = []

    def call() -> None:
        out = make()
        mx.async_eval(out)
        pending.append(out)

    def wait() -> None:
        mx.eval(pending)
        pending.clear()

    return list(do_bench(call, return_mode="all", synchronize=wait))


def mlx_time_ms(make: Callable[[], Any]) -> dict[str, float]:
    return stats(mlx_samples(make))


def mlx_time_ms_per_call(make: Callable[[], Any]) -> dict[str, float]:
    """Times `make()` waiting for each result before the next call: slower
    than the truth by one wait per call, so a lower bound on MLX's throughput.
    For calls of a millisecond or more, where the wait is a few percent."""
    import mlx.core as mx

    return time_ms(lambda: mx.eval(make()), synchronize=lambda: None)


def matrix_peak(dtype: str) -> float:
    """TFLOP/s of SIMD-group-matrix multiply-accumulate with `dtype` inputs and
    float accumulators, with no memory traffic."""
    iters, groups = 4096, 16 * 256
    lib = torch.mps.compile_shader(MATRIX_PEAK_PROBE.format(t=METAL_TYPES[dtype], iters=iters))
    out = torch.zeros(groups * 256, device="mps")
    ms = time_ms(lambda: lib.peak(out, threads=(groups * 256, 1, 1), group_size=(256, 1, 1)))
    flops = groups * 256 * iters * 8 * 32  # 1,024 flops per 8x8x8 MMA, per 32 threads
    return float(flops / (ms["median_ms"] * 1e-3) / 1e12)


def read_bandwidth(nbytes: int = 256 << 20) -> float:
    """GB/s of an MSL float4 sum of `nbytes`: the most a kernel can read."""
    lib = torch.mps.compile_shader(CEILING_KERNELS)
    n4 = nbytes // 16
    x = torch.randn(4 * n4, device="mps")
    part = torch.empty(16 * 1024 * 64, device="mps")
    threads, group = (part.numel(), 1, 1), (256, 1, 1)
    ms = time_ms(lambda: lib.read4(x, part, n4, threads=threads, group_size=group))
    return nbytes / (ms["median_ms"] * 1e-3) / 1e9


def copy_bandwidth(nbytes: int = 256 << 20) -> float:
    """GB/s of an MSL float4 copy of `nbytes`: bytes read plus bytes written."""
    lib = torch.mps.compile_shader(CEILING_KERNELS)
    n = nbytes // 4
    x = torch.randn(n, device="mps")
    y = torch.empty_like(x)
    ms = time_ms(lambda: lib.copy4(x, y, threads=(n // 4, 1, 1), group_size=(256, 1, 1)))
    return 2 * nbytes / (ms["median_ms"] * 1e-3) / 1e9


def write_result(path: Path | None, benchmark: str, body: dict[str, Any]) -> dict[str, Any]:
    doc = {
        "benchmark": benchmark,
        "date": datetime.date.today().isoformat(),
        "method": METHOD,
        **body,
        "environment": report(),
    }
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(doc, indent=1) + "\n")
        print(f"wrote {path}")
    return doc
