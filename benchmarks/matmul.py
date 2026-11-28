"""Matmul throughput: Triton's matmul tutorial kernel (autotuned, as the
tutorial runs it on GPUs other than CUDA ones) against torch.matmul on MPS and
MLX's matmul, as a percentage of the GPU's measured peak.

    uv run --inexact python benchmarks/matmul.py [--quick] [--out results/matmul.json]

Every implementation is timed with mtl_triton.testing.do_bench in the same
run: medians, p10 and p90 of samples of back-to-back calls, inputs warm in the
GPU's caches. The peak is measured at the start of each run: SIMD-group-matrix
multiply-accumulate on registers only, per input type. MLX is measured when it
is installed (`uv add --group bench mlx`).
"""

from __future__ import annotations

import argparse
import datetime
import json
import sys
from pathlib import Path
from typing import Any

import torch
import triton

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from env_report import report  # noqa: E402

from mtl_triton.testing import do_bench  # noqa: E402
from tests.tutorial_kernels import matmul_kernel  # noqa: E402

DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
PEAK_PROBE = """#include <metal_stdlib>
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
METAL_TYPES = {"fp16": "half", "bf16": "bfloat", "fp32": "float"}


def stats(times: list[float]) -> dict[str, float]:
    ordered = sorted(times)

    def q(p: float) -> float:
        return ordered[min(len(ordered) - 1, int(p * len(ordered)))]

    return {"median_ms": q(0.5), "p10_ms": q(0.1), "p90_ms": q(0.9), "samples": len(times)}


def measure_peak(dtype: str) -> float:
    """TFLOP/s of SIMD-group-matrix multiply-accumulate with `dtype` inputs and
    float accumulators, with no memory traffic."""
    iters, groups = 4096, 16 * 256
    lib = torch.mps.compile_shader(PEAK_PROBE.format(t=METAL_TYPES[dtype], iters=iters))
    out = torch.zeros(groups * 256, device="mps")
    times = do_bench(
        lambda: lib.peak(out, threads=(groups * 256, 1, 1), group_size=(256, 1, 1)),
        return_mode="all",
    )
    flops = groups * 256 * iters * 8 * 32  # 1,024 flops per 8x8x8 MMA, per 32 threads
    return float(flops / (stats(times)["median_ms"] * 1e-3) / 1e12)


def triton_matmul(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> None:
    M, K = a.shape
    _, N = b.shape

    def grid(META: dict[str, int]) -> tuple[int]:
        return (triton.cdiv(M, META["BLOCK_SIZE_M"]) * triton.cdiv(N, META["BLOCK_SIZE_N"]),)

    matmul_kernel[grid](
        a, b, c, M, N, K, a.stride(0), a.stride(1), b.stride(0), b.stride(1), c.stride(0),
        c.stride(1), ACTIVATION="",
    )  # fmt: skip


def mlx_matmul(n: int, dtype: str) -> Any:
    try:
        import mlx.core as mx
    except ImportError:
        return None
    mdt = {"fp16": mx.float16, "bf16": mx.bfloat16, "fp32": mx.float32}[dtype]
    a = mx.random.normal((n, n)).astype(mdt)
    b = mx.random.normal((n, n)).astype(mdt)
    mx.eval(a, b)

    def run() -> None:
        mx.async_eval(mx.matmul(a, b))

    # MLX runs on its own queue. Each call is queued without waiting, like the
    # other implementations' launches, and a batch ends by waiting for MLX's
    # queue rather than PyTorch's.
    return lambda: do_bench(run, return_mode="all", synchronize=mx.synchronize)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="fewer sizes")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    sizes = [512, 2048] if args.quick else [256, 512, 1024, 2048, 4096]

    peaks = {d: measure_peak(d) for d in DTYPES}
    results = []
    for dtype, tdt in DTYPES.items():
        for n in sizes:
            g = torch.Generator().manual_seed(n)
            a = torch.randn(n, n, generator=g).to(tdt).to("mps")
            b = torch.randn(n, n, generator=g).to(tdt).to("mps")
            c = torch.empty(n, n, dtype=torch.float16, device="mps")
            flops = 2 * n**3
            row: dict[str, Any] = {"dtype": dtype, "M": n, "N": n, "K": n}
            triton_matmul(a, b, c)  # autotunes once per shape, outside the timing
            config = matmul_kernel.best_config
            row["triton_config"] = {**config.kwargs, "num_warps": config.num_warps}
            timers: dict[str, Any] = {
                "triton": lambda a=a, b=b, c=c: do_bench(
                    lambda: triton_matmul(a, b, c), return_mode="all"
                ),
                "torch_mps": lambda a=a, b=b: do_bench(
                    lambda: torch.matmul(a, b), return_mode="all"
                ),
                "mlx": mlx_matmul(n, dtype),
            }
            for name, timer in timers.items():
                if timer is None:
                    row[name] = None
                    continue
                s = stats(timer())
                tflops = flops / (s["median_ms"] * 1e-3) / 1e12
                row[name] = {**s, "tflops": tflops, "pct_peak": 100 * tflops / peaks[dtype]}
            results.append(row)
            line = f"{dtype} {n:>5}: " + "  ".join(
                f"{k} {row[k]['tflops']:.2f} TFLOP/s ({row[k]['pct_peak']:.0f}%)"
                for k in timers
                if row[k] is not None
            )
            print(line, flush=True)

    doc = {
        "benchmark": "matmul",
        "date": datetime.date.today().isoformat(),
        "method": "mtl_triton.testing.do_bench: batches of back-to-back calls of at least "
        "5 ms, wall clock, median of the samples, warm cache",
        "peak_tflops": peaks,
        "mlx_installed": results[0]["mlx"] is not None,
        "environment": report(),
        "results": results,
    }
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(doc, indent=1) + "\n")
    print("peak TFLOP/s:", {k: round(v, 2) for k, v in peaks.items()})


if __name__ == "__main__":
    main()
