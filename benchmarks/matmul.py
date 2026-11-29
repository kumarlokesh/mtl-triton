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
import importlib.util
from pathlib import Path
from typing import Any

import torch
import triton
from common import TORCH_TYPES, matrix_peak, stats, write_result

from mtl_triton.testing import do_bench
from tests.tutorial_kernels import matmul_kernel


def triton_matmul(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> None:
    M, K = a.shape
    _, N = b.shape

    def grid(META: dict[str, int]) -> tuple[int]:
        return (triton.cdiv(M, META["BLOCK_SIZE_M"]) * triton.cdiv(N, META["BLOCK_SIZE_N"]),)

    matmul_kernel[grid](
        a, b, c, M, N, K, a.stride(0), a.stride(1), b.stride(0), b.stride(1), c.stride(0),
        c.stride(1), ACTIVATION="",
    )  # fmt: skip


MLX_MIN_N = 2048


def mlx_matmul(n: int, dtype: str) -> Any:
    """MLX's matmul, timed with one wait per call (see benchmarks/kernels.py):
    a lower bound on its throughput, close to the truth only for calls of a
    millisecond or more, so smaller sizes are not timed."""
    if n < MLX_MIN_N:
        return None
    try:
        import mlx.core as mx
    except ImportError:
        return None
    mdt = {"fp16": mx.float16, "bf16": mx.bfloat16, "fp32": mx.float32}[dtype]
    a = mx.random.normal((n, n)).astype(mdt)
    b = mx.random.normal((n, n)).astype(mdt)
    mx.eval(a, b)

    return lambda: do_bench(
        lambda: mx.eval(mx.matmul(a, b)), return_mode="all", synchronize=lambda: None
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="fewer sizes")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    sizes = [512, 2048] if args.quick else [256, 512, 1024, 2048, 4096]

    peaks = {d: matrix_peak(d) for d in TORCH_TYPES}
    results = []
    for dtype, tdt in TORCH_TYPES.items():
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

    body = {
        "peak_tflops": peaks,
        "mlx_installed": importlib.util.find_spec("mlx") is not None,
        "mlx_timing": f"one wait per call (a lower bound on MLX's throughput); N >= {MLX_MIN_N}",
    }
    write_result(args.out, "matmul", {**body, "results": results})
    print("peak TFLOP/s:", {k: round(v, 2) for k, v in peaks.items()})


if __name__ == "__main__":
    main()
