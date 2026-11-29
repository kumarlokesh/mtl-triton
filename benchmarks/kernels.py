"""Triton's tutorial kernels against PyTorch MPS and MLX, on the roofline.

    uv run --inexact python benchmarks/kernels.py [--quick] [--out results/kernels.json]

Memory-bound kernels (vector add, fused softmax, layer norm forward) are
reported in GB/s of compulsory traffic (each input read once, each output
written once) and as a percentage of the copy bandwidth measured at the start
of the run. Fused attention forward is reported in TFLOP/s, with the
tutorial's flop count, and as a percentage of the measured matrix peak. Each
kernel's output is checked against PyTorch's once, before it is timed.
"""

from __future__ import annotations

import argparse
import math
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Any

import torch
import triton
from common import (
    TORCH_TYPES,
    copy_bandwidth,
    matrix_peak,
    mlx_time_ms_per_call,
    read_bandwidth,
    time_ms,
    write_result,
)

from tests.kernels import add_kernel
from tests.test_tutorials import attention_forward, layer_norm_forward, softmax

READ_GBPS = float("inf")

try:
    import mlx.core as mx
except ImportError:
    mx = None


def mlx_timer(make: Callable[[], Any]) -> Callable[[], dict[str, float]] | None:
    """MLX's timer, one wait per call. Queued calls with one wait per batch
    (mlx_time_ms) read memory-bound MLX kernels above the machine's read
    bandwidth in this benchmark (softmax at 16,384 x 4,096 fp32: 273 GB/s,
    against 262 GB/s of reads alone; 213-225 GB/s when the same case runs on
    its own), so they are not used here."""
    return None if mx is None else lambda: mlx_time_ms_per_call(make)


def to_mlx(t: torch.Tensor) -> Any:
    dtype = {torch.float16: mx.float16, torch.bfloat16: mx.bfloat16, torch.float32: mx.float32}
    out = mx.array(t.float().cpu().numpy()).astype(dtype[t.dtype])
    mx.eval(out)
    return out


def from_mlx(a: Any) -> torch.Tensor:
    import numpy as np

    return torch.from_numpy(np.array(a.astype(mx.float32)))


def check(name: str, out: torch.Tensor, ref: torch.Tensor, tol: float) -> None:
    err = (out.float().cpu() - ref.float().cpu()).abs().max().item()
    assert err <= tol, f"{name}: max error {err} against PyTorch, more than {tol}"


def run_cases(
    cases: Iterable[dict[str, Any]], unit: str, ceiling: Callable[[str], float]
) -> list[dict[str, Any]]:
    rows = []
    for case in cases:
        row: dict[str, Any] = {k: v for k, v in case.items() if k not in ("timers", "work")}
        for impl, timer in case["timers"].items():
            if timer is None:
                row[impl] = None
                continue
            s = timer()
            rate = case["work"] / (s["median_ms"] * 1e-3) / 1e9
            if unit == "tflops":
                rate /= 1e3
            row[impl] = {**s, unit: rate, "pct_ceiling": 100 * rate / ceiling(case["dtype"])}
            if unit == "gbps" and rate > READ_GBPS:
                # Reads plus writes faster than reads alone: not a real number.
                row[impl]["above_read_bandwidth"] = True
        rows.append(row)
        print(
            f"{row['kernel']} {row['dtype']} {row['shape']}: "
            + "  ".join(
                f"{k} {row[k][unit]:.1f} ({row[k]['pct_ceiling']:.0f}%)"
                for k in case["timers"]
                if row[k] is not None
            ),
            flush=True,
        )
    return rows


def memory_cases(quick: bool) -> Iterator[dict[str, Any]]:
    """One case at a time: each case's tensors are freed before the next is built."""
    g = torch.Generator().manual_seed(0)
    n = 64 << 20
    x = torch.randn(n, generator=g).to("mps")
    y = torch.randn(n, generator=g).to("mps")
    z = torch.empty_like(x)
    add_kernel[(triton.cdiv(n, 1024),)](x, y, z, n, BLOCK_SIZE=1024)
    check("vector add", z, x + y, 0.0)
    yield (
        {
            "kernel": "vector add",
            "dtype": "fp32",
            "shape": [n],
            "work": 3 * 4 * n,
            "timers": {
                "triton": lambda: time_ms(
                    lambda: add_kernel[(triton.cdiv(n, 1024),)](x, y, z, n, BLOCK_SIZE=1024)
                ),
                "torch_mps": lambda: time_ms(lambda: torch.add(x, y, out=z)),
                "mlx": None,
            },
        }
    )
    widths = [1024, 16384] if quick else [1024, 4096, 16384]
    for dtype, tdt in TORCH_TYPES.items():
        for cols in widths:
            # 256 MB in and out in every type: larger than the GPU's caches.
            rows = (256 << 20) // (cols * tdt.itemsize)
            a = torch.randn(rows, cols, generator=g).to(tdt).to("mps")
            w = torch.randn(cols, generator=g).to(tdt).to("mps")
            b = torch.randn(cols, generator=g).to(tdt).to("mps")
            nbytes = 2 * a.numel() * a.element_size()
            tol = 1e-2 if dtype != "fp32" else 1e-5
            check("softmax", softmax(a, "mps"), torch.softmax(a.float(), dim=1), tol)
            ln_ref = torch.nn.functional.layer_norm(a.float(), (cols,), w.float(), b.float(), 1e-5)
            # Layer norm's outputs reach several units, so the check is relative.
            ln = layer_norm_forward(a, w, b, 1e-5, "mps")[0]
            check("layer norm", ln, ln_ref, 8 * tol * max(1.0, ln_ref.abs().max().item()))
            ma, mw, mb = (to_mlx(t) for t in (a, w, b)) if mx is not None else (None,) * 3
            if mx is not None:
                check(
                    "MLX softmax",
                    from_mlx(mx.softmax(ma, axis=-1)),
                    torch.softmax(a.float(), 1),
                    tol,
                )
                mln = from_mlx(mx.fast.layer_norm(ma, mw, mb, 1e-5))
                check("MLX layer norm", mln, ln_ref, 8 * tol * max(1.0, ln_ref.abs().max().item()))
            yield (
                {
                    "kernel": "softmax",
                    "dtype": dtype,
                    "shape": [rows, cols],
                    "work": nbytes,
                    "timers": {
                        "triton": lambda a=a: time_ms(lambda: softmax(a, "mps")),
                        "torch_mps": lambda a=a: time_ms(lambda: torch.softmax(a, dim=1)),
                        "mlx": mlx_timer(lambda ma=ma: mx.softmax(ma, axis=-1)),
                    },
                }
            )
            yield (
                {
                    "kernel": "layer norm forward",
                    "dtype": dtype,
                    "shape": [rows, cols],
                    "work": nbytes,
                    "timers": {
                        "triton": lambda a=a, w=w, b=b: time_ms(
                            lambda: layer_norm_forward(a, w, b, 1e-5, "mps")
                        ),
                        "torch_mps": lambda a=a, w=w, b=b, c=cols: time_ms(
                            lambda: torch.nn.functional.layer_norm(a, (c,), w, b, 1e-5)
                        ),
                        "mlx": mlx_timer(
                            lambda ma=ma, mw=mw, mb=mb: mx.fast.layer_norm(ma, mw, mb, 1e-5)
                        ),
                    },
                }
            )


def attention_cases(quick: bool) -> Iterator[dict[str, Any]]:
    g = torch.Generator().manual_seed(1)
    batch, heads = 4, 8
    for n_ctx in [1024] if quick else [1024, 4096]:
        for head_dim in (64, 128):
            for causal in (False, True):
                q, k, v = (
                    (torch.randn(batch, heads, n_ctx, head_dim, generator=g) * 0.5).half().to("mps")
                    for _ in range(3)
                )
                scale = 1 / math.sqrt(head_dim)
                out = attention_forward(q, k, v, causal, scale)  # autotunes, untimed
                ref = torch.nn.functional.scaled_dot_product_attention(
                    q, k, v, is_causal=causal, scale=scale
                )
                check("attention", out, ref, 2e-2)
                flops = 4 * batch * heads * n_ctx * n_ctx * head_dim * (0.5 if causal else 1)
                mq, mk, mv = (to_mlx(t) for t in (q, k, v)) if mx is not None else (None,) * 3
                mask = "causal" if causal else None
                if mx is not None:
                    mo = mx.fast.scaled_dot_product_attention(mq, mk, mv, scale=scale, mask=mask)
                    check("MLX attention", from_mlx(mo), ref, 2e-2)
                yield (
                    {
                        "kernel": "attention forward" + (" causal" if causal else ""),
                        "dtype": "fp16",
                        "shape": [batch, heads, n_ctx, head_dim],
                        "work": flops,
                        "timers": {
                            "triton": lambda q=q, k=k, v=v, c=causal, s=scale: time_ms(
                                lambda: attention_forward(q, k, v, c, s)
                            ),
                            "torch_mps": lambda q=q, k=k, v=v, c=causal, s=scale: time_ms(
                                lambda: torch.nn.functional.scaled_dot_product_attention(
                                    q, k, v, is_causal=c, scale=s
                                )
                            ),
                            "mlx": mlx_timer(
                                lambda mq=mq, mk=mk, mv=mv, s=scale, m=mask: (
                                    mx.fast.scaled_dot_product_attention(
                                        mq, mk, mv, scale=s, mask=m
                                    )
                                )
                            ),
                        },
                    }
                )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="fewer shapes")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    global READ_GBPS
    copy = copy_bandwidth()
    READ_GBPS = read_bandwidth()
    peaks = {d: matrix_peak(d) for d in TORCH_TYPES}
    print(f"copy bandwidth {copy:.1f} GB/s; matrix peak {peaks}")
    memory = run_cases(memory_cases(args.quick), "gbps", lambda _: copy)
    attention = run_cases(attention_cases(args.quick), "tflops", lambda d: peaks[d])
    write_result(
        args.out,
        "kernels",
        {
            "copy_gbps": copy,
            "read_gbps": READ_GBPS,
            "matrix_peak_tflops": peaks,
            "mlx_timing": "one wait per call (a lower bound on MLX's throughput)",
            "mlx_installed": mx is not None,
            "results": memory + attention,
        },
    )


if __name__ == "__main__":
    main()
