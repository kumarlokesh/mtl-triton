"""The machine's measured ceilings: memory bandwidth and compute peaks, the
roofline every other benchmark is reported against.

    uv run --inexact python benchmarks/roofline.py [--out results/roofline.json]

Copy bandwidth (bytes read plus written by an MSL float4 copy of 256 MB) is
the memory ceiling, not the specification: it is what a kernel can reach. A
Triton copy kernel and torch's copy are measured next to it, to show that
Triton reaches it too.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import triton
import triton.language as tl
from common import CEILING_KERNELS, TORCH_TYPES, copy_bandwidth, matrix_peak, time_ms, write_result
from env_report import report

# Apple's published memory bandwidth, by chip.
SPEC_GBPS = {"Apple M4 Pro": 273.0}
BYTES = 256 << 20


@triton.jit
def copy_kernel(x, y, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    tl.store(y + offs, tl.load(x + offs, mask=mask), mask=mask)


def gbps(nbytes: int, ms: float) -> float:
    return nbytes / (ms * 1e-3) / 1e9


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    lib = torch.mps.compile_shader(CEILING_KERNELS)
    n = BYTES // 4
    x = torch.randn(n, device="mps")
    y = torch.empty_like(x)
    partial = torch.empty(16 * 1024 * 64, device="mps")

    def read() -> None:
        lib.read4(x, partial, n // 4, threads=(partial.numel(), 1, 1), group_size=(256, 1, 1))

    copy = copy_bandwidth(BYTES)
    triton_copy = {}
    for block in (1024, 4096):
        for warps in (4, 8):
            ms = time_ms(
                lambda b=block, w=warps: copy_kernel[(triton.cdiv(n, b),)](
                    x, y, n, BLOCK=b, num_warps=w
                )
            )
            triton_copy[f"BLOCK={block},num_warps={warps}"] = gbps(2 * BYTES, ms["median_ms"])
    assert torch.equal(x, y)

    threads = 16 * 1024 * 64
    out = torch.empty(threads, device="mps")
    fma_ms = time_ms(lambda: lib.fma_peak(out, threads=(threads, 1, 1), group_size=(256, 1, 1)))
    chip = report()["chip"]
    ceilings = {
        "copy_gbps": copy,
        "read_gbps": gbps(BYTES, time_ms(read)["median_ms"]),
        "torch_copy_gbps": gbps(2 * BYTES, time_ms(lambda: y.copy_(x))["median_ms"]),
        "triton_copy_gbps": triton_copy,
        "spec_gbps": SPEC_GBPS.get(chip),
        "matrix_peak_tflops": {d: matrix_peak(d) for d in TORCH_TYPES},
        # 4 chains x 4 lanes x 2,048 iterations x 2 flops per thread.
        "fma_peak_tflops_fp32": threads * 2048 * 16 * 2 / (fma_ms["median_ms"] * 1e-3) / 1e12,
    }
    peak = max(ceilings["matrix_peak_tflops"].values())
    ceilings["ridge_flop_per_byte"] = peak * 1e12 / (copy * 1e9)
    for k, v in ceilings.items():
        print(f"{k}: {v}")
    write_result(args.out, "roofline", {"bytes": BYTES, "ceilings": ceilings})


if __name__ == "__main__":
    main()
