"""Timing kernels on Apple GPUs.

`do_bench` has the signature of `triton.testing.do_bench`, and is what the
driver's `get_benchmarker` returns, so Triton's autotuner uses it.

Triton's own `do_bench` times each call with PyTorch's MPS events. On MPS those
measure command-buffer completion latency (about 0.13 ms per call) rather than
GPU time, and for back-to-back short kernels some event pairs cannot be read
at all. This one times batches of back-to-back calls with the wall clock
instead: each sample is one batch, long enough (5 ms) that the latency of the
synchronisation around it is a small part of the time, divided by the number
of calls in it.

A sample is the GPU time per call, unless the GPU finishes a call faster than
the CPU launches the next (about 8 us per launch through
torch.mps.compile_shader); a time near that floor measures launch overhead.
Inputs are not flushed from the GPU's caches between calls.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from typing import Any

SAMPLE_MS = 5.0
MIN_SAMPLES = 10
MAX_BATCH = 1 << 20


def _mps_synchronize() -> None:
    import torch

    torch.mps.synchronize()


def do_bench(
    fn: Callable[[], Any],
    warmup: float = 25,
    rep: float = 100,
    grad_to_none: Sequence[Any] | None = None,
    quantiles: Sequence[float] | None = None,
    return_mode: str = "mean",
    *,
    clock: Callable[[], float] = time.perf_counter,
    synchronize: Callable[[], None] = _mps_synchronize,
) -> Any:
    """Runtime of `fn` in milliseconds, summarised as `triton.testing.do_bench`
    summarises (`return_mode` "mean", "median", "min", "max" or "all", or the
    given `quantiles`). `warmup` and `rep` are milliseconds of warm-up and of
    measurement; at least MIN_SAMPLES samples are taken."""
    from triton.testing import _summarize_statistics

    assert return_mode in ("min", "max", "mean", "median", "all")

    def call() -> None:
        if grad_to_none is not None:
            for x in grad_to_none:
                x.grad = None
        fn()

    def timed_batch(n: int) -> float:
        synchronize()
        start = clock()
        for _ in range(n):
            call()
        synchronize()
        return (clock() - start) * 1e3

    call()
    synchronize()
    # Calls per sample: doubled until a batch takes SAMPLE_MS, so that the
    # synchronisation around a sample is a small part of it. (An estimate
    # from a few calls would include that latency, and size short kernels'
    # batches too small.)
    batch = 1
    while timed_batch(batch) < SAMPLE_MS and batch < MAX_BATCH:
        batch *= 2

    warm_until = clock() + warmup / 1e3
    while True:
        timed_batch(batch)
        if clock() >= warm_until:
            break

    samples: list[float] = []
    started = clock()
    while len(samples) < MIN_SAMPLES or (clock() - started) * 1e3 < rep:
        samples.append(timed_batch(batch) / batch)
    return _summarize_statistics(samples, quantiles, return_mode)
