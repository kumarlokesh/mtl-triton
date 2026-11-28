"""The benchmarker (mtl_triton.testing.do_bench) on a fake clock: the
synchronisation latency's share of a sample, sample count and summaries (host
tier)."""

from __future__ import annotations

import pytest

from mtl_triton.testing import MIN_SAMPLES, SAMPLE_MS, do_bench


class FakeGPU:
    """Each call of `fn` takes `ms`; a synchronisation adds `sync_ms`."""

    def __init__(self, ms: float, sync_ms: float = 0.13) -> None:
        self.now = 0.0
        self.ms = ms
        self.sync_ms = sync_ms
        self.calls = 0

    def clock(self) -> float:
        return self.now

    def fn(self) -> None:
        self.calls += 1
        self.now += self.ms / 1e3

    def synchronize(self) -> None:
        self.now += self.sync_ms / 1e3


def bench(gpu: FakeGPU, **kwargs: object) -> object:
    return do_bench(gpu.fn, clock=gpu.clock, synchronize=gpu.synchronize, **kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize("ms", [0.005, 0.2, 3.0, 40.0])
def test_samples_are_the_time_per_call_within_the_sync_latency(ms: float) -> None:
    gpu = FakeGPU(ms)
    times = bench(gpu, return_mode="all")
    assert isinstance(times, list) and len(times) >= MIN_SAMPLES
    # One synchronisation per sample, and a sample is at least SAMPLE_MS
    # unless a single call is longer: its latency is under 3% of the time.
    for t in times:
        assert ms <= t <= ms * (1 + gpu.sync_ms / max(SAMPLE_MS, ms)) + 1e-9
    assert max(times) <= ms * 1.03


def test_rep_bounds_the_measurement_time() -> None:
    gpu = FakeGPU(0.01, sync_ms=0)
    times = bench(gpu, rep=50, return_mode="all")
    assert isinstance(times, list)
    assert len(times) == pytest.approx(50 / SAMPLE_MS, abs=2)


def test_summaries_match_triton_do_bench() -> None:
    gpu = FakeGPU(1.0, sync_ms=0)
    assert bench(gpu) == pytest.approx(1.0)
    assert bench(gpu, return_mode="median") == pytest.approx(1.0)
    assert bench(gpu, quantiles=[0.2, 0.5, 0.8]) == pytest.approx([1.0, 1.0, 1.0])


def test_grad_to_none_clears_gradients_before_each_call() -> None:
    class T:
        grad: object = 1

    t = T()
    seen = []

    gpu = FakeGPU(1.0, sync_ms=0)

    def fn() -> None:
        seen.append(t.grad)
        gpu.fn()

    do_bench(fn, grad_to_none=[t], clock=gpu.clock, synchronize=gpu.synchronize)
    assert seen and all(g is None for g in seen)
