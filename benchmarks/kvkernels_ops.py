"""kvkernels' ops on the GPU: which run, and how fast, against PyTorch MPS and MLX.

    uv run --inexact python benchmarks/kvkernels_ops.py [--quick] [--out results/kvkernels.json]

Each op's status comes from running it: it runs (its output checked against
kvkernels' CPU reference), or fails with the backend's error, or is out of
scope. The ops are entered below their CUDA-device check as
tests/test_kvkernels.py describes.

All three timed ops are memory-bound. Each case is reported in GB/s of
compulsory traffic (what the op must read and write at least once) and as a
percentage of the copy bandwidth measured at the start of the run. For decode
attention that traffic counts the shared prefix once; the dense baselines read
it once per request, as an engine without shared-prefix attention does.
"""

from __future__ import annotations

import argparse
import math
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import torch
from common import copy_bandwidth, mlx_time_ms_per_call, read_bandwidth, time_ms, write_result
from kvkernels import __version__ as kvkernels_version
from kvkernels.layouts import LAYOUTS, CacheSpec, make_cache, planes
from kvkernels.ops import gather_kv_blocks, merge_states
from kvkernels.reference.attention import attention_ref32, attention_ref_low
from kvkernels.tolerance import check_close

from mtl_triton.compiler import NotImplementedYetError
from tests.test_kvkernels import (
    batch_case,
    cascade,
    chains_batch,
    device_plan,
    gather,
    host_plan,
    make_case,
    new_plan,
    query_tokens_case,
    scatter,
)

DEVICE = torch.device("mps")
READ_GBPS = float("inf")

try:
    import mlx.core as mx
except ImportError:
    mx = None

# The predicate merge_states' device check reads has no other use.
merge_states._interpreting = lambda: True  # type: ignore[attr-defined]

BELOW = "below its CUDA-device check"
OUT_OF_SCOPE = [
    (
        "fp8 KV cache (cascade, gather of fp8 views)",
        "non-goal",
        "fp8 types; MPS has no fp8 tensors",
    ),
    ("CUDA graph capture of planning and attention", "cuda-only", "no MPS equivalent"),
    ("PlaneSet rows in pinned host memory", "cuda-only", "no MPS equivalent"),
]


def status_rows() -> list[dict[str, str]]:
    """Each op, run once on a small case and checked."""
    rows: list[dict[str, str]] = []

    def probe(op: str, entry: str, run: Callable[[], None]) -> None:
        try:
            run()
            rows.append({"op": op, "status": "runs", "entry": entry, "reason": ""})
        except NotImplementedYetError as e:
            rows.append({"op": op, "status": "unsupported", "entry": entry, "reason": str(e)})
        print(f"{op}: {rows[-1]['status']} {rows[-1]['reason']}", flush=True)

    def public_check() -> None:
        x = torch.zeros(4, 8, device=DEVICE)
        try:
            gather_kv_blocks([x], torch.zeros(1, dtype=torch.int32, device=DEVICE), [x[:1]])
        except ValueError as e:
            assert "CUDA device" in str(e)
            return
        raise AssertionError("kvkernels' public ops now accept mps tensors")

    public_check()

    def copy(gathering: bool) -> Callable[[], None]:
        def run() -> None:
            spec = CacheSpec(2, 32, 16, 8, 128, torch.float16)
            lay = LAYOUTS["vllm_LBNHC"]
            (plane,) = planes(lay, spec, make_cache(lay, spec, DEVICE)[1])
            plane.copy_(torch.randn(tuple(plane.shape)).half())
            ids = torch.tensor([5, 1, 30, 1], dtype=torch.int32, device=DEVICE)
            rows_ = torch.randn((4, *plane.shape[1:])).half().to(DEVICE)
            if gathering:
                gather([plane], ids, [rows_])
                assert torch.equal(rows_.cpu(), plane.cpu()[ids.long().cpu()])
            else:
                distinct = ids[:3]
                scatter([rows_[:3]], distinct, [plane])
                assert torch.equal(plane.cpu()[distinct.long().cpu()], rows_[:3].cpu())

        return run

    probe("gather_kv_blocks", BELOW, copy(True))
    probe("scatter_kv_blocks", BELOW, copy(False))

    # PlaneSet: past its device check, its constructor's overlap check; then its kernel.
    from kvkernels.ops import plane_set as ps

    tensors = [torch.randn(8, 4, 64, device=DEVICE) for _ in range(3)]
    buffers = [torch.empty(2, 4, 64, device=DEVICE) for _ in range(3)]
    saved = ps._interpreting
    ps._interpreting = lambda: True  # type: ignore[attr-defined]
    try:
        ps.PlaneSet(tensors, buffers)
        built = "builds"
    except ValueError as e:
        built = str(e)
    finally:
        ps._interpreting = saved  # type: ignore[attr-defined]
    table = torch.zeros(3, 5, dtype=torch.int64, device=DEVICE)
    try:
        ps._launch(table, torch.tensor([3, 7], dtype=torch.int32, device=DEVICE), 3, 256, 8, 2,
                   gather=True)  # fmt: skip
        launched = "runs"
    except NotImplementedYetError as e:
        launched = str(e)
    rows.append({
        "op": "PlaneSet.gather, PlaneSet.scatter",
        "status": "unsupported",
        "entry": "its constructor, past its CUDA-device check",
        "reason": f"constructor: {built}; kernel: {launched}",
    })  # fmt: skip
    print(f"PlaneSet: {rows[-1]['reason']}", flush=True)

    def merge() -> None:
        o = torch.randn(3, 5, 4, 64)
        lse = torch.randn(3, 5, 4)
        out = torch.empty(5, 4, 64, device=DEVICE)
        merge_states.merge_attention_states_n(o.to(DEVICE), lse.to(DEVICE), out)
        from kvkernels.reference.attention import merge_states_ref

        torch.testing.assert_close(out.cpu(), merge_states_ref(o, lse)[0], rtol=1e-5, atol=1e-5)

    probe("merge_attention_states, merge_attention_states_n", BELOW, merge)

    def check_attention(case: Any, out: torch.Tensor, lse: torch.Tensor) -> None:
        args = (case.q_cpu, case.k_cpu, case.v_cpu, case.requests)
        low, _ = attention_ref_low(*args, query_tokens=case.query_tokens)
        ref, _ = attention_ref32(*args, query_tokens=case.query_tokens)
        result = check_close(out.cpu(), low, ref)
        assert result.ok, result

    def host() -> None:
        case = make_case(group_lens=[(4, 40)], suffix_lens=[3, 9, 0, 17, 5])
        check_attention(case, *cascade(case.q, case.k, case.v, host_plan(case)))

    probe("cascade_decode_attention, planned on the host (update)", BELOW, host)

    def on_gpu(layout: str) -> Callable[[], None]:
        def run() -> None:
            import random

            case, index = batch_case(chains_batch(random.Random(1), 12, 4), layout=layout)
            check_attention(case, *cascade(case.q, case.k, case.v, device_plan(case, index)))

        return run

    probe("CascadePlan.plan_from_block_table", "the public method", on_gpu("vllm_LBNHC"))
    probe("CascadePlan.plan_from_slots", "the public method", on_gpu("sglang_nhd"))

    def several_tokens_on_gpu() -> None:
        case, index = query_tokens_case(4)
        check_attention(case, *cascade(case.q, case.k, case.v, device_plan(case, index)))

    probe("planning on the GPU with 2 to 16 query tokens per request", "the public method",
          several_tokens_on_gpu)  # fmt: skip
    for op, category, reason in OUT_OF_SCOPE:
        rows.append(
            {"op": op, "status": f"out of scope ({category})", "entry": "", "reason": reason}
        )
    return rows


# --- timed cases --------------------------------------------------------------------


def to_mlx(t: torch.Tensor) -> Any:
    dtypes = {torch.float16: mx.float16, torch.float32: mx.float32, torch.int32: mx.int32}
    a = mx.array(t.cpu().numpy() if t.dtype != torch.float16 else t.cpu().float().numpy())
    a = a.astype(dtypes[t.dtype])
    mx.eval(a)
    return a


def from_mlx(a: Any) -> torch.Tensor:
    import numpy as np

    return torch.from_numpy(np.array(a.astype(mx.float32)))


def mlx_timer(make: Callable[[], Any]) -> Callable[[], dict[str, float]] | None:
    # One wait per call, a lower bound on MLX's throughput (benchmarks/kernels.py).
    return None if mx is None else lambda: mlx_time_ms_per_call(make)


def copy_cases(quick: bool) -> Iterator[dict[str, Any]]:
    """vLLM's default layout, 16-token blocks, 8 KV heads of 128: 64 KiB blocks, from a
    640 MiB plane, larger than the GPU's caches."""
    spec = CacheSpec(1, 10240, 16, 8, 128, torch.float16)
    lay = LAYOUTS["vllm_LBNHC"]
    (plane,) = planes(lay, spec, make_cache(lay, spec, DEVICE)[0])
    g = torch.Generator().manual_seed(0)
    plane.copy_(torch.randn(tuple(plane.shape), generator=g).half())
    block_bytes = math.prod(plane.shape[1:]) * 2
    mplane = to_mlx(plane) if mx is not None else None
    for n in [4096] if quick else [512, 4096]:
        ids = torch.randperm(spec.num_blocks, generator=g)[:n].to(torch.int32).to(DEVICE)
        ids_long = ids.long()
        out = torch.empty((n, *plane.shape[1:]), dtype=torch.float16, device=DEVICE)
        gather([plane], ids, [out])
        assert torch.equal(out, plane[ids_long])
        mids = to_mlx(ids) if mx is not None else None
        if mx is not None:
            assert torch.equal(from_mlx(mx.take(mplane, mids, axis=0)).half(), out.cpu())
        shape = f"{n:,} of {spec.num_blocks:,} blocks of 64 KiB"
        yield {
            "kernel": "gather",
            "shape": shape,
            "work": 2 * n * block_bytes,
            "timers": {
                "kvkernels": lambda i=ids, o=out: time_ms(lambda: gather([plane], i, [o])),
                "torch_mps": lambda i=ids_long, o=out: time_ms(
                    lambda: torch.index_select(plane, 0, i, out=o)
                ),
                "mlx": mlx_timer(lambda m=mids: mx.take(mplane, m, axis=0)),
            },
        }
        src = out.clone()
        yield {
            "kernel": "scatter",
            "shape": shape,
            "work": 2 * n * block_bytes,
            "timers": {
                "kvkernels": lambda i=ids, s=src: time_ms(lambda: scatter([s], i, [plane])),
                "torch_mps": lambda i=ids_long, s=src: time_ms(lambda: plane.index_copy_(0, i, s)),
                # An MLX indexed update makes a new array; whether that copies the
                # whole cache was not measured, so it is not timed as a scatter.
                "mlx": None,
            },
        }


def merge_cases() -> Iterator[dict[str, Any]]:
    tokens, heads, head_dim = 4096, 32, 128
    g = torch.Generator().manual_seed(1)
    o = [torch.randn(tokens, heads, head_dim, generator=g).half().to(DEVICE) for _ in range(2)]
    lse = [(torch.randn(tokens, heads, generator=g) * 3).to(DEVICE) for _ in range(2)]
    out = torch.empty_like(o[0])
    lse_out = torch.empty_like(lse[0])

    def ours() -> None:
        merge_states.merge_attention_states(o[0], lse[0], o[1], lse[1], out, lse_out)

    def torch_merge() -> tuple[torch.Tensor, torch.Tensor]:
        m = torch.logaddexp(lse[0], lse[1])
        a, b = torch.exp(lse[0] - m)[..., None], torch.exp(lse[1] - m)[..., None]
        return (a * o[0].float() + b * o[1].float()).half(), m

    ours()
    ref, _ = torch_merge()
    assert (out.float() - ref.float()).abs().max().item() <= 2e-3
    work = 2 * o[0].numel() * 2 + 2 * lse[0].numel() * 4 + out.numel() * 2 + lse_out.numel() * 4
    mlx_merge = None
    if mx is not None:
        mo, ml = [to_mlx(t) for t in o], [to_mlx(t) for t in lse]

        def mlx_merge() -> Any:
            m = mx.logaddexp(ml[0], ml[1])
            a, b = mx.exp(ml[0] - m)[..., None], mx.exp(ml[1] - m)[..., None]
            return [
                (a * mo[0].astype(mx.float32) + b * mo[1].astype(mx.float32)).astype(mx.float16),
                m,
            ]

        got = from_mlx(mlx_merge()[0])
        assert (got - ref.float().cpu()).abs().max().item() <= 2e-3
    yield {
        "kernel": "merge, 2 parts",
        "shape": f"{tokens:,} tokens × {heads} heads × {head_dim}",
        "work": work,
        "timers": {
            "kvkernels": lambda: time_ms(ours),
            "torch_mps": lambda: time_ms(torch_merge),
            "mlx": mlx_timer(mlx_merge) if mlx_merge is not None else None,
        },
    }


def decode_cases() -> Iterator[dict[str, Any]]:
    """Llama 3.1 8B's attention: 32 requests share a 4,096-token prefix."""
    requests, prefix = 32, 4096
    suffixes = [(37 * r) % 700 for r in range(requests)]
    case = make_case(
        group_lens=[(requests, prefix)], suffix_lens=suffixes, q_heads=32, kv_heads=8,
        head_dim=128, block_size=16, dtype=torch.float16,
    )  # fmt: skip
    plan = host_plan(case)
    out, _ = cascade(case.q, case.k, case.v, plan)
    args = (case.q_cpu, case.k_cpu, case.v_cpu, case.requests)
    low, _ = attention_ref_low(*args)
    ref, _ = attention_ref32(*args)
    assert check_close(out.cpu(), low, ref).ok
    full = [list(r.prefix_blocks) + list(r.suffix_blocks) for r in case.requests]
    unshared = new_plan(case, batch_invariant=True, max_blocks=sum(len(b) for b in full))
    unshared.update(groups=[], suffix_blocks=full, suffix_lens=[prefix + s for s in suffixes])
    assert check_close(cascade(case.q, case.k, case.v, unshared)[0].cpu(), low, ref).ok

    # Dense baselines: each request's KV gathered into [requests, kv_heads, tokens, head_dim]
    # beforehand (untimed), padded to the longest, with a mask.
    lens = [prefix + s for s in suffixes]
    longest = max(lens)
    keys = torch.zeros(requests, 8, longest, 128, dtype=torch.float16)
    values = torch.zeros_like(keys)
    from kvkernels.reference.attention import request_kv

    for r, req in enumerate(case.requests):
        kr, vr = request_kv(case.k_cpu, case.v_cpu, req)
        keys[r, :, : lens[r]], values[r, :, : lens[r]] = kr.transpose(0, 1), vr.transpose(0, 1)
    mask = torch.arange(longest)[None, :] < torch.tensor(lens)[:, None]  # [requests, tokens]
    q4 = case.q[:, :, None, :]  # [requests, q_heads, 1, head_dim]
    tk, tv, tmask = keys.to(DEVICE), values.to(DEVICE), mask[:, None, None, :].to(DEVICE)
    scale = 1 / math.sqrt(128)

    def torch_sdpa() -> torch.Tensor:
        return torch.nn.functional.scaled_dot_product_attention(
            q4, tk, tv, attn_mask=tmask, scale=scale, enable_gqa=True
        )

    assert (torch_sdpa()[:, :, 0].float().cpu() - ref).abs().max().item() <= 2e-2
    mlx_sdpa = None
    if mx is not None:
        mq, mk, mv = to_mlx(q4), to_mlx(keys), to_mlx(values)
        mmask = mx.array(mask[:, None, None, :].numpy())

        def mlx_sdpa() -> Any:
            return mx.fast.scaled_dot_product_attention(mq, mk, mv, scale=scale, mask=mmask)

        assert (from_mlx(mlx_sdpa())[:, :, 0] - ref).abs().max().item() <= 2e-2
    kv_token = 8 * 128 * 2 * 2  # K and V of one token, all KV heads, fp16
    work = (prefix + sum(suffixes)) * kv_token + 2 * case.q.numel() * 2
    shape = f"{requests} requests sharing {prefix:,} tokens, suffixes 0-{max(suffixes)}"
    # Each query row and key costs 4 · head_dim flops (scores and output), shared or not.
    flops = 4 * 128 * 32 * sum(lens)
    yield {
        "kernel": "decode attention",
        "shape": shape,
        "flops": flops,
        "work": work,
        "timers": {
            "kvkernels": lambda: time_ms(lambda: cascade(case.q, case.k, case.v, plan)),
            "kvkernels_unshared": lambda: time_ms(
                lambda: cascade(case.q, case.k, case.v, unshared)
            ),
            "torch_mps": lambda: time_ms(torch_sdpa),
            "mlx": mlx_timer(mlx_sdpa) if mlx_sdpa is not None else None,
        },
    }


def run_cases(cases: Iterator[dict[str, Any]], copy: float) -> list[dict[str, Any]]:
    rows = []
    for case in cases:
        row: dict[str, Any] = {k: v for k, v in case.items() if k not in ("timers", "work")}
        row["bytes"] = case["work"]
        for impl, timer in case["timers"].items():
            if timer is None:
                row[impl] = None
                continue
            s = timer()
            rate = case["work"] / (s["median_ms"] * 1e-3) / 1e9
            row[impl] = {**s, "gbps": rate, "pct_ceiling": 100 * rate / copy}
            if rate > READ_GBPS:
                row[impl]["above_read_bandwidth"] = True
        rows.append(row)
        print(
            f"{row['kernel']} ({row['shape']}): "
            + "  ".join(
                f"{k} {row[k]['gbps']:.0f} GB/s {row[k]['median_ms']:.3f} ms"
                for k in case["timers"]
                if row[k] is not None
            ),
            flush=True,
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="fewer cases")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    global READ_GBPS
    statuses = status_rows()
    copy = copy_bandwidth()
    READ_GBPS = read_bandwidth()
    print(f"copy bandwidth {copy:.1f} GB/s, read {READ_GBPS:.1f} GB/s")
    results = run_cases(copy_cases(args.quick), copy)
    results += run_cases(merge_cases(), copy)
    results += run_cases(decode_cases(), copy)
    write_result(
        args.out,
        "kvkernels",
        {
            "kvkernels": kvkernels_version,
            "copy_gbps": copy,
            "read_gbps": READ_GBPS,
            "mlx_timing": "one wait per call (a lower bound on MLX's throughput)",
            "mlx_installed": mx is not None,
            "status": statuses,
            "results": results,
        },
    )


if __name__ == "__main__":
    main()
