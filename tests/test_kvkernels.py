"""kvkernels' Triton kernels on the GPU, checked with kvkernels' own rules
against its CPU references (gpu tier).

kvkernels' kernels and launches run as it publishes them. Its public ops refuse
tensors that are not on a CUDA device, a check in their Python wrappers, so
each op is entered directly below that check: gather and scatter at their
per-plane copy, the merges with the predicate their check reads answering
true (it has no other use), and the cascade at its registered op's body.
Planning on the GPU has no such check and runs as published. The references
compute in fp64, which MPS lacks, so they run on CPU copies of the inputs.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass

import pytest
import torch

pytest.importorskip("kvkernels")

import triton  # noqa: E402
from kvkernels.layouts import LAYOUTS, CacheSpec, kv_views, make_cache, make_index, planes  # noqa: E402
from kvkernels.ops import cascade as cascade_module  # noqa: E402
from kvkernels.ops import kv_gather, merge_states  # noqa: E402
from kvkernels.ops.cascade import CascadePlan, PrefixGroup  # noqa: E402
from kvkernels.ops.plane_set import PlaneSet  # noqa: E402
from kvkernels.ops.plane_set import _launch as plane_set_launch  # noqa: E402
from kvkernels.reference.attention import (  # noqa: E402
    RequestKV,
    attention_ref32,
    attention_ref_low,
    merge_states_ref,
)
from kvkernels.reference.cascade_plan import FoundGroup, find_prefix_groups_ref  # noqa: E402
from kvkernels.reference.kv_gather import gather_kv_blocks_ref, scatter_kv_blocks_ref  # noqa: E402
from kvkernels.tolerance import assert_close, assert_exact  # noqa: E402

from mtl_triton.compiler import NotImplementedYetError  # noqa: E402

pytestmark = pytest.mark.gpu

DEVICE = torch.device("mps")
NEG_INF = float("-inf")


def num_cores() -> int:
    props = triton.runtime.driver.active.utils.get_device_properties(0)
    return int(props["multiprocessor_count"])


# --- entering the ops below their device check --------------------------------------


def gather(srcs: Sequence[torch.Tensor], ids: torch.Tensor, outs: Sequence[torch.Tensor]) -> None:
    for plane, out in zip(srcs, outs, strict=True):
        kv_gather._copy_plane(plane, out, ids, gather=True)


def scatter(srcs: Sequence[torch.Tensor], ids: torch.Tensor, dsts: Sequence[torch.Tensor]) -> None:
    for src, plane in zip(srcs, dsts, strict=True):
        kv_gather._copy_plane(plane, src, ids, gather=False)


@pytest.fixture
def merge_ops(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(merge_states, "_interpreting", lambda: True)


def cascade(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, plan: CascadePlan
) -> tuple[torch.Tensor, torch.Tensor]:
    out = torch.empty_like(q)
    lse = torch.empty(q.shape[:2], dtype=torch.float32, device=DEVICE)
    cascade_module._cascade_op.body(
        q,
        k,
        v,
        plan.tensors(),
        [plan.part_o, plan.part_lse],
        out,
        lse,
        1.0 / math.sqrt(plan.head_dim),
        plan.settings(),
        [],
    )
    return out, lse


def test_public_ops_refuse_tensors_off_cuda() -> None:
    # Remove the entry points above once kvkernels accepts Triton's active device.
    from kvkernels.ops import gather_kv_blocks, merge_attention_states_n

    x = torch.zeros(4, 8, device=DEVICE)
    ids = torch.zeros(1, dtype=torch.int32, device=DEVICE)
    with pytest.raises(ValueError, match="CUDA device"):
        gather_kv_blocks([x], ids, [x[:1].clone()])
    o, lse = torch.zeros(2, 1, 1, 64, device=DEVICE), torch.zeros(2, 1, 1, device=DEVICE)
    with pytest.raises(ValueError, match="CUDA device"):
        merge_attention_states_n(o, lse, o[0].clone())


# --- gather and scatter -------------------------------------------------------------


def random_cache(layout: str, spec: CacheSpec, seed: int) -> tuple[list[torch.Tensor], ...]:
    """Layer 1's planes (layer 0 for single-layer specs), on the CPU and on the GPU."""
    lay = LAYOUTS[layout]
    gen = torch.Generator().manual_seed(seed)
    layer = min(1, spec.num_layers - 1)
    cpu = planes(lay, spec, make_cache(lay, spec, "cpu")[layer])
    gpu = planes(lay, spec, make_cache(lay, spec, DEVICE)[layer])
    for c, g in zip(cpu, gpu, strict=True):
        c.copy_(torch.randn(tuple(c.shape), generator=gen).to(spec.dtype))
        g.copy_(c)
    return cpu, gpu


CACHE_CASES = [
    (layout, block_size)
    for layout in LAYOUTS
    for block_size in ((1, 16) if layout.startswith("sglang") else (16, 32))
]


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize(("layout", "block_size"), CACHE_CASES)
def test_gather_every_layout(layout: str, block_size: int, dtype: torch.dtype) -> None:
    spec = CacheSpec(3, 64, block_size, 8, 128, dtype)
    cpu, gpu = random_cache(layout, spec, seed=block_size)
    ids = torch.randint(0, 64, (97,), generator=torch.Generator().manual_seed(1), dtype=torch.int32)
    ids[5] = ids[50]  # a repeated id
    outs = [torch.empty((97, *p.shape[1:]), dtype=dtype, device=DEVICE) for p in gpu]
    gather(gpu, ids.to(DEVICE), outs)
    refs = [torch.empty((97, *p.shape[1:]), dtype=dtype) for p in cpu]
    gather_kv_blocks_ref(cpu, ids, refs)
    for out, ref in zip(outs, refs, strict=True):
        assert_exact(out.cpu(), ref)


@pytest.mark.parametrize(("layout", "block_size"), CACHE_CASES)
def test_scatter_every_layout(layout: str, block_size: int) -> None:
    spec = CacheSpec(3, 64, block_size, 8, 64, torch.float16)
    cpu, gpu = random_cache(layout, spec, seed=7)
    gen = torch.Generator().manual_seed(2)
    ids = torch.randperm(64, generator=gen)[:40].to(torch.int32)
    srcs = [torch.randn((40, *p.shape[1:]), generator=gen).half() for p in cpu]
    scatter([s.to(DEVICE) for s in srcs], ids.to(DEVICE), gpu)
    scatter_kv_blocks_ref(srcs, ids, cpu)
    for g, c in zip(gpu, cpu, strict=True):
        assert_exact(g.cpu(), c)


@pytest.mark.parametrize(
    ("dtype", "block", "offset"),
    [
        (torch.uint8, (3,), 0),  # 1-byte words
        (torch.int16, (3,), 0),  # 2-byte words
        (torch.int32, (3,), 0),  # 4-byte words
        (torch.float16, (4,), 0),  # 8-byte words
        (torch.int8, (16, 8), 0),  # 8-byte words, 16-byte aligned: wide loads
        (torch.float16, (64,), 1),  # an offset of 2 bytes: 2-byte words
        (torch.float32, (64,), 2),  # an offset of 8 bytes: 8-byte words, not 16-byte aligned
    ],
)
def test_word_widths(dtype: torch.dtype, block: tuple[int, ...], offset: int) -> None:
    gen = torch.Generator().manual_seed(3)
    base = torch.randint(-100, 100, (offset + 50 * math.prod(block),), generator=gen).to(dtype)
    plane = base[offset:].view(50, *block)
    ids = torch.randint(0, 50, (33,), generator=gen, dtype=torch.int32)
    gpu_plane = base.to(DEVICE)[offset:].view(50, *block)
    out = torch.empty((33, *block), dtype=dtype, device=DEVICE)
    gather([gpu_plane], ids.to(DEVICE), [out])
    assert_exact(out.cpu(), plane[ids.long()])


def test_plane_set_cannot_run(monkeypatch: pytest.MonkeyPatch) -> None:
    # Past its device check, its constructor compares the byte ranges
    # data_ptr() implies, which on MPS are not addresses; its kernel reads
    # plane addresses from a table, which the backend refuses to compile.
    from kvkernels.ops import plane_set

    gpu = [torch.randn(8, 4, 64, device=DEVICE) for _ in range(3)]
    rows = [torch.empty(2, 4, 64, device=DEVICE) for _ in range(3)]
    with monkeypatch.context() as m, pytest.raises(ValueError, match="overlaps"):
        m.setattr(plane_set, "_interpreting", lambda: True)
        PlaneSet(gpu, rows)
    table = torch.zeros(3, 5, dtype=torch.int64, device=DEVICE)
    ids = torch.tensor([3, 7], dtype=torch.int32, device=DEVICE)
    with pytest.raises(NotImplementedYetError, match="a pointer made from an integer"):
        plane_set_launch(table, ids, 3, 256, 8, 2, gather=True)


# --- merging attention states -------------------------------------------------------


def states(
    splits: int, tokens: int = 5, heads: int = 3, head_dim: int = 64, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    o = torch.randn((splits, tokens, heads, head_dim), generator=gen)
    lse = torch.randn((splits, tokens, heads), generator=gen) * 3
    return o, lse


def merge_n(
    o: torch.Tensor, lse: torch.Tensor, dtype: torch.dtype = torch.float32
) -> tuple[torch.Tensor, torch.Tensor]:
    out = torch.empty(o.shape[1:], dtype=dtype, device=DEVICE)
    lse_out = torch.empty(o.shape[1:-1], dtype=torch.float32, device=DEVICE)
    merge_states.merge_attention_states_n(o.to(DEVICE), lse.to(DEVICE), out, lse_out)
    return out.cpu(), lse_out.cpu()


def check_merge(
    out: torch.Tensor, lse_out: torch.Tensor, o: torch.Tensor, lse: torch.Tensor
) -> None:
    ref, ref_lse = merge_states_ref(o, lse)
    assert not torch.isnan(out).any() and not torch.isnan(lse_out).any()
    if out.dtype == torch.float32:
        torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)
    else:
        assert_close(out, ref.to(out.dtype), ref)
    torch.testing.assert_close(lse_out, ref_lse, rtol=1e-5, atol=1e-5)


@pytest.mark.usefixtures("merge_ops")
@pytest.mark.parametrize("splits", [1, 2, 7, 16])
def test_merge_n_parts(splits: int) -> None:
    o, lse = states(splits)
    check_merge(*merge_n(o, lse), o, lse)


@pytest.mark.usefixtures("merge_ops")
def test_merge_two_matches_merge_n() -> None:
    o, lse = states(2)
    out = torch.empty(o.shape[1:], device=DEVICE)
    lse_out = torch.empty(o.shape[1:-1], device=DEVICE)
    g_o, g_lse = o.to(DEVICE), lse.to(DEVICE)
    merge_states.merge_attention_states(g_o[0], g_lse[0], g_o[1], g_lse[1], out, lse_out)
    out_n, lse_n = merge_n(o, lse)
    torch.testing.assert_close(out.cpu(), out_n, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(lse_out.cpu(), lse_n, rtol=1e-6, atol=1e-6)


@pytest.mark.usefixtures("merge_ops")
def test_merge_edge_cases() -> None:
    o, lse = states(1)
    twice = merge_n(
        o.expand(2, *o.shape[1:]).contiguous(), lse.expand(2, *lse.shape[1:]).contiguous()
    )
    torch.testing.assert_close(twice[0], o[0], rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(twice[1], lse[0] + math.log(2), rtol=1e-6, atol=1e-6)

    o, lse = states(2)
    lse[1], o[1] = NEG_INF, 1e30  # an empty part's output is ignored, whatever it holds
    out, lse_out = merge_n(o, lse)
    torch.testing.assert_close(out, o[0], rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(lse_out, lse[0], rtol=0, atol=0)

    o, lse = states(3)
    out, lse_out = merge_n(o, lse.fill_(NEG_INF))
    assert torch.equal(out, torch.zeros_like(out)) and torch.isneginf(lse_out).all()

    o, lse = states(4)
    lse[0, 1] = NEG_INF
    lse[:, 2, 0] = NEG_INF  # one row empty in every part
    out, lse_out = merge_n(o, lse)
    check_merge(out, lse_out, o, lse)
    assert torch.equal(out[2, 0], torch.zeros_like(out[2, 0]))

    o, lse = states(2)
    lse[0], lse[1] = 1000.0, -1000.0  # no overflow
    out, lse_out = merge_n(o, lse)
    torch.testing.assert_close(out, o[0], rtol=1e-6, atol=1e-6)


@pytest.mark.usefixtures("merge_ops")
@pytest.mark.parametrize("head_dim", [64, 80, 128, 256])
def test_merge_head_dims(head_dim: int) -> None:
    o, lse = states(3, head_dim=head_dim)
    check_merge(*merge_n(o, lse), o, lse)


@pytest.mark.usefixtures("merge_ops")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_merge_full_size(dtype: torch.dtype) -> None:
    o, lse = states(16, tokens=128, heads=32, head_dim=128)
    check_merge(*merge_n(o, lse, dtype), o, lse)


# --- cascade attention, planned on the host -----------------------------------------


@dataclass
class Case:
    q: torch.Tensor  # on the GPU; the *_cpu fields hold the same values
    k: torch.Tensor
    v: torch.Tensor
    q_cpu: torch.Tensor
    k_cpu: torch.Tensor
    v_cpu: torch.Tensor
    requests: list[RequestKV]
    block_size: int
    num_blocks: int
    groups: list[PrefixGroup]
    suffix_blocks: list[list[int]]
    suffix_lens: list[int]
    query_tokens: int = 1


def make_kv(
    layout: str, num_blocks: int, block_size: int, kv_heads: int, head_dim: int,
    dtype: torch.dtype, gen: torch.Generator,
) -> tuple[torch.Tensor, ...]:  # fmt: skip
    lay = LAYOUTS[layout]
    spec = CacheSpec(1, num_blocks, block_size, kv_heads, head_dim, dtype)
    k_cpu, v_cpu = kv_views(lay, spec, make_cache(lay, spec, "cpu")[0])
    k, v = kv_views(lay, spec, make_cache(lay, spec, DEVICE)[0])
    for c, g in ((k_cpu, k), (v_cpu, v)):
        c.copy_(torch.randn(tuple(c.shape), generator=gen).to(dtype))
        g.copy_(c)
    return k, v, k_cpu, v_cpu


def make_case(
    *,
    layout: str = "vllm_LBNHC",
    group_lens: Sequence[tuple[int, int]] = ((3, 20),),
    suffix_lens: Sequence[int] = (5, 0, 9, 3),
    q_heads: int = 8,
    kv_heads: int = 2,
    head_dim: int = 64,
    block_size: int = 4,
    dtype: torch.dtype = torch.float16,
    seed: int = 0,
) -> Case:
    """group_lens: (requests, prefix length) per group, given to requests in order."""
    gen = torch.Generator().manual_seed(seed)
    next_block = 1

    def take(tokens: int) -> list[int]:
        nonlocal next_block
        blocks = list(range(next_block, next_block + math.ceil(tokens / block_size)))
        next_block += len(blocks)
        return blocks

    groups, prefix_of, first = [], {}, 0
    for size, length in group_lens:
        blocks = take(length)
        groups.append(
            PrefixGroup(requests=range(first, first + size), blocks=blocks, length=length)
        )
        prefix_of.update({r: (blocks, length) for r in range(first, first + size)})
        first += size
    suffix_blocks = [take(n) for n in suffix_lens]
    num_blocks = next_block + 1
    k, v, k_cpu, v_cpu = make_kv(layout, num_blocks, block_size, kv_heads, head_dim, dtype, gen)
    q_cpu = torch.randn((len(suffix_lens), q_heads, head_dim), generator=gen).to(dtype)
    requests = [
        RequestKV(*prefix_of.get(r, ([], 0)), suffix_blocks[r], suffix_lens[r])
        for r in range(len(suffix_lens))
    ]
    return Case(
        q_cpu.to(DEVICE), k, v, q_cpu, k_cpu, v_cpu, requests, block_size, num_blocks,
        groups, suffix_blocks, list(suffix_lens),
    )  # fmt: skip


def new_plan(case: Case, **kwargs: int | bool) -> CascadePlan:
    args: dict[str, int | bool] = {
        "max_requests": max(len(case.requests), 1),
        "max_groups": max(len(case.groups) + 2, len(case.requests) // 2, 1),
        "max_blocks": case.num_blocks * 2,
        "num_q_heads": case.q.shape[1],
        "num_kv_heads": case.k.shape[2],
        "head_dim": case.q.shape[2],
        "block_size": case.block_size,
        "num_blocks": case.num_blocks,
        "num_sms": num_cores(),
        "query_tokens": case.query_tokens,
    }
    args.update(kwargs)
    return CascadePlan(device=DEVICE, **args)  # type: ignore[arg-type]


def host_plan(case: Case, **kwargs: int | bool) -> CascadePlan:
    plan = new_plan(case, **kwargs)
    plan.update(groups=case.groups, suffix_blocks=case.suffix_blocks, suffix_lens=case.suffix_lens)
    return plan


def check(case: Case, out: torch.Tensor, lse: torch.Tensor) -> None:
    args = (case.q_cpu, case.k_cpu, case.v_cpu, case.requests)
    out_low, lse_low = attention_ref_low(*args, query_tokens=case.query_tokens)
    out32, lse32 = attention_ref32(*args, query_tokens=case.query_tokens)
    out, lse = out.cpu(), lse.cpu()
    assert not torch.isnan(out).any(), "NaN in out"
    assert_close(out, out_low, out32)
    assert_close(lse, lse_low, lse32)


HOST_CASES = {
    "one group, ragged suffixes": {},
    "batch of one": {"group_lens": [], "suffix_lens": [11]},
    "two groups and a request in none": {
        "group_lens": [(2, 12), (3, 8)], "suffix_lens": [4, 0, 7, 2, 5, 9],
    },
    "a request with no keys": {"group_lens": [], "suffix_lens": [3, 0, 6]},
    "prefix ending inside a block": {"group_lens": [(3, 18)], "suffix_lens": [1, 2, 3]},
    "gqa 1": {"q_heads": 4, "kv_heads": 4},
    "gqa 8": {"q_heads": 16, "kv_heads": 2},
    **{f"layout {name}": {"layout": name} for name in LAYOUTS},
    "head size 128, bf16": {"head_dim": 128, "dtype": torch.bfloat16},
}  # fmt: skip


@pytest.mark.parametrize("name", list(HOST_CASES))
def test_cascade_host_plan(name: str) -> None:
    case = make_case(**HOST_CASES[name])  # type: ignore[arg-type]
    check(case, *cascade(case.q, case.k, case.v, host_plan(case)))


def test_cascade_split_k_gives_the_same_answer() -> None:
    case = make_case(group_lens=[(2, 60)], suffix_lens=[30, 45])
    whole = cascade(case.q, case.k, case.v, host_plan(case, num_sms=1, min_split_tokens=1024))
    split = cascade(case.q, case.k, case.v, host_plan(case, num_sms=64, min_split_tokens=8))
    check(case, *split)
    torch.testing.assert_close(split[0].float(), whole[0].float(), rtol=2e-3, atol=2e-3)
    torch.testing.assert_close(split[1], whole[1], rtol=1e-4, atol=1e-4)


def test_one_plan_serves_successive_batches() -> None:
    first = make_case(group_lens=[(3, 20)], suffix_lens=[5, 2, 7], seed=1)
    plan = new_plan(first, max_requests=6, max_groups=2, max_blocks=64, num_blocks=64)
    for case in (
        first,
        make_case(group_lens=[(2, 9), (2, 14)], suffix_lens=[1, 3, 0, 4, 6], seed=2),
    ):
        plan.update(
            groups=case.groups, suffix_blocks=case.suffix_blocks, suffix_lens=case.suffix_lens
        )
        check(case, *cascade(case.q, case.k, case.v, plan))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("head_dim", [64, 128])
def test_cascade_full_size(head_dim: int, dtype: torch.dtype) -> None:
    # The default 128-row prefix tile, as on NVIDIA GPUs with enough shared memory.
    case = make_case(
        group_lens=[(16, 4096), (8, 1000)],
        suffix_lens=[(37 * r) % 700 for r in range(32)],
        q_heads=32, kv_heads=8, head_dim=head_dim, block_size=16, dtype=dtype,
    )  # fmt: skip
    plan = host_plan(case)
    assert plan.prefix_block_m == 128
    check(case, *cascade(case.q, case.k, case.v, plan))


# --- cascade attention, planned on the GPU ------------------------------------------


@dataclass
class Batch:
    request_blocks: list[list[int]]
    seq_lens: list[int]
    block_size: int
    num_blocks: int


class Blocks:
    def __init__(self) -> None:
        self.next = 1

    def take(self, n: int) -> list[int]:
        self.next += n
        return list(range(self.next - n, self.next))


def chains_batch(rng: random.Random, requests: int, block_size: int) -> Batch:
    """Requests that take 1 … 6 KV blocks of a random chain, then KV blocks of their own."""
    blocks = Blocks()
    roots = [blocks.take(rng.randint(1, 6)) for _ in range(3)]
    rows, lens = [], []
    for _ in range(requests):
        prefix = rng.choice(roots)[: rng.randint(1, 6)] if rng.random() < 0.7 else []
        own, tail = rng.randint(0, 3), rng.randint(0, block_size - 1)
        if not prefix and own == 0 and tail == 0:
            tail = 1
        rows.append(prefix + blocks.take(own + (tail > 0)))
        lens.append((len(prefix) + own) * block_size + tail)
    return Batch(rows, lens, block_size, blocks.next + 1)


def tree_batch(rng: random.Random, requests: int, block_size: int) -> Batch:
    """Requests that walk 0 … 4 levels down a random tree of KV-block spans, then
    take 1 … 3 KV blocks of their own: nested shared prefixes."""
    blocks = Blocks()
    spans: dict[tuple[int, ...], list[int]] = {}
    rows, lens = [], []
    for _ in range(requests):
        path: tuple[int, ...] = ()
        prefix: list[int] = []
        for _ in range(rng.randint(0, 4)):
            path = (*path, rng.randrange(2))
            prefix += spans.setdefault(path, blocks.take(rng.randint(1, 3)))
        own, tail = rng.randint(0, 2), rng.randint(1, max(1, block_size - 1))
        rows.append(prefix + blocks.take(own + 1))
        lens.append((len(prefix) + own) * block_size + tail)
    return Batch(rows, lens, block_size, blocks.next + 1)


def batch_case(
    batch: Batch, *, layout: str = "vllm_LBNHC", query_tokens: int = 1, seed: int = 0,
    q_heads: int = 8, kv_heads: int = 2, head_dim: int = 64,
) -> tuple[Case, dict[str, torch.Tensor]]:  # fmt: skip
    gen = torch.Generator().manual_seed(seed)
    k, v, k_cpu, v_cpu = make_kv(
        layout, batch.num_blocks, batch.block_size, kv_heads, head_dim, torch.float16, gen
    )
    lay = LAYOUTS[layout]
    spec = CacheSpec(1, batch.num_blocks, batch.block_size, kv_heads, head_dim, torch.float16)
    index = make_index(lay, spec, batch.request_blocks, batch.seq_lens, DEVICE)
    index["seq_lens"] = torch.tensor(batch.seq_lens, dtype=torch.int32, device=DEVICE)
    rows = len(batch.seq_lens) * query_tokens
    q_cpu = torch.randn((rows, q_heads, head_dim), generator=gen).half()
    requests = [
        RequestKV([], 0, b, n) for b, n in zip(batch.request_blocks, batch.seq_lens, strict=True)
    ]
    case = Case(
        q_cpu.to(DEVICE), k, v, q_cpu, k_cpu, v_cpu, requests, batch.block_size,
        batch.num_blocks, [], batch.request_blocks, batch.seq_lens, query_tokens,
    )  # fmt: skip
    return case, index


def device_plan(case: Case, index: dict[str, torch.Tensor], **kwargs: int | bool) -> CascadePlan:
    plan = new_plan(case, min_shared_tokens=case.block_size, **kwargs)
    if "block_table" in index:
        plan.plan_from_block_table(index["block_table"], index["seq_lens"])
    else:
        plan.plan_from_slots(index["kv_indptr"], index["kv_indices"], index["seq_lens"])
    return plan


def found_groups(plan: CascadePlan) -> tuple[list[int], list[FoundGroup]]:
    perm = plan.perm[: plan.num_requests].tolist()
    info, start, reqs = plan.item_info.cpu(), plan.item_req_start.cpu(), plan.item_num_reqs.cpu()
    groups = [
        FoundGroup(int(start[g]), int(reqs[g]), int(info[0, g]) // plan.block_size)
        for g in range(int(plan.counts[3]))
    ]
    return perm, groups


@pytest.mark.parametrize("seed", range(6))
def test_device_planning_finds_the_reference_groups(seed: int) -> None:
    # One level of groups: the GPU planner's sort, scans and early returns
    # against kvkernels' host reference, then the attention it plans.
    rng = random.Random(seed)
    batch = chains_batch(rng, requests=rng.randint(1, 24), block_size=4)
    case, index = batch_case(batch, seed=seed)
    plan = device_plan(case, index, max_levels=1)
    assert found_groups(plan) == find_prefix_groups_ref(
        batch.request_blocks, batch.seq_lens, block_size=4,
        min_shared_tokens=plan.min_shared_tokens, max_groups=plan.max_groups,
    )  # fmt: skip
    check(case, *cascade(case.q, case.k, case.v, plan))


@pytest.mark.parametrize("seed", range(6))
def test_device_planning_of_nested_prefixes(seed: int) -> None:
    rng = random.Random(seed)
    batch = tree_batch(rng, requests=rng.randint(2, 24), block_size=4)
    case, index = batch_case(batch, seed=seed)
    plan = device_plan(case, index, max_levels=rng.choice([2, 4, 8]))
    check(case, *cascade(case.q, case.k, case.v, plan))


@pytest.mark.parametrize(("layout", "block_size"), [("sglang_nhd", 1), ("sglang_hnd", 4)])
def test_device_planning_from_slot_lists(layout: str, block_size: int) -> None:
    batch = tree_batch(random.Random(3), requests=12, block_size=block_size)
    case, index = batch_case(batch, layout=layout)
    check(case, *cascade(case.q, case.k, case.v, device_plan(case, index)))


def query_tokens_case(query_tokens: int) -> tuple[Case, dict[str, torch.Tensor]]:
    # Speculative decoding's verification step: each request brings
    # query_tokens new tokens, with the causal rule over its newest keys.
    rng = random.Random(query_tokens)
    batch = tree_batch(rng, requests=10, block_size=4)
    extra = Blocks()
    extra.next = batch.num_blocks
    batch.request_blocks = [b + extra.take(5) for b in batch.request_blocks]
    batch.seq_lens = [n + query_tokens for n in batch.seq_lens]
    batch.num_blocks = extra.next + 1
    return batch_case(batch, query_tokens=query_tokens)


@pytest.mark.parametrize("query_tokens", [2, 4, 16])
def test_several_query_tokens_planned_on_the_host(query_tokens: int) -> None:
    case, _ = query_tokens_case(query_tokens)
    plan = new_plan(case)
    plan.update(groups=[], suffix_blocks=case.suffix_blocks, suffix_lens=case.suffix_lens)
    check(case, *cascade(case.q, case.k, case.v, plan))


def test_several_query_tokens_exceed_metals_arguments_when_planned_on_the_gpu() -> None:
    # The items kernel has 33 runtime arguments; with one query token, Triton
    # makes that argument a constant and 31 remain.
    case, index = query_tokens_case(4)
    with pytest.raises(NotImplementedYetError, match="33 runtime arguments"):
        device_plan(case, index)


def test_device_plan_matches_the_host_plan_bit_for_bit() -> None:
    rng = random.Random(11)
    batch = chains_batch(rng, requests=12, block_size=4)
    order = sorted(
        range(12),
        key=lambda r: (batch.request_blocks[r][0] if batch.seq_lens[r] >= 4 else 2**31, r),
    )
    batch = Batch(
        [batch.request_blocks[r] for r in order], [batch.seq_lens[r] for r in order], 4,
        batch.num_blocks,
    )  # fmt: skip
    case, index = batch_case(batch)
    plan = device_plan(case, index, max_levels=1, min_split_tokens=8)
    perm, groups = found_groups(plan)
    assert perm == list(range(12)) and groups
    on_device = cascade(case.q, case.k, case.v, plan)
    shared = [0] * 12
    host_groups = []
    for g in groups:
        rows = range(g.first, g.first + g.rows)
        host_groups.append(
            PrefixGroup(rows, batch.request_blocks[g.first][: g.blocks], g.blocks * 4)
        )
        for r in rows:
            shared[r] = g.blocks
    plan.update(
        groups=host_groups,
        suffix_blocks=[b[s:] for b, s in zip(batch.request_blocks, shared, strict=True)],
        suffix_lens=[n - 4 * s for n, s in zip(batch.seq_lens, shared, strict=True)],
    )
    on_host = cascade(case.q, case.k, case.v, plan)
    assert torch.equal(on_device[0], on_host[0]) and torch.equal(on_device[1], on_host[1])
    check(case, *on_device)


def test_batch_invariant_plans() -> None:
    batch = chains_batch(random.Random(5), requests=8, block_size=4)
    case, index = batch_case(batch)
    check(case, *cascade(case.q, case.k, case.v, device_plan(case, index, batch_invariant=True)))
