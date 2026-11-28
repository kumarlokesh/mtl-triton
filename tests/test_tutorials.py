"""Triton's fused-softmax, layer-norm, matmul and fused-attention (forward)
tutorial kernels, with the tutorials' own host code, against float64 CPU
references, for shapes with tails.

The tests run on mps (gpu tier). Their cpu (interpreter) cases skip: the
harness's interpreter cannot run tl.max and tl.sum.
The tutorials check themselves against PyTorch on the same device; PyTorch's
MPS operators are not a reference here, so these tests use the CPU.
"""

from __future__ import annotations

import pytest
import torch
import triton

from tests.harness import DEVICES, assert_close, generator, kernel_on
from tests.tutorial_kernels import (
    _attn_fwd,
    _layer_norm_bwd_dwdb,
    _layer_norm_bwd_dx_fused,
    _layer_norm_fwd_fused,
    is_hopper,
    matmul_kernel,
    softmax_kernel,
)

pytestmark = pytest.mark.parametrize("device", DEVICES)

DTYPES = [torch.float32, torch.float16, torch.bfloat16]


def softmax(x: torch.Tensor, device: str) -> torch.Tensor:
    """The tutorial's host code: a persistent grid sized by the occupancy formula."""
    n_rows, n_cols = x.shape
    block = triton.next_power_of_2(n_cols)
    num_warps, num_stages = 8, 2
    y = torch.empty_like(x)
    kernel = kernel_on(softmax_kernel, device)
    if device == "cpu":
        kernel[(min(n_rows, 4),)](y, x, x.stride(0), y.stride(0), n_rows, n_cols, block, num_stages)
        return y
    props = triton.runtime.driver.active.utils.get_device_properties(0)
    compiled = kernel.warmup(
        y,
        x,
        x.stride(0),
        y.stride(0),
        n_rows,
        n_cols,
        BLOCK_SIZE=block,
        num_stages=num_stages,
        num_warps=num_warps,
        grid=(1,),
    )
    compiled._init_handles()
    occupancy = props["max_num_regs"] // (compiled.n_regs * props["warpSize"] * num_warps)
    # The tutorial divides by the kernel's shared memory, which is zero for rows
    # short enough to need no reduction across SIMD-groups.
    if compiled.metadata.shared:
        occupancy = min(occupancy, props["max_shared_mem"] // compiled.metadata.shared)
    programs = min(props["multiprocessor_count"] * occupancy, n_rows)
    assert programs > 0
    compiled[(programs, 1, 1)](y, x, x.stride(0), y.stride(0), n_rows, n_cols, block, num_stages)
    return y


@pytest.mark.parametrize("shape", [(1, 1), (7, 3), (300, 781), (33, 1024), (5, 2049)])
@pytest.mark.parametrize("dtype", DTYPES)
def test_fused_softmax(device: str, dtype: torch.dtype, shape: tuple[int, int]) -> None:
    if device == "cpu":
        pytest.skip("the harness's interpreter cannot run tl.max and tl.sum")
    x = (torch.randn(shape, generator=generator(shape[1])) * 3).to(dtype)
    out = softmax(x.to(device), device)
    ref = torch.softmax(x.double(), dim=1)
    ref_low = torch.softmax(x.float(), dim=1).to(dtype)
    # A row's outputs span many orders of magnitude, so each is checked too.
    assert_close(out, ref, ref_low, ulps=32)


def layer_norm_forward(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float, device: str
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
    """The tutorial's LayerNorm.forward."""
    y = torch.empty_like(x)
    M, N = x.shape
    mean = torch.empty((M,), dtype=torch.float32, device=device)
    rstd = torch.empty((M,), dtype=torch.float32, device=device)
    block = min(65536 // x.element_size(), triton.next_power_of_2(N))
    num_warps = min(max(block // 256, 1), 8)
    kernel_on(_layer_norm_fwd_fused, device)[(M,)](
        x,
        y,
        weight,
        bias,
        mean,
        rstd,
        x.stride(0),
        N,
        eps,
        BLOCK_SIZE=block,
        num_warps=num_warps,
        num_ctas=1,
    )
    return y, mean, rstd, block, num_warps


def layer_norm_backward(
    dy: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    block: int,
    num_warps: int,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """The tutorial's LayerNorm.backward."""
    M, N = x.shape
    group = 64
    if N <= 8192:
        group = 96
    if N <= 4096:
        group = 128
    if N <= 1024:
        group = 256
    locks = torch.zeros(2 * group, dtype=torch.int32, device=device)
    _dw = torch.zeros((group, N), dtype=x.dtype, device=device)
    _db = torch.zeros((group, N), dtype=x.dtype, device=device)
    dw = torch.empty((N,), dtype=weight.dtype, device=device)
    db = torch.empty((N,), dtype=weight.dtype, device=device)
    dx = torch.empty_like(dy)
    kernel_on(_layer_norm_bwd_dx_fused, device)[(M,)](
        dx,
        dy,
        _dw,
        _db,
        x,
        weight,
        mean,
        rstd,
        locks,
        x.stride(0),
        N,
        BLOCK_SIZE_N=block,
        GROUP_SIZE_M=group,
        num_warps=num_warps,
    )
    kernel_on(_layer_norm_bwd_dwdb, device)[(triton.cdiv(N, 128),)](
        _dw,
        _db,
        dw,
        db,
        min(group, M),
        N,
        BLOCK_SIZE_M=32,
        BLOCK_SIZE_N=128,
        num_ctas=1,
    )
    return dx, dw, db, group


def reference(
    x: torch.Tensor, w: torch.Tensor, b: torch.Tensor, dy: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """float64 layer norm, and its gradients."""
    x, w, b, dy = (t.double() for t in (x, w, b, dy))
    mean = x.mean(1, keepdim=True)
    rstd = 1 / torch.sqrt(x.var(1, unbiased=False, keepdim=True) + eps)
    xhat = (x - mean) * rstd
    wdy = w * dy
    c1 = (xhat * wdy).mean(1, keepdim=True)
    c2 = wdy.mean(1, keepdim=True)
    dx = (wdy - (xhat * c1 + c2)) * rstd
    return xhat * w + b, dx, (dy * xhat).sum(0), dy.sum(0), xhat


def grouped_sums(values: torch.Tensor, group: int, dtype: torch.dtype) -> torch.Tensor:
    """The tutorial's two-stage sum, on the CPU: per lock group in `dtype`, rows
    in order, then the groups in float32."""
    partial = torch.zeros((group, values.shape[1]), dtype=dtype)
    for row in range(values.shape[0]):
        partial[row % group] += values[row].to(dtype)
    return partial.float().sum(0).to(dtype)


@pytest.mark.parametrize("shape", [(3, 1), (40, 100), (300, 1000), (130, 4097)])
@pytest.mark.parametrize("dtype", DTYPES)
def test_layer_norm(device: str, dtype: torch.dtype, shape: tuple[int, int]) -> None:
    if device == "cpu":
        pytest.skip("the harness's interpreter cannot run tl.sum")
    M, N = shape
    eps = 1e-5
    g = generator(N)
    x = (-2.3 + 0.5 * torch.randn(shape, generator=g)).to(dtype)
    w = torch.rand((N,), generator=g).to(dtype)
    b = torch.rand((N,), generator=g).to(dtype)
    dy = (0.1 * torch.randn(shape, generator=g)).to(dtype)

    xd, wd, bd, dyd = (t.to(device) for t in (x, w, b, dy))
    y, mean, rstd, block, num_warps = layer_norm_forward(xd, wd, bd, eps, device)
    dx, dw, db, group = layer_norm_backward(dyd, xd, wd, mean, rstd, block, num_warps, device)

    y64, dx64, dw64, db64, xhat64 = reference(x, w, b, dy, eps)
    ln = torch.nn.functional.layer_norm(x.float(), (N,), w.float(), b.float(), eps)
    assert_close(y, y64, ln.to(dtype))
    # dx: the same formula in float32, rounded once, is the same-dtype reference.
    _, dx32, _, _, xhat32 = reference(x.float(), w.float(), b.float(), dy.float(), eps)
    assert_close(dx, dx64, dx32.float().to(dtype))
    # dw, db: the tutorial's own accumulation, partial sums in the input dtype.
    xhat32 = xhat32.float()
    assert_close(dw, dw64, grouped_sums(dy.float() * xhat32, group, dtype))
    assert_close(db, db64, grouped_sums(dy.float(), group, dtype))


def matmul(a: torch.Tensor, b: torch.Tensor, activation: str = "") -> torch.Tensor:
    """The matmul tutorial's host code; the kernel is autotuned over the
    tutorial's configurations for GPUs other than CUDA ones."""
    assert a.shape[1] == b.shape[0], "Incompatible dimensions"
    assert a.is_contiguous(), "Matrix A must be contiguous"
    M, K = a.shape
    K, N = b.shape
    c = torch.empty((M, N), device=a.device, dtype=torch.float16)

    def grid(META: dict[str, int]) -> tuple[int]:
        return (triton.cdiv(M, META["BLOCK_SIZE_M"]) * triton.cdiv(N, META["BLOCK_SIZE_N"]),)

    matmul_kernel[grid](
        a, b, c, M, N, K, a.stride(0), a.stride(1), b.stride(0), b.stride(1), c.stride(0),
        c.stride(1), ACTIVATION=activation,
    )  # fmt: skip
    return c


def leaky_relu(x: torch.Tensor) -> torch.Tensor:
    return torch.where(x >= 0, x, 0.01 * x)


@pytest.mark.parametrize("shape", [(512, 512, 512), (333, 257, 129)])
@pytest.mark.parametrize("activation", ["", "leaky_relu"])
def test_matmul(device: str, shape: tuple[int, int, int], activation: str) -> None:
    if device == "cpu":
        pytest.skip("the tutorial's autotuner launches on the GPU")
    M, N, K = shape
    g = generator(M + N + K)
    a = (torch.rand((M, K), generator=g) - 0.5).half()
    b = (torch.rand((K, N), generator=g) - 0.5).half()
    out = matmul(a.to(device), b.to(device), activation)
    act = leaky_relu if activation else (lambda x: x)
    assert_close(out, act(a.double() @ b.double()), act(a.float() @ b.float()).half())


def attention_forward(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool, sm_scale: float
) -> torch.Tensor:
    """The fused-attention tutorial's forward host code, through its branch for
    GPUs without host tensor descriptors."""
    HEAD_DIM_K = k.shape[-1]
    o = torch.empty_like(q)
    stage = 3 if causal else 1
    M = torch.empty((q.shape[0], q.shape[1], q.shape[2]), device=q.device, dtype=torch.float32)

    def grid(META: dict[str, int]) -> tuple[int, int, int]:
        return (triton.cdiv(q.shape[2], META["BLOCK_M"]), q.shape[0] * q.shape[1], 1)

    _attn_fwd[grid](
        sm_scale, M, q.shape[0], q.shape[1], q, k, v, o, N_CTX=q.shape[2], HEAD_DIM=HEAD_DIM_K,
        FP8_OUTPUT=False, STAGE=stage, warp_specialize=False, IS_HOPPER=is_hopper(),
    )  # fmt: skip
    return o


def attention_reference(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool, sm_scale: float
) -> torch.Tensor:
    """The tutorial's reference, in the inputs' dtype on the CPU."""
    n = q.shape[2]
    p = torch.matmul(q, k.transpose(2, 3)) * sm_scale
    if causal:
        p[:, :, torch.tril(torch.ones((n, n))) == 0] = float("-inf")
    p = torch.softmax(p.float(), dim=-1).to(q.dtype)
    return torch.matmul(p, v)


@pytest.mark.parametrize("n_ctx", [128, 384])
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("causal", [False, True])
def test_fused_attention_forward(device: str, n_ctx: int, head_dim: int, causal: bool) -> None:
    if device == "cpu":
        pytest.skip("the tutorial's autotuner launches on the GPU")
    g = generator(n_ctx + head_dim)
    shape = (1, 2, n_ctx, head_dim)
    q, k, v = ((torch.randn(shape, generator=g) * 0.5).half() for _ in range(3))
    sm_scale = 0.5
    out = attention_forward(q.to(device), k.to(device), v.to(device), causal, sm_scale)
    ref64 = attention_reference(q.double(), k.double(), v.double(), causal, sm_scale)
    assert_close(out, ref64, attention_reference(q, k, v, causal, sm_scale))
