"""The backend skeleton: discovery, options, and where compilation stops."""

from __future__ import annotations

import traceback

import pytest
import torch
import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget, Language
from triton.compiler import ASTSource

from mtl_triton.compiler import MetalBackend, MetalOptions, NotImplementedYetError
from mtl_triton.driver import MetalDriver

TARGET = GPUTarget("metal", "apple", 32)


# From Triton's python/tutorials/01-vector-add.py at v3.9.0 (MIT License),
# unchanged apart from the comments.
@triton.jit
def add_kernel(x_ptr, y_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    output = x + y
    tl.store(output_ptr + offsets, output, mask=mask)


@triton.jit
def dot_kernel(a_ptr, b_ptr, c_ptr, N: tl.constexpr):
    idx = tl.arange(0, N)
    a = tl.load(a_ptr + idx[:, None] * N + idx[None, :])
    b = tl.load(b_ptr + idx[:, None] * N + idx[None, :])
    tl.store(c_ptr + idx[:, None] * N + idx[None, :], tl.dot(a, b))


ADD_SIGNATURE = {
    "x_ptr": "*fp32",
    "y_ptr": "*fp32",
    "output_ptr": "*fp32",
    "n_elements": "i32",
    "BLOCK_SIZE": "constexpr",
}


def _raised_in_mtl_triton(exc: BaseException) -> bool:
    frames = traceback.extract_tb(exc.__traceback__)
    return bool(frames) and "mtl_triton" in frames[-1].filename


def test_backend_is_discovered() -> None:
    from triton.backends import backends

    assert backends["metal"].compiler is MetalBackend
    assert backends["metal"].driver is MetalDriver


def test_driver_is_active_exactly_when_mps_is_available() -> None:
    assert MetalDriver.is_active() == torch.backends.mps.is_available()


def test_options_accept_cuda_and_hip_launch_keywords() -> None:
    # Autotune configs in kernels and tutorials pass these; Triton raises
    # KeyError for a launch keyword the options class does not declare.
    options = MetalBackend(TARGET).parse_options(
        {"num_warps": 8, "num_stages": 3, "matrix_instr_nonkdim": 16, "waves_per_eu": 2}
    )
    assert options.num_warps == 8
    assert options.arch == "apple"


@pytest.mark.parametrize(
    "bad",
    [{"num_warps": 3}, {"num_warps": 64}, {"num_ctas": 2}],
)
def test_options_reject_what_metal_cannot_run(bad: dict[str, int]) -> None:
    with pytest.raises(ValueError):
        MetalOptions(**bad)  # type: ignore[arg-type]


def test_compilation_stops_at_the_backend() -> None:
    src = ASTSource(fn=add_kernel, signature=ADD_SIGNATURE, constexprs={"BLOCK_SIZE": 1024})
    with pytest.raises(
        NotImplementedYetError, match="lowering to Metal is not implemented yet"
    ) as e:
        triton.compile(src, target=TARGET)
    assert _raised_in_mtl_triton(e.value)


def test_gluon_kernels_fail_with_a_clear_error() -> None:
    stages: dict[str, object] = {}
    MetalBackend(TARGET).add_stages(stages, MetalOptions(), Language.GLUON)
    assert list(stages) == ["glir", "ttgir"]
    with pytest.raises(NotImplementedYetError, match="Gluon kernels are not supported"):
        stages["glir"]("", {})  # type: ignore[operator]


def test_dot_fails_with_a_clear_error() -> None:
    src = ASTSource(
        fn=dot_kernel,
        signature={"a_ptr": "*fp32", "b_ptr": "*fp32", "c_ptr": "*fp32", "N": "constexpr"},
        constexprs={"N": 16},
    )
    with pytest.raises(Exception, match="tl.dot is not supported yet"):
        triton.compile(src, target=TARGET)


@pytest.mark.gpu
def test_vector_add_tutorial_reaches_the_backend() -> None:
    # The tutorial's setup and wrapper; its `grid` lambda is written as a def.
    device = triton.runtime.driver.active.get_active_torch_device()
    assert device == torch.device("mps", 0)

    def add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        output = torch.empty_like(x)
        assert x.device == device and y.device == device and output.device == device
        n_elements = output.numel()

        def grid(meta: dict[str, int]) -> tuple[int]:
            return (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)

        add_kernel[grid](x, y, output, n_elements, BLOCK_SIZE=1024)
        return output

    x = torch.rand(98432, device=device)
    y = torch.rand(98432, device=device)
    with pytest.raises(
        NotImplementedYetError, match="lowering to Metal is not implemented yet"
    ) as e:
        add(x, y)
    assert _raised_in_mtl_triton(e.value)
