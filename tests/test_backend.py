"""The backend's integration with Triton: discovery, options, the launcher, and
the unmodified vector-add tutorial."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch
import triton
from triton.backends.compiler import GPUTarget, Language

from mtl_triton.compiler import MetalBackend, MetalOptions, NotImplementedYetError
from mtl_triton.driver import MetalDriver, MetalLauncher
from tests.harness import COMPILE_TARGET, assert_exact, generator
from tests.kernels import add_kernel


def test_backend_is_discovered() -> None:
    from triton.backends import backends

    assert backends["metal"].compiler is MetalBackend
    assert backends["metal"].driver is MetalDriver


def test_driver_is_active_exactly_when_mps_is_available() -> None:
    assert MetalDriver.is_active() == torch.backends.mps.is_available()


def test_options_accept_cuda_and_hip_launch_keywords() -> None:
    # Autotune configs in kernels and tutorials pass these; Triton raises
    # KeyError for a launch keyword the options class does not declare.
    options = MetalBackend(COMPILE_TARGET).parse_options(
        {"num_warps": 8, "num_stages": 3, "matrix_instr_nonkdim": 16, "waves_per_eu": 2}
    )
    assert options.num_warps == 8
    assert options.arch == "apple9"


@pytest.mark.parametrize(
    ("bad", "error"),
    [
        # AssertionError, as Triton's other backends raise (test_num_warps_pow2).
        ({"num_warps": 3}, AssertionError),
        ({"num_warps": 64}, ValueError),
        ({"num_ctas": 2}, ValueError),
    ],
)
def test_options_reject_what_metal_cannot_run(bad: dict[str, int], error: type) -> None:
    with pytest.raises(error):
        MetalOptions(**bad)  # type: ignore[arg-type]


def test_gluon_kernels_fail_with_a_clear_error() -> None:
    stages: dict[str, object] = {}
    MetalBackend(COMPILE_TARGET).add_stages(stages, MetalOptions(), Language.GLUON)
    assert list(stages) == ["glir", "ttgir"]
    with pytest.raises(NotImplementedYetError, match="Gluon kernels are not supported"):
        stages["glir"]("", {})  # type: ignore[operator]


def test_autotuner_times_with_the_backend_benchmarker() -> None:
    from mtl_triton.testing import do_bench

    assert MetalDriver().get_benchmarker() is do_bench


def test_fragment_layout_matches_the_device() -> None:
    from mtl_triton.driver import check_fragment_layout

    if not torch.backends.mps.is_available():
        pytest.skip("needs a Metal device")
    check_fragment_layout()


def test_cache_key_names_the_native_build() -> None:
    from mtl_triton.native import native

    key = MetalBackend(COMPILE_TARGET).hash()
    assert native().build_id in key
    assert "msl4.0" in key


# The launcher, with a recording stand-in for the compiled kernel function.


class _Recorder:
    def __init__(self) -> None:
        self.calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def __call__(self, *args: Any, **kwargs: Any) -> None:
        self.calls.append((args, kwargs))


def _launcher(signature: dict[str, str], num_warps: int = 4) -> MetalLauncher:
    src = SimpleNamespace(signature=signature, constexprs={})
    return MetalLauncher(src, SimpleNamespace(num_warps=num_warps, name="k"))


def _launch(launcher: MetalLauncher, grid: tuple[int, int, int], *args: Any) -> _Recorder:
    function = _Recorder()
    launcher(*grid, None, function, None, None, None, None, *args)
    return function


class _FakeMpsTensor:
    device = SimpleNamespace(type="mps")


def test_launcher_binds_non_constexpr_arguments_in_order() -> None:
    launcher = _launcher(
        {"x": "*fp32", "n": "i32", "B": "constexpr", "big": "u32", "h": "fp16", "f": "i1"}
    )
    x = _FakeMpsTensor()
    function = _launch(launcher, (3, 2, 1), x, 10, 1024, 3_000_000_000, 0.5, True)
    ((args, kwargs),) = function.calls
    assert args == (x, 10, 3_000_000_000 - 2**32, 0.5, 1)
    assert kwargs == {
        "threads": (3 * 128, 2, 1),
        "group_size": (128, 1, 1),
        "arg_casts": {1: "int32", 2: "int32", 3: "fp16", 4: "int8"},
    }


def test_launcher_converts_numpy_scalars_and_unwraps_tensor_wrappers() -> None:
    import numpy as np

    # Triton's tests pass numpy scalars, and wrap tensors (TensorWrapper) to
    # reinterpret their dtype; compile_shader takes neither.
    tensor = _FakeMpsTensor()
    launcher = _launcher({"x": "*u32", "n": "i32", "s": "fp32"})
    function = _launch(
        launcher, (1, 1, 1), SimpleNamespace(base=tensor), np.int64(7), np.float32(0.5)
    )
    ((args, _),) = function.calls
    assert args[0] is tensor and args[1:] == (7, 0.5)
    assert type(args[1]) is int and type(args[2]) is float


def test_launcher_skips_empty_grids() -> None:
    function = _launch(_launcher({"x": "*fp32"}), (0, 1, 1), _FakeMpsTensor())
    assert function.calls == []


def test_launcher_rejects_grids_that_would_wrap() -> None:
    # Metal counts threads per grid dimension in 32 bits; a larger grid would
    # silently run only some programs.
    launcher = _launcher({"x": "*fp32"}, num_warps=4)
    with pytest.raises(ValueError, match="32 bits"):
        _launch(launcher, (2**25, 1, 1), _FakeMpsTensor())
    _launch(launcher, (2**25 - 1, 1, 1), _FakeMpsTensor())  # the largest that fits


def test_launcher_rejects_tensors_off_the_gpu() -> None:
    with pytest.raises(ValueError, match="mps device"):
        _launch(_launcher({"x": "*fp32"}), (1, 1, 1), torch.zeros(1))


# The tutorial, as written, on the GPU.


@pytest.mark.gpu
def test_vector_add_tutorial() -> None:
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

    g = generator(0)
    x = torch.rand(98432, generator=g)
    y = torch.rand(98432, generator=g)
    assert_exact(add(x.to(device), y.to(device)), x + y)


@pytest.mark.gpu
def test_kernels_are_ordered_with_torch_operations() -> None:
    # No explicit synchronisation: the kernel is encoded on PyTorch's stream.
    n = 1 << 16
    for i in range(200):
        x = torch.full((n,), float(i), device="mps") * 2
        out = torch.empty_like(x)
        add_kernel[(triton.cdiv(n, 1024),)](x, x, out, n, BLOCK_SIZE=1024)
        total = (out + 1).sum().item()
        assert total == n * (4 * i + 1)


@pytest.mark.gpu
def test_target_is_the_device_family() -> None:
    target = triton.runtime.driver.active.get_current_target()
    assert target == GPUTarget("metal", target.arch, 32)
    assert target.arch in {f"apple{n}" for n in range(7, 12)}


def test_kernel_register_count_follows_the_pipeline_thread_limit() -> None:
    from mtl_triton.driver import kernel_n_regs

    # Full threadgroups: 32 registers per thread; half the threads: twice that.
    assert kernel_n_regs(1024) == 32
    assert kernel_n_regs(512) == 64
    assert kernel_n_regs(384) == 86


def test_get_module_map_resolves_libdevice() -> None:
    from mtl_triton import libdevice

    backend = MetalBackend(COMPILE_TARGET)
    assert backend.get_module_map() == {"triton.language.extra.libdevice": libdevice}


@pytest.mark.gpu
def test_device_properties_answer_the_occupancy_formula() -> None:
    # The fused-softmax tutorial's formula: programs per core from registers.
    from mtl_triton.native import device_info

    props = triton.runtime.driver.active.utils.get_device_properties(0)
    assert props["multiprocessor_count"] == device_info()["core_count"] > 0
    assert props["warpSize"] == 32
    assert props["max_shared_mem"] == device_info()["max_threadgroup_memory"]
    x = torch.zeros(1024, device="mps")
    for num_warps in (4, 8, 16):
        kernel = add_kernel.warmup(x, x, x, 1024, BLOCK_SIZE=1024, num_warps=num_warps, grid=(1,))
        kernel._init_handles()
        occupancy = props["max_num_regs"] // (kernel.n_regs * props["warpSize"] * num_warps)
        threads = kernel.n_max_threads
        expected = props["max_threads_per_sm"] * threads // (1024 * 32 * num_warps)
        assert occupancy == expected > 0


# The check that the installed Triton is the commit mtl_triton._C was built for.


def test_triton_check_accepts_the_commit_the_extension_was_built_for() -> None:
    from mtl_triton.native import check_triton

    check_triton("3.9.0+gitb7ddcf86", "b7ddcf86c095de79527ba3098503e73158bb94bd")


@pytest.mark.parametrize(
    ("installed", "found"),
    [
        ("3.9.0+git12345678", "the installed Triton is 3.9.0+git12345678"),
        ("3.9.0", "the installed Triton is 3.9.0"),  # a release-branch build
        (None, "Triton is not installed"),
    ],
)
def test_triton_check_says_what_to_install(installed: str | None, found: str) -> None:
    from mtl_triton.native import check_triton

    with pytest.raises(ImportError) as e:
        check_triton(installed, "b7ddcf86c095de79527ba3098503e73158bb94bd")
    assert "needs Triton 3.9.0 built from source at commit b7ddcf86 (tag v3.9.0)" in str(e.value)
    assert found in str(e.value) and "README" in str(e.value)


def test_triton_release_matches_the_installed_build() -> None:
    import importlib.metadata

    from mtl_triton.native import TRITON_RELEASE

    assert importlib.metadata.version("triton").split("+")[0] == TRITON_RELEASE
