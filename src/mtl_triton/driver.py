"""Triton driver for Metal.

The driver is active on an Apple silicon Mac where PyTorch's MPS backend is
available. Kernels take torch tensors on the `mps` device.

A compiled kernel's MSL is compiled by the OS through `torch.mps.compile_shader`
when Triton first loads it, and each launch is encoded on PyTorch's current MPS
stream, so kernels are ordered with torch operations without extra
synchronisation. There is a single device (0) and no stream object.
"""

from __future__ import annotations

import functools
import sys
import warnings
from collections.abc import Callable, Sequence
from typing import Any

from triton.backends.compiler import GPUTarget
from triton.backends.driver import DriverBase

from mtl_triton.compiler import BACKEND_NAME, WARP_SIZE, NotImplementedYetError
from mtl_triton.debug import DebugBuffer
from mtl_triton.native import device_info

MAX_THREADGROUP_MEMORY = 32 * 1024  # bytes, when no device can be queried
# When the GPU's IORegistry entry has no core count (the key is undocumented).
DEFAULT_CORE_COUNT = 8
# Threads one GPU core keeps resident at a time, measured on Apple9 with
# threadgroups of 32 to 1,024 threads.
RESIDENT_THREADS_PER_CORE = 1024
# Register-file size, in 32-bit registers per thread at 1,024 threads, that the
# register counts below are expressed in (see get_device_properties).
_REGS_PER_THREAD_AT_FULL_OCCUPANCY = 32
_THREADS_LIMIT = 1 << 32  # Metal counts threads per grid dimension in 32 bits

# How each scalar parameter type reaches its `constant T&` kernel argument:
# the arg_casts entry for torch.mps.compile_shader (None: its default, which is
# int64 for a Python int and float32 for a Python float), and the bit width of
# unsigned types that are passed as the same-width signed cast.
_SCALAR_BINDING: dict[str, tuple[str | None, int]] = {
    "i1": ("int8", 0),
    "i8": ("int8", 0),
    "i16": ("int16", 0),
    "i32": ("int32", 0),
    "i64": (None, 0),
    "u1": ("int8", 0),
    "u8": ("uint8", 0),
    "u16": ("int16", 16),
    "u32": ("int32", 32),
    "u64": (None, 64),
    "fp16": ("fp16", 0),
    "bf16": ("bf16", 0),
    "fp32": (None, 0),
}

_SCALAR_TYPES = {
    "i1": "bool",
    "i8": "char",
    "i16": "short",
    "i32": "int",
    "i64": "long",
    "u1": "bool",
    "u8": "uchar",
    "u16": "ushort",
    "u32": "uint",
    "u64": "ulong",
    "fp16": "half",
    "bf16": "bfloat",
    "fp32": "float",
}


@functools.cache
def _core_count() -> int:
    cores = int(device_info().get("core_count", 0))
    if cores <= 0:
        warnings.warn(
            "mtl-triton: the GPU core count is not available from the IORegistry; "
            f"reporting multiprocessor_count={DEFAULT_CORE_COUNT}",
            stacklevel=3,
        )
        return DEFAULT_CORE_COUNT
    return cores


# Which two elements of an 8x8 SIMD-group matrix each lane holds, as tl.dot's
# matrix path lays out its operands and accumulators: lane l holds row
# l1 + 2*l2 + 4*l4 and columns 2*l0 + 4*l3 and the next. Apple does not
# document it, so it is measured on the device before such a kernel runs.
def fragment_elements() -> list[tuple[int, int]]:
    elements = []
    for lane in range(32):
        row = ((lane >> 1) & 1) + 2 * ((lane >> 2) & 1) + 4 * ((lane >> 4) & 1)
        col = 2 * (lane & 1) + 4 * ((lane >> 3) & 1)
        elements += [(row, col), (row, col + 1)]
    return elements


_FRAGMENT_PROBE = """#include <metal_stdlib>
using namespace metal;
kernel void probe(device const {t}* m [[buffer(0)]], device int* out [[buffer(1)]],
                  uint lane [[thread_index_in_simdgroup]]) {{
  simdgroup_matrix<{t}, 8, 8> a;
  simdgroup_load(a, m, 8);
  out[lane * 2] = int(float(a.thread_elements()[0]));
  out[lane * 2 + 1] = int(float(a.thread_elements()[1]));
}}"""


@functools.cache
def check_fragment_layout() -> None:
    """Raises if this GPU's SIMD-group matrices hold their elements in other
    lanes than tl.dot's matrix path assumes. Once per process."""
    import torch

    family = device_info()["family"]
    for type_name, dtype in (("float", torch.float32), ("half", torch.float16)):
        library = torch.mps.compile_shader(_FRAGMENT_PROBE.format(t=type_name))
        matrix = torch.arange(64, dtype=torch.float32).to(dtype).to("mps")
        out = torch.zeros(64, dtype=torch.int32, device="mps")
        library.probe(matrix, out, threads=(32, 1, 1), group_size=(32, 1, 1))
        got = [(v // 8, v % 8) for v in out.cpu().tolist()]
        if got != fragment_elements():
            raise NotImplementedYetError(
                f"mtl-triton: tl.dot on SIMD-group matrices is not supported on {family}: "
                f"its {type_name} matrix fragments are laid out differently"
            )


def kernel_n_regs(max_threads_per_threadgroup: int) -> int:
    """The register count reported for a compiled kernel.

    Metal does not report per-kernel register use; it lowers a pipeline's
    thread limit when the kernel needs more registers than a full threadgroup
    can have. The count is chosen so that Triton's occupancy formula,
    `max_num_regs // (n_regs * warpSize * num_warps)`, gives the number of
    programs that fit in one core's resident threads under that limit.
    """
    full = _REGS_PER_THREAD_AT_FULL_OCCUPANCY * 1024
    return -(-full // max(1, max_threads_per_threadgroup))


class MetalUtils:
    def get_device_properties(self, device: int) -> dict[str, Any]:
        """The properties Triton's tutorials and heuristics read.

        `multiprocessor_count` is the number of GPU cores. `max_num_regs` and
        the per-kernel `n_regs` are not Apple GPU registers: they are values
        that make the CUDA occupancy formula answer how many programs fit in
        one core's resident threads (see kernel_n_regs).
        """
        info = device_info()
        return {
            "multiprocessor_count": _core_count(),
            "max_shared_mem": int(info["max_threadgroup_memory"]) or MAX_THREADGROUP_MEMORY,
            "warpSize": WARP_SIZE,
            "max_num_regs": _REGS_PER_THREAD_AT_FULL_OCCUPANCY * RESIDENT_THREADS_PER_CORE,
            "max_threads_per_sm": RESIDENT_THREADS_PER_CORE,
        }

    def load_binary(
        self, name: str, kernel: bytes | str, shared: int, device: int
    ) -> tuple[Any, Any, int, int, int]:
        import torch

        source = kernel.decode("utf-8") if isinstance(kernel, bytes) else kernel
        if "simdgroup_multiply_accumulate" in source:
            check_fragment_layout()
        try:
            library = torch.mps.compile_shader(source)
        except Exception as e:
            raise RuntimeError(
                f"mtl-triton: the Metal compiler rejected the MSL generated for {name!r}; "
                f"this is a bug in mtl-triton.\n{e}"
            ) from e
        function = getattr(library, name)
        if function.thread_execution_width != WARP_SIZE:
            raise RuntimeError(
                f"mtl-triton: {name!r} runs with SIMD-groups of "
                f"{function.thread_execution_width} threads; kernels are compiled for {WARP_SIZE}"
            )
        # The library holds the compiled pipeline. Metal reports no register
        # counts or spills; n_regs is derived from the pipeline's thread limit.
        max_threads = int(function.max_threads_per_threadgroup)
        return library, function, kernel_n_regs(max_threads), 0, max_threads

    def unload_module(self, module: Any) -> None:
        pass


class MetalLauncher:
    """Launches one compiled kernel through its `torch.mps.compile_shader` object.

    Triton calls it with the grid, the stream, the kernel function, metadata,
    launch hooks, and every argument of the @triton.jit function, constexprs
    included; the kernel's parameters are the non-constexpr arguments in order.
    """

    def __init__(self, src: Any, metadata: Any) -> None:
        self.threads_per_program = int(metadata.num_warps) * WARP_SIZE
        self.name = metadata.name
        signature: dict[Any, Any] = dict(src.signature)
        constexprs = set(getattr(src, "constexprs", {}) or {})
        self.params: list[tuple[int, str]] = []
        for index, (key, ty) in enumerate(signature.items()):
            if ty == "constexpr" or key in constexprs or (index,) in constexprs:
                continue
            if not isinstance(ty, str):
                raise NotImplementedYetError(
                    f"mtl-triton: tuple arguments are not supported yet ({key}: {ty})"
                )
            if not ty.startswith("*") and ty not in _SCALAR_BINDING:
                raise NotImplementedYetError(
                    f"mtl-triton: argument {key} of type {ty} is not supported"
                )
            self.params.append((index, ty))
        debug = getattr(metadata, "mtl_debug", None)
        self.debug = DebugBuffer(debug, self.name) if debug else None
        self.arg_casts: dict[int, str] = {}
        for position, (_, ty) in enumerate(self.params):
            if not ty.startswith("*"):
                cast = _SCALAR_BINDING[ty][0]
                if cast is not None:
                    self.arg_casts[position] = cast

    def grid_size(self, grid_x: int, grid_y: int, grid_z: int) -> tuple[int, int, int]:
        threads = (grid_x * self.threads_per_program, grid_y, grid_z)
        for axis, (count, programs) in enumerate(
            zip(threads, (grid_x, grid_y, grid_z), strict=True)
        ):
            if count >= _THREADS_LIMIT:
                raise ValueError(
                    f"mtl-triton: grid dimension {axis} has {programs} programs "
                    f"({count} threads); Metal counts threads per grid dimension in "
                    f"32 bits, so it must stay below {_THREADS_LIMIT}"
                )
        return threads

    def _kernel_args(self, args: Sequence[Any]) -> list[Any]:
        import torch

        values = []
        for index, ty in self.params:
            value = args[index]
            if ty.startswith("*"):
                # triton.reinterpret and Triton's test helpers wrap a tensor
                # (TensorWrapper) to give it another dtype; bind the tensor.
                while not isinstance(value, torch.Tensor) and hasattr(value, "base"):
                    value = value.base
                device = getattr(value, "device", None)
                if getattr(device, "type", None) != "mps":
                    raise ValueError(
                        f"mtl-triton: pointer argument {index} of {self.name!r} must be a "
                        f"tensor on the mps device, got {type(value).__name__}"
                        + (f" on {device}" if device is not None else "")
                    )
            elif ty.startswith("fp") or ty == "bf16":
                value = float(value)  # also numpy scalars, which compile_shader rejects
            else:
                value = int(value)
                bits = _SCALAR_BINDING[ty][1]
                if bits and value >= 1 << (bits - 1):
                    value -= 1 << bits  # unsigned value as the same-width signed bits
            values.append(value)
        return values

    def __call__(
        self,
        grid_x: int,
        grid_y: int,
        grid_z: int,
        stream: Any,
        function: Any,
        packed_metadata: Any,
        launch_metadata: Any,
        enter_hook: Callable[[Any], None] | None,
        exit_hook: Callable[[Any], None] | None,
        *args: Any,
    ) -> None:
        if grid_x * grid_y * grid_z == 0:
            return
        threads = self.grid_size(grid_x, grid_y, grid_z)
        values = self._kernel_args(args)
        if enter_hook is not None:
            enter_hook(launch_metadata)
        if self.debug is not None:
            values.append(self.debug.prepare())
        function(
            *values,
            threads=threads,
            group_size=(self.threads_per_program, 1, 1),
            arg_casts=self.arg_casts or None,
        )
        if exit_hook is not None:
            exit_hook(launch_metadata)
        if self.debug is not None:
            # Printing and asserting kernels are synchronous with the host.
            self.debug.report()


class MetalDriver(DriverBase):  # type: ignore[misc]
    def __init__(self) -> None:
        super().__init__()
        self.utils = MetalUtils()
        self.launcher_cls = MetalLauncher

    @classmethod
    def is_active(cls) -> bool:
        if sys.platform != "darwin":
            return False
        try:
            import torch
        except ImportError:
            return False
        return bool(torch.backends.mps.is_available())

    def get_current_target(self) -> GPUTarget:
        # The highest Apple GPU family the device supports, e.g. "apple9".
        return GPUTarget(BACKEND_NAME, device_info()["family"], WARP_SIZE)

    def get_active_torch_device(self) -> Any:
        import torch

        # Indexed, because tensors report `mps:0` and torch.device("mps") does
        # not compare equal to it; tutorials assert `x.device == DEVICE`.
        return torch.device("mps", self.get_current_device())

    def get_device_interface(self) -> Any:
        import torch

        return torch.mps

    def get_current_device(self) -> int:
        return 0

    def set_current_device(self, device: int) -> None:
        if device != 0:
            raise ValueError(f"Metal has a single device, 0; got {device}")

    def get_current_stream(self, device: int | None = None) -> None:
        return None

    def map_python_to_cpp_type(self, ty: str) -> str:
        if ty.startswith("*"):
            return "device void*"
        try:
            return _SCALAR_TYPES[ty]
        except KeyError:
            raise NotImplementedYetError(
                f"mtl-triton: argument type {ty} is not supported"
            ) from None

    def get_benchmarker(self) -> Callable[..., Any]:
        from mtl_triton.testing import do_bench

        return do_bench

    def get_empty_cache_for_benchmark(self) -> Any:
        import torch

        # Larger than any Apple GPU's last-level cache.
        return torch.empty(256 * 1024 * 1024, dtype=torch.int8, device="mps")

    def clear_cache(self, cache: Any) -> None:
        cache.zero_()
