"""Triton driver for Metal.

The driver is active on an Apple silicon Mac where PyTorch's MPS backend is
available. Kernels take torch tensors on the `mps` device.

A compiled kernel's MSL is compiled by the OS through `torch.mps.compile_shader`
when Triton first loads it, and each launch is encoded on PyTorch's current MPS
stream, so kernels are ordered with torch operations without extra
synchronisation. There is a single device (0) and no stream object.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Sequence
from typing import Any

from triton.backends.compiler import GPUTarget
from triton.backends.driver import DriverBase

from mtl_triton.compiler import BACKEND_NAME, WARP_SIZE, NotImplementedYetError
from mtl_triton.native import device_info

MAX_THREADGROUP_MEMORY = 32 * 1024  # bytes, when no device can be queried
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


class MetalUtils:
    def get_device_properties(self, device: int) -> dict[str, Any]:
        info = device_info()
        return {
            "max_shared_mem": int(info["max_threadgroup_memory"]) or MAX_THREADGROUP_MEMORY,
            "warpSize": WARP_SIZE,
        }

    def load_binary(
        self, name: str, kernel: bytes | str, shared: int, device: int
    ) -> tuple[Any, Any, int, int, int]:
        import torch

        source = kernel.decode("utf-8") if isinstance(kernel, bytes) else kernel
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
        # The library holds the compiled pipeline; registers and spills are not reported.
        return library, function, 0, 0, int(function.max_threads_per_threadgroup)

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
        function(
            *values,
            threads=threads,
            group_size=(self.threads_per_program, 1, 1),
            arg_casts=self.arg_casts or None,
        )
        if exit_hook is not None:
            exit_hook(launch_metadata)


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
        from triton.testing import do_bench

        return do_bench  # type: ignore[no-any-return]

    def get_empty_cache_for_benchmark(self) -> Any:
        import torch

        # Larger than any Apple GPU's last-level cache.
        return torch.empty(256 * 1024 * 1024, dtype=torch.int8, device="mps")

    def clear_cache(self, cache: Any) -> None:
        cache.zero_()
