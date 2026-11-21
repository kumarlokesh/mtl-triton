"""Triton driver for Metal.

The driver is active on an Apple silicon Mac where PyTorch's MPS backend is
available. Kernels take torch tensors on the `mps` device and will run on
PyTorch's own MPS stream, so there is a single device (0) and no stream object.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from typing import Any

from triton.backends.compiler import GPUTarget
from triton.backends.driver import DriverBase

from mtl_triton.compiler import BACKEND_NAME, WARP_SIZE, NotImplementedYetError

# Placeholder until the backend queries the GPU family through the Metal API.
ARCH = "apple"
MAX_THREADGROUP_MEMORY = 32 * 1024  # bytes, Apple silicon GPUs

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
        return {
            "max_shared_mem": MAX_THREADGROUP_MEMORY,
            "warpSize": WARP_SIZE,
        }

    def load_binary(self, name: str, kernel: bytes, shared: int, device: int) -> Any:
        raise NotImplementedYetError("mtl-triton: loading compiled kernels is not implemented yet")

    def unload_module(self, module: Any) -> None:
        pass


class MetalLauncher:
    def __init__(self, src: Any, metadata: Any) -> None:
        raise NotImplementedYetError("mtl-triton: launching kernels is not implemented yet")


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
        return GPUTarget(BACKEND_NAME, ARCH, WARP_SIZE)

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
