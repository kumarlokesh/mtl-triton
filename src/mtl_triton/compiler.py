"""Triton compiler backend for Metal.

Triton imports this module through the `triton.backends` entry point named
`metal` and uses the single concrete `BaseBackend` subclass defined here.

Lowering to Metal is not implemented yet: the first compilation stage raises
`NotImplementedError`, so a kernel launch reaches this backend and stops with a
clear error instead of failing somewhere inside Triton.
"""

from __future__ import annotations

import dataclasses
import hashlib
from collections.abc import Callable
from types import ModuleType
from typing import Any

from triton.backends.compiler import BaseBackend, GPUTarget, Language

from mtl_triton import __version__

BACKEND_NAME = "metal"
WARP_SIZE = 32  # SIMD-group width of Apple GPUs
MAX_THREADS_PER_THREADGROUP = 1024


class NotImplementedYetError(NotImplementedError):
    """A Triton feature this backend does not support yet."""


@dataclasses.dataclass(frozen=True)
class MetalOptions:
    num_warps: int = 4
    num_ctas: int = 1
    # Accepted and ignored: Metal has no asynchronous global-to-threadgroup
    # copy to pipeline, and kernels and tutorials pass num_stages routinely.
    num_stages: int = 1
    extern_libs: tuple[tuple[str, str], ...] | None = None
    debug: bool = False
    sanitize_overflow: bool = True
    arch: str | None = None
    # Triton reads the warp size from the compiled kernel's metadata.
    warp_size: int = WARP_SIZE
    # Apple GPUs have no fp8 types.
    supported_fp8_dtypes: tuple[str, ...] = ()
    deprecated_fp8_dot_operand_dtypes: tuple[str, ...] = ()
    default_dot_input_precision: str = "ieee"
    allowed_dot_input_precisions: tuple[str, ...] = ("ieee",)
    enable_fp_fusion: bool = True
    launch_cooperative_grid: bool = False
    max_num_imprecise_acc_default: int = 0
    backend_name: str = BACKEND_NAME
    instrumentation_mode: str = ""
    # Triton's JIT passes this on every launch (the floating-point sanitizer
    # knob); the sanitizer is not supported here, so it is accepted and ignored.
    fpsan_homomorphic_casts: bool = False
    # Options of the CUDA and HIP backends that kernels and autotune configs
    # pass as launch keywords. Triton rejects a keyword that is not a field
    # here, so these are accepted and ignored.
    maxnreg: int | None = None
    waves_per_eu: int = 0
    matrix_instr_nonkdim: int = 0
    kpack: int = 1

    def __post_init__(self) -> None:
        if self.num_warps <= 0 or self.num_warps & (self.num_warps - 1):
            raise ValueError(f"num_warps must be a power of 2, got {self.num_warps}")
        if self.num_warps * WARP_SIZE > MAX_THREADS_PER_THREADGROUP:
            raise ValueError(
                f"num_warps={self.num_warps} gives {self.num_warps * WARP_SIZE} threads per "
                f"program; Metal allows at most {MAX_THREADS_PER_THREADGROUP} per threadgroup"
            )
        if self.num_ctas != 1:
            raise ValueError(f"num_ctas must be 1 on Metal, got {self.num_ctas}")

    def hash(self) -> str:
        key = "_".join(f"{name}-{value}" for name, value in self.__dict__.items())
        return hashlib.sha256(key.encode("utf-8")).hexdigest()


def _dot_not_supported(*_args: Any, **_kwargs: Any) -> tuple[int, int, int]:
    raise NotImplementedYetError("mtl-triton: tl.dot is not supported yet")


class MetalBackend(BaseBackend):  # type: ignore[misc]
    binary_ext = "msl"

    @staticmethod
    def supports_target(target: GPUTarget) -> bool:
        return bool(target.backend == BACKEND_NAME)

    def __init__(self, target: GPUTarget) -> None:
        super().__init__(target)

    def hash(self) -> str:
        return f"{self.target}-mtl_triton-{__version__}"

    def parse_options(self, options: dict[str, Any]) -> MetalOptions:
        fields = {f.name for f in dataclasses.fields(MetalOptions)}
        args = {k: v for k, v in options.items() if k in fields and v is not None}
        args["arch"] = self.target.arch
        if "extern_libs" in args:
            args["extern_libs"] = tuple(dict(args["extern_libs"]).items())
        return MetalOptions(**args)

    def pack_metadata(self, metadata: Any) -> tuple[int, int, int]:
        return (metadata.num_warps, metadata.num_ctas, metadata.shared)

    def get_codegen_implementation(self, options: MetalOptions) -> dict[str, Callable[..., Any]]:
        return {"min_dot_size": _dot_not_supported}

    def get_module_map(self) -> dict[str, ModuleType]:
        return {}

    def load_dialects(self, context: Any) -> None:
        pass

    def add_stages(self, stages: dict[str, Any], options: MetalOptions, language: Language) -> None:
        # Triton starts at the stage named after the source: "ttir" for
        # @triton.jit kernels, "glir" for Gluon kernels.
        if language == Language.GLUON:
            stages["glir"] = self._gluon_not_supported
            stages["ttgir"] = self._gluon_not_supported
            return
        stages["ttir"] = self._lowering_not_implemented
        stages["ttgir"] = self._lowering_not_implemented

    @staticmethod
    def _lowering_not_implemented(src: Any, metadata: dict[str, Any]) -> str:
        raise NotImplementedYetError("mtl-triton: lowering to Metal is not implemented yet")

    @staticmethod
    def _gluon_not_supported(src: Any, metadata: dict[str, Any]) -> str:
        raise NotImplementedYetError("mtl-triton: Gluon kernels are not supported")
