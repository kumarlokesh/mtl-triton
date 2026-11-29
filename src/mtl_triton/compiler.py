"""Triton compiler backend for Metal.

Triton imports this module through the `triton.backends` entry point named
`metal` and uses the single concrete `BaseBackend` subclass defined here.

The stages are:

- ttir: Triton's own TTIR passes.
- ttgir: Triton's own TTGIR passes, for 32-thread SIMD-groups and no
  asynchronous copies (Metal has none to pipeline).
- msl: mtl_triton._C lowers the TTGIR text to LLVM dialect through Triton's
  shared TritonGPU-to-LLVM patterns and prints it as Metal Shading Language.

The MSL is compiled by the OS when the kernel is first loaded (driver.py).
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import os
import subprocess
from collections.abc import Callable
from types import ModuleType
from typing import Any

from triton.backends.compiler import BaseBackend, GPUTarget, Language

from mtl_triton import __version__
from mtl_triton.native import native

BACKEND_NAME = "metal"
WARP_SIZE = 32  # SIMD-group width of Apple GPUs
MAX_THREADS_PER_THREADGROUP = 1024
# torch.mps.compile_shader compiles with MSL 4.0 on macOS 26 and later.
MSL_VERSION = "4.0"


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
    # fp32 dots are computed with fp32 products and accumulation, which meets
    # every precision Triton can request.
    allowed_dot_input_precisions: tuple[str, ...] = ("ieee", "tf32", "tf32x3", "bf16x3", "bf16x6")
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
            # AssertionError, as Triton's other backends raise (with `assert`,
            # which this keeps under `python -O`).
            raise AssertionError(f"num_warps must be a power of 2, got {self.num_warps}")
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


def _min_dot_size(*_args: Any, **_kwargs: Any) -> tuple[int, int, int]:
    # Dots that do not fit SIMD-group matrices take the FMA path, which
    # handles any shape.
    return (1, 1, 1)


class MetalBackend(BaseBackend):  # type: ignore[misc]
    binary_ext = "msl"

    @staticmethod
    def supports_target(target: GPUTarget) -> bool:
        return bool(target.backend == BACKEND_NAME)

    def __init__(self, target: GPUTarget) -> None:
        super().__init__(target)

    @functools.cache  # noqa: B019 - one backend object per target
    def hash(self) -> str:
        # Everything that changes the MSL, or the GPU code the OS compiles it to.
        fast_math = int(bool(os.environ.get("PYTORCH_MPS_FAST_MATH")))
        return (
            f"{self.target}-mtl_triton-{__version__}-{native().build_id}"
            f"-msl{MSL_VERSION}-macos{_macos_build()}-fastmath{fast_math}"
        )

    def parse_options(self, options: dict[str, Any]) -> MetalOptions:
        fields = {f.name for f in dataclasses.fields(MetalOptions)}
        args = {k: v for k, v in options.items() if k in fields and v is not None}
        args["arch"] = self.target.arch
        # As in Triton's own backends: the knob can force fusion off.
        from triton import knobs

        args["enable_fp_fusion"] = knobs.language.fp_fusion_enabled(args.get("enable_fp_fusion"))
        if "extern_libs" in args:
            args["extern_libs"] = tuple(dict(args["extern_libs"]).items())
        return MetalOptions(**args)

    def pack_metadata(self, metadata: Any) -> tuple[int, int, int]:
        return (metadata.num_warps, metadata.num_ctas, metadata.shared)

    def get_codegen_implementation(self, options: MetalOptions) -> dict[str, Callable[..., Any]]:
        return {"min_dot_size": _min_dot_size}

    def get_module_map(self) -> dict[str, ModuleType]:
        from mtl_triton import libdevice

        return {"triton.language.extra.libdevice": libdevice}

    def load_dialects(self, context: Any) -> None:
        pass

    def add_stages(self, stages: dict[str, Any], options: MetalOptions, language: Language) -> None:
        # Triton starts at the stage named after the source: "ttir" for
        # @triton.jit kernels, "glir" for Gluon kernels.
        if language == Language.GLUON:
            stages["glir"] = self._gluon_not_supported
            stages["ttgir"] = self._gluon_not_supported
            return
        stages["ttir"] = lambda src, metadata: make_ttir(src, metadata, options)
        stages["ttgir"] = lambda src, metadata: make_ttgir(src, metadata, options)
        stages["msl"] = lambda src, metadata: make_msl(src, metadata, options)

    @staticmethod
    def _gluon_not_supported(src: Any, metadata: dict[str, Any]) -> str:
        raise NotImplementedYetError("mtl-triton: Gluon kernels are not supported")


@functools.cache
def _macos_build() -> str:
    # The OS build, e.g. "27C52": the runtime Metal compiler ships with the OS.
    try:
        out = subprocess.run(
            ["sysctl", "-n", "kern.osversion"], capture_output=True, text=True, check=True
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return os.uname().release


def make_ttir(mod: Any, metadata: dict[str, Any], options: MetalOptions) -> Any:
    from triton._C.libtriton import ir, passes

    pm = ir.pass_manager(mod.context)
    pm.enable_debug()
    passes.common.add_inliner(pm)
    passes.ttir.add_rewrite_tensor_descriptor_to_pointer(pm)
    passes.common.add_canonicalizer(pm)
    passes.ttir.add_combine(pm)
    passes.ttir.add_reorder_broadcast(pm)
    passes.common.add_cse(pm)
    passes.ttir.add_triton_licm(pm)
    passes.common.add_symbol_dce(pm)
    passes.ttir.add_loop_unroll(pm)
    pm.run(mod, "make_ttir")
    return mod


def make_ttgir(mod: Any, metadata: dict[str, Any], options: MetalOptions) -> Any:
    from triton._C.libtriton import ir, passes

    pm = ir.pass_manager(mod.context)
    pm.enable_debug()
    passes.ttir.add_convert_to_ttgpuir(
        pm, f"{BACKEND_NAME}:{options.arch}", options.num_warps, WARP_SIZE, options.num_ctas
    )
    passes.ttgpuir.add_coalesce(pm)
    passes.ttgpuir.add_remove_layout_conversions(pm)
    passes.ttgpuir.add_optimize_thread_locality(pm)
    passes.ttgpuir.add_remove_layout_conversions(pm)
    passes.ttgpuir.add_fuse_nested_loops(pm)
    passes.common.add_canonicalizer(pm)
    passes.ttir.add_triton_licm(pm)
    passes.common.add_canonicalizer(pm)
    passes.ttgpuir.add_reduce_data_duplication(pm)
    passes.common.add_canonicalizer(pm)
    passes.common.add_cse(pm)
    passes.common.add_symbol_dce(pm)
    pm.run(mod, "make_ttgir")
    return mod


def make_msl(mod: Any, metadata: dict[str, Any], options: MetalOptions) -> bytes:
    # The module crosses into the extension as text: the extension has its own
    # copy of MLIR, so IR objects cannot be shared with libtriton.
    result = native().compile_ttgir(str(mod), enable_fp_fusion=options.enable_fp_fusion)
    if not result["ok"]:
        error: str = result["error"].removeprefix("mtl-triton: ")
        if result["unsupported"]:
            raise NotImplementedYetError(f"mtl-triton: {error}")
        raise RuntimeError(f"mtl-triton: compiling to MSL failed: {error}")
    metadata["name"] = result["name"]
    metadata["shared"] = result["shared"]
    # Print formats and assert messages, for the launcher (mtl_triton.debug).
    debug = result["debug"]
    metadata["mtl_debug"] = (
        None
        if debug is None
        else {
            "formats": [list(f) for f in debug["formats"]],
            "asserts": [list(a) for a in debug["asserts"]],
        }
    )
    msl: str = result["msl"]
    return msl.encode("utf-8")
