"""Shared test helpers: devices, the interpreter oracle, compilation, and the
correctness rules (CPU reference; exact for integers and booleans; for floats,
the error of a same-dtype CPU reference with a per-dtype floor).

Each kernel test is written once and takes a `device`:

- "cpu" runs the kernel under Triton's interpreter. It checks the test and its
  reference independently of this backend, so it runs in CI (host tier).
- "mps" runs the compiled kernel on the GPU (gpu tier, never in CI).
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

DEVICES = [
    pytest.param("cpu", id="interpreter"),
    pytest.param("mps", id="mps", marks=pytest.mark.gpu),
]

# Compile-only target: an Apple9 GPU, the oldest family the GPU tier runs on.
COMPILE_TARGET = GPUTarget("metal", "apple9", 32)

FLOORS = {torch.float16: 1e-3, torch.bfloat16: 8e-3, torch.float32: 2e-6}


def kernel_on(kernel: Any, device: str) -> Any:
    """The @triton.jit function itself for "mps"; an interpreted copy for "cpu"."""
    if device == "cpu":
        from triton.runtime.interpreter import InterpretedFunction

        return InterpretedFunction(kernel.fn)
    return kernel


def generator(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def assert_exact(out: torch.Tensor, ref: torch.Tensor) -> None:
    out = out.cpu()
    assert out.dtype == ref.dtype
    mismatches = (out != ref).nonzero()
    assert torch.equal(out, ref), (
        f"{len(mismatches)} mismatches, first at {mismatches[:5].tolist()}"
    )


def ulp(x: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """The spacing of `dtype` at |x|, as float64 (that of the smallest normal
    below it)."""
    finfo = torch.finfo(dtype)
    magnitude = x.double().abs().clamp(min=finfo.tiny)
    return torch.exp2(torch.floor(torch.log2(magnitude))) * finfo.eps


def assert_close(
    out: torch.Tensor, ref32: torch.Tensor, ref_low: torch.Tensor, ulps: int | None = None
) -> None:
    """err(kernel) <= 2 * err(ref_low) + floor[dtype], measured against ref32.

    NaN positions, and infinities with their sign, must match exactly.

    With `ulps`, each element is also checked on its own:
    |out - ref32| <= 2 |ref_low - ref32| + ulps units in the last place of the
    output dtype at ref32. The rule above is set by the largest elements, so it
    cannot see an error in an element orders of magnitude smaller. Use it for
    outputs computed without cancellation whose elements span a wide range,
    such as softmax.
    """
    floor = FLOORS[out.dtype]
    out32, ref32, low32 = out.cpu().float(), ref32.float(), ref_low.float()
    assert torch.equal(torch.isnan(out32), torch.isnan(ref32)), "NaN positions differ"
    inf = torch.isinf(ref32)
    assert torch.equal(torch.isinf(out32), inf), "infinity positions differ"
    assert torch.equal(out32[inf], ref32[inf]), "infinity signs differ"
    finite = torch.isfinite(ref32)
    if not finite.any():
        return
    err_kernel = (out32 - ref32)[finite].abs().max().item()
    err_low = (low32 - ref32)[finite].abs().max().item()
    bound = 2 * err_low + floor
    assert err_kernel <= bound, f"error {err_kernel:.3g} > bound {bound:.3g} ({out.dtype})"
    if ulps is None:
        return
    ref64 = ref32.double()[finite]
    excess = (out32.double()[finite] - ref64).abs() - 2 * (low32.double()[finite] - ref64).abs()
    allowed = ulps * ulp(ref64, out.dtype)
    bad = excess > allowed
    if bad.any():
        worst = int((excess / allowed).argmax())
        raise AssertionError(
            f"{int(bad.sum())} elements exceed {ulps} ulps; worst {out32[finite][worst]:.6g} "
            f"against {ref64[worst]:.6g} ({out.dtype})"
        )


def compile_msl(
    kernel: Any, signature: dict[str, str], constexprs: dict[str, Any], num_warps: int = 4
) -> str:
    """Compile through Triton's front end and this backend's stages, to MSL."""
    src = ASTSource(fn=kernel, signature=signature, constexprs=constexprs)
    compiled = triton.compile(src, target=COMPILE_TARGET, options={"num_warps": num_warps})
    msl = compiled.asm["msl"]
    return msl.decode("utf-8") if isinstance(msl, bytes) else str(msl)


def xcrun_metal_available() -> bool:
    if shutil.which("xcrun") is None:
        return False
    return subprocess.run(["xcrun", "metal", "--version"], capture_output=True).returncode == 0


def metal_compile(msl: str, tmp_path: Path) -> None:
    """Compile MSL with the GPU tier's compiler when a Metal device is present
    (torch.mps.compile_shader, MSL 4.0), and with the offline compiler otherwise."""
    if torch.backends.mps.is_available():
        torch.mps.compile_shader(msl)
        return
    source = tmp_path / "kernel.metal"
    source.write_text(msl)
    result = subprocess.run(
        [
            "xcrun",
            "-sdk",
            "macosx",
            "metal",
            "-std=metal4.0",
            "-c",
            str(source),
            "-o",
            str(tmp_path / "kernel.air"),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, f"xcrun metal failed:\n{result.stderr}\n--- MSL ---\n{msl}"
