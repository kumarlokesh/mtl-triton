"""Checks that the environment matches the pinned versions and test tiers.

These run in the host tier, so a wrong environment fails `make test` before any
kernel test can give a misleading result.
"""

from __future__ import annotations

import importlib.metadata
import shutil
import subprocess

import pytest

TRITON_VERSION = "3.9.0"
TRITON_SHORT_SHA = "b7ddcf86"  # tag v3.9.0, as in scripts/build_triton.sh
TORCH_VERSION = "2.14.1"


def test_triton_is_the_pinned_source_build() -> None:
    version = importlib.metadata.version("triton")
    assert version.startswith(f"{TRITON_VERSION}+git{TRITON_SHORT_SHA}"), (
        f"triton {version} installed; run `make build-triton`"
    )


def test_torch_is_pinned() -> None:
    assert importlib.metadata.version("torch") == TORCH_VERSION


def test_in_tree_backends_are_inactive() -> None:
    from triton.backends import backends

    assert {"nvidia", "amd"} <= set(backends)
    assert not backends["nvidia"].driver.is_active()
    assert not backends["amd"].driver.is_active()


def _xcrun_metal_available() -> bool:
    if shutil.which("xcrun") is None:
        return False
    result = subprocess.run(["xcrun", "metal", "--version"], capture_output=True)
    return result.returncode == 0


def test_compile_tier_has_a_compiler() -> None:
    """Fail, never skip, when no Metal compiler is available."""
    import torch

    if not (torch.backends.mps.is_available() or _xcrun_metal_available()):
        pytest.fail(
            "no Metal compiler: this machine has no Metal device and no `xcrun metal`; "
            "install Xcode, then run `xcodebuild -downloadComponent MetalToolchain`"
        )


@pytest.mark.gpu
def test_mps_runs() -> None:
    import torch

    x = torch.arange(1024, dtype=torch.float32, device="mps")
    assert torch.equal((x * 2).cpu(), torch.arange(1024, dtype=torch.float32) * 2)
