"""Print the environment report embedded in every result and conformance file.

A field that cannot be determined is null, never guessed.

Usage: python scripts/env_report.py > env.json
"""

from __future__ import annotations

import importlib.metadata
import json
import os
import platform
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent


def run(*cmd: str, cwd: Path | None = None) -> str | None:
    """Return a command's stripped stdout, or None if it fails or is missing."""
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=60, cwd=cwd, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip()


def package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def gpu_info() -> dict[str, Any]:
    raw = run("system_profiler", "SPDisplaysDataType", "-json")
    gpus = json.loads(raw).get("SPDisplaysDataType", []) if raw else []
    gpu = gpus[0] if gpus else {}
    cores = gpu.get("sppci_cores")
    return {
        "gpu_name": gpu.get("sppci_model"),
        "gpu_cores": int(cores) if isinstance(cores, str) and cores.isdigit() else None,
        # e.g. "spdisplays_metal4" -> "Metal 4"
        "metal_support": re.sub(
            r"^spdisplays_metal(\d+)$", r"Metal \1", str(gpu.get("spdisplays_mtlgpufamilysupport"))
        )
        if gpu.get("spdisplays_mtlgpufamilysupport")
        else None,
    }


def power_info() -> dict[str, Any]:
    batt = run("pmset", "-g", "batt") or ""
    match = re.search(r"Now drawing from '([^']+)'", batt)
    settings = run("pmset", "-g") or ""
    # Recent macOS: `powermode` (0 automatic, 1 low power, 2 high power);
    # older releases: `lowpowermode` (0 or 1).
    mode = re.search(r"^\s*powermode\s+(\d)", settings, re.MULTILINE)
    legacy = re.search(r"^\s*lowpowermode\s+(\d)", settings, re.MULTILINE)
    power_mode = int(mode.group(1)) if mode else None
    if power_mode is not None:
        low_power: bool | None = power_mode == 1
    else:
        low_power = bool(int(legacy.group(1))) if legacy else None
    return {
        "power_source": match.group(1) if match else None,
        "power_mode": power_mode,
        "low_power_mode": low_power,
    }


def xcode_info() -> dict[str, Any]:
    xcodebuild = run("xcodebuild", "-version")
    metal = run("xcrun", "metal", "--version")
    return {
        "developer_dir": run("xcode-select", "-p"),
        "xcode_version": xcodebuild.splitlines()[0] if xcodebuild else None,
        "metal_compiler_version": metal.splitlines()[0] if metal else None,
    }


def triton_info() -> dict[str, Any]:
    version = package_version("triton")
    sha = run("git", "rev-parse", "HEAD", cwd=ROOT / ".build" / "triton")
    if sha is None and version and "+git" in version:
        sha = version.split("+git", 1)[1]  # short SHA from the wheel's local version
    return {"triton": version, "triton_git_sha": sha}


def native_info() -> dict[str, Any]:
    # The highest MTLGPUFamilyApple* (through the Metal API) and the extension's
    # build id; None when mtl_triton._C is not built.
    try:
        from mtl_triton.native import device_info, native

        return {
            "gpu_family": device_info()["family"] or None,
            "mtl_triton_build_id": native().build_id,
        }
    except ImportError:
        return {"gpu_family": None, "mtl_triton_build_id": None}


def project_info() -> dict[str, Any]:
    status = run("git", "status", "--porcelain", "--untracked-files=no", cwd=ROOT)
    return {
        "mtl_triton_version": package_version("mtl-triton"),
        "mtl_triton_git_sha": run("git", "rev-parse", "HEAD", cwd=ROOT),
        "dirty": bool(status) if status is not None else None,
    }


def report() -> dict[str, Any]:
    return {
        "macos_version": run("sw_vers", "-productVersion"),
        "macos_build": run("sw_vers", "-buildVersion"),
        "chip": run("sysctl", "-n", "machdep.cpu.brand_string"),
        **gpu_info(),
        **native_info(),
        **xcode_info(),
        **power_info(),
        "python": platform.python_version(),
        "torch": package_version("torch"),
        **triton_info(),
        "pytorch_mps_fast_math": os.environ.get("PYTORCH_MPS_FAST_MATH"),
        **project_info(),
    }


if __name__ == "__main__":
    json.dump(report(), sys.stdout, indent=2)
    sys.stdout.write("\n")
