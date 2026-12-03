"""Wheel build hook: the wheel holds mtl_triton._C, built for Python's stable
ABI (3.12+) and macOS 26 on Apple silicon, so it is tagged for exactly that."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from hatchling.builders.hooks.plugin.interface import BuildHookInterface

TAG = "cp312-abi3-macosx_26_0_arm64"


class CustomBuildHook(BuildHookInterface):
    def initialize(self, version: str, build_data: dict[str, Any]) -> None:
        # An editable install (`uv sync`) points at src/, where the extension
        # appears once `make build-ext` has run, which is after the sync.
        if self.target_name != "wheel" or version == "editable":
            return
        if not (Path(self.root) / "src" / "mtl_triton" / "_C.abi3.so").exists():
            raise RuntimeError("mtl_triton/_C.abi3.so is not built; run `make build-ext`")
        build_data["pure_python"] = False
        build_data["tag"] = TAG
