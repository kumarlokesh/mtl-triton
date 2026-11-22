"""Access to the native extension, mtl_triton._C.

The extension is compiled against one Triton commit (Triton's headers and
libraries, not its Python package), so it refuses to run next to a different
Triton build.
"""

from __future__ import annotations

import functools
from types import ModuleType
from typing import Any


@functools.cache
def native() -> ModuleType:
    try:
        from mtl_triton import _C  # type: ignore[attr-defined]
    except ImportError as e:
        raise ImportError(
            "mtl_triton._C is not built; run `make build-ext` (after `make build-triton`)"
        ) from e
    import importlib.metadata

    # Source builds are versioned "<release>+git<short sha>" in their metadata.
    version = importlib.metadata.version("triton")
    _, _, local = version.partition("+git")
    if not local or not _C.triton_sha.startswith(local[:8]):
        raise ImportError(
            f"mtl_triton._C was built against Triton {_C.triton_sha[:8]}, but Triton "
            f"{version} is installed; rebuild with `make build-ext`"
        )
    module: ModuleType = _C
    return module


@functools.cache
def device_info() -> dict[str, Any]:
    info: dict[str, Any] = native().device_info()
    return info
