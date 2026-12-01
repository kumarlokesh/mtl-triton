"""Access to the native extension, mtl_triton._C.

The extension is compiled against one Triton commit (Triton's headers and
libraries, not its Python package), so it refuses to run next to a different
Triton build.
"""

from __future__ import annotations

import functools
import importlib.metadata
from types import ModuleType
from typing import Any

from mtl_triton import __version__

# The Triton release mtl_triton._C is built against; its commit is _C.triton_sha.
TRITON_RELEASE = "3.9.0"


def check_triton(installed: str | None, built_sha: str) -> None:
    """Raise ImportError unless `installed` (Triton's package version, None when
    it is missing) is a source build of the commit `built_sha`. Source builds
    are versioned "<release>+git<short sha>"."""
    _, _, local = (installed or "").partition("+git")
    if local and built_sha.startswith(local[:8]):
        return
    found = f"the installed Triton is {installed}" if installed else "Triton is not installed"
    raise ImportError(
        f"mtl-triton {__version__} needs Triton {TRITON_RELEASE} built from source at commit "
        f'{built_sha[:8]} (tag v{TRITON_RELEASE}); {found}. See "Install" in mtl-triton\'s '
        "README. (In a development checkout, `make build-triton` and `make build-ext`.)"
    )


@functools.cache
def native() -> ModuleType:
    try:
        from mtl_triton import _C  # type: ignore[attr-defined]
    except ImportError as e:
        raise ImportError(
            "mtl_triton._C is not built; run `make build-ext` (after `make build-triton`)"
        ) from e
    try:
        installed: str | None = importlib.metadata.version("triton")
    except importlib.metadata.PackageNotFoundError:
        installed = None
    check_triton(installed, _C.triton_sha)
    module: ModuleType = _C
    return module


@functools.cache
def device_info() -> dict[str, Any]:
    info: dict[str, Any] = native().device_info()
    return info
