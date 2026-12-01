"""mtl-triton: a Metal backend for Triton.

Triton finds this backend through the `triton.backends` entry point named
`metal`, and imports `mtl_triton.compiler` and `mtl_triton.driver` from it.
"""

from __future__ import annotations

import warnings
from importlib.metadata import entry_points

__version__ = "0.1.0"


def _warn_on_name_collision() -> None:
    """Warn when another installed plugin also registers the backend name `metal`.

    Triton keeps one backend per name and silently uses whichever entry point it
    loads last, so two such plugins in one environment cannot both work.
    """
    others = [
        ep.value
        for ep in entry_points(group="triton.backends")
        if ep.name == "metal" and ep.value != __name__
    ]
    if others:
        warnings.warn(
            f"another Triton backend plugin also registers the name 'metal' ({', '.join(others)}); "
            "Triton will use only one of them. Install only one Metal backend per environment.",
            RuntimeWarning,
            stacklevel=2,
        )


_warn_on_name_collision()
