"""Checks the floating-point tolerance floors in tests/harness.py against the
project's own tests.

Runs the tests that use `assert_close` with that function wrapped, and for each
call records err(kernel), err(ref_low), the floor and the bound. It also
corrupts one element of the kernel's output and checks that the rule rejects
it: the element of largest magnitude in the reference, and the element of
median magnitude, each set to zero, to twice its value, and to its negation.
A floor is too loose for a case if any of these passes.

    uv run --inexact python scripts/check_floors.py [--json PATH] [pytest args]

The default pytest args run every test file that uses `assert_close`. A summary
goes to stderr; with --json, the records are written to PATH.
"""

from __future__ import annotations

import functools
import json
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ARGS = ["tests/test_kernels.py", "tests/test_tutorials.py"]
CORRUPTIONS: dict[str, Callable[[float], float]] = {
    "zero": lambda v: 0.0,
    "double": lambda v: 2.0 * v,
    "negate": lambda v: -v,
}


class FloorRecorder:
    def __init__(self) -> None:
        self.records: list[dict[str, Any]] = []
        self.test = ""

    @pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_call(self, item: pytest.Item) -> Iterator[None]:
        self.test = item.nodeid
        yield

    def pytest_collection_finish(self, session: pytest.Session) -> None:
        from tests import harness

        original = harness.assert_close

        def wrapped(
            out: torch.Tensor, ref32: torch.Tensor, ref_low: torch.Tensor, **options: Any
        ) -> None:
            check = functools.partial(original, **options)
            self.record(check, harness.FLOORS, out, ref32, ref_low, options)
            original(out, ref32, ref_low, **options)

        # Test modules import the function by name, so replace every binding.
        for module in list(sys.modules.values()):
            if getattr(module, "assert_close", None) is original:
                module.assert_close = wrapped  # type: ignore[attr-defined]

    def record(
        self,
        check: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], None],
        floors: dict[torch.dtype, float],
        out: torch.Tensor,
        ref32: torch.Tensor,
        ref_low: torch.Tensor,
        options: dict[str, Any],
    ) -> None:
        out_cpu, ref32_f, low_f = out.cpu(), ref32.float(), ref_low.float()
        finite = torch.isfinite(ref32_f)
        if not finite.any():
            return
        floor = floors[out.dtype]
        err_kernel = (out_cpu.float() - ref32_f)[finite].abs().max().item()
        err_low = (low_f - ref32_f)[finite].abs().max().item()
        bound = 2 * err_low + floor
        magnitudes = torch.where(finite, ref32_f.abs(), torch.zeros_like(ref32_f)).flatten()
        order = magnitudes[finite.flatten()].sort().values
        median = order[len(order) // 2].item()
        corrupted = {
            "largest": self.corrupt(check, out_cpu, ref32, ref_low, int(magnitudes.argmax())),
            "median": self.corrupt(
                check, out_cpu, ref32, ref_low, int((magnitudes - median).abs().argmin())
            ),
        }
        self.records.append(
            {
                "test": self.test,
                "dtype": str(out.dtype).removeprefix("torch."),
                "options": options,
                "numel": out.numel(),
                "err_kernel": err_kernel,
                "err_ref_low": err_low,
                "floor": floor,
                "bound": bound,
                "floor_dominates": floor > 2 * err_low,
                "largest_abs_ref": order[-1].item(),
                "median_abs_ref": median,
                # elements a corruption to zero cannot be caught in
                "fraction_below_bound": (order <= bound).float().mean().item(),
                "corruptions_passed": corrupted,
            }
        )

    @staticmethod
    def corrupt(
        check: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], None],
        out: torch.Tensor,
        ref32: torch.Tensor,
        ref_low: torch.Tensor,
        index: int,
    ) -> list[str]:
        """The corruptions of element `index` that `check` accepts."""
        value = ref32.float().flatten()[index].item()
        if value == 0.0:
            return []
        passed = []
        for name, corrupt in CORRUPTIONS.items():
            bad = out.clone()
            bad.view(-1)[index] = corrupt(value)
            try:
                check(bad, ref32, ref_low)
            except AssertionError:
                continue
            passed.append(name)
        return passed


def summarise(records: list[dict[str, Any]]) -> None:
    def err(line: str) -> None:
        print(line, file=sys.stderr)

    err(f"{len(records)} assert_close calls")
    for dtype in sorted({r["dtype"] for r in records}):
        rows = [r for r in records if r["dtype"] == dtype]
        worst = max(rows, key=lambda r: r["err_kernel"] / r["bound"])
        err(
            f"{dtype}: {len(rows)} calls; floor dominates in "
            f"{sum(r['floor_dominates'] for r in rows)}; largest err/bound "
            f"{worst['err_kernel'] / worst['bound']:.3f} ({worst['test']})"
        )
        for which in ("largest", "median"):
            escapes = [r for r in rows if r["corruptions_passed"][which]]
            err(f"  {which} element corrupted and passed: {len(escapes)} of {len(rows)}")
            for r in escapes:
                err(
                    f"    {r['test']}: |ref| median {r['median_abs_ref']:.3g}, largest "
                    f"{r['largest_abs_ref']:.3g}; bound {r['bound']:.3g} (floor "
                    f"{r['floor']:.0e}); {r['fraction_below_bound']:.0%} of elements "
                    f"below it; passed: {', '.join(r['corruptions_passed'][which])}"
                )


def main() -> int:
    sys.path.insert(0, str(ROOT))
    recorder = FloorRecorder()
    args = sys.argv[1:]
    out = None
    if args[:1] == ["--json"]:
        out, args = Path(args[1]), args[2:]
    code = pytest.main(
        ["-q", "-p", "no:cacheprovider", *(args or DEFAULT_ARGS)], plugins=[recorder]
    )
    summarise(recorder.records)
    if out is not None:
        out.write_text(json.dumps(recorder.records, indent=1) + "\n")
    return int(code)


if __name__ == "__main__":
    sys.exit(main())
