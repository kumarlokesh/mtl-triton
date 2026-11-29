"""The conformance runner's categories and its generated summary (host tier)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import conformance_report  # noqa: E402

import conformance  # noqa: E402

# Error lines of real failures, from conformance/v3.9.0.json and the runs
# before it.
CASES = [
    ("E   TypeError: Cannot convert a MPS Tensor to float64 dtype as the MPS framework "
     "doesn't support float64. Please use float32 instead.", "hardware"),
    ("E   RuntimeError: Undefined type Float8_e4m3fn", "hardware"),
    ("E   triton.runtime.errors.OutOfResources: out of resource: shared memory, Required: "
     "65536, Hardware limit: 32768", "hardware"),
    ("E   mtl_triton.compiler.NotImplementedYetError: mtl-triton: a 64-bit atomic whose result "
     "is used (Metal's 64-bit atomics do not return the old value) is not supported yet "
     "(test_core.py:2015)", "hardware"),
    ("E   mtl_triton.compiler.NotImplementedYetError: mtl-triton: 64-bit atomic_cas (Metal has "
     "no 64-bit compare-exchange) is not supported yet (test_core.py:2408)", "hardware"),
    ("E   mtl_triton.compiler.NotImplementedYetError: mtl-triton: atomic_poll with a timeout "
     "(Metal has no shader clock) is not supported yet (test_core.py:1902)", "hardware"),
    ("E   RuntimeError: Failed to create function state object for: eq_uint8", "torch-mps"),
    ("E   AttributeError: module 'torch.mps' has no attribute 'current_device'", "torch-mps"),
    ("E   RuntimeError: PyTorch was compiled without CUDA support", "cuda-only"),
    ("E   AssertionError: Torch not compiled with CUDA enabled", "cuda-only"),
    ("E   ValueError: type fp8e5 not supported in this architecture. The supported fp8 dtypes "
     "are ()", "non-goal"),
    ("E   mtl_triton.compiler.NotImplementedYetError: mtl-triton: 'tt.dot_scaled' is not "
     "supported yet (test_core.py:5143)", "non-goal"),
    ("E   KeyError: \"Unknown key: 'llir'\"", "non-goal"),
    ("E   mtl_triton.compiler.NotImplementedYetError: mtl-triton: tuple arguments are not "
     "supported yet (shape: ('constexpr', 'i32'))", "unsupported"),
    ("E   mtl_triton.compiler.NotImplementedYetError: mtl-triton: the kernel has 33 runtime "
     "arguments; Metal allows at most 31 (test_core.py:2675)", "unsupported"),
    ("E   ValueError: mtl-triton: pointer argument 0 of 'kernel_' must be a tensor on the mps "
     "device, got Tensor on cpu", "unsupported"),
    ("E   AssertionError: Tensor-likes are not close!", "wrong result"),
    ("E   ValueError: 12 elements mismatch", "wrong result"),
    ("E   RuntimeError: something else", "crash"),
]  # fmt: skip


@pytest.mark.parametrize(("errors", "category"), CASES)
def test_category_rules(errors: str, category: str) -> None:
    report = f"    def test(device):\n>       kernel[grid](x)\n{errors}\n\ntest_core.py:12: Error"
    assert conformance.categorise("failed", report) == category


def test_outcomes_and_scope() -> None:
    assert conformance.categorise("passed", "") == "passed"
    assert conformance.categorise("skipped", "Skipped: Requires CUDA") == "skipped"
    assert set(conformance.IN_SCOPE).isdisjoint(conformance.OUT_OF_SCOPE)
    assert set(conformance.IN_SCOPE) | set(conformance.OUT_OF_SCOPE) == set(
        conformance_report.MEANINGS
    )


def test_explained_failures_keep_the_reason() -> None:
    category, reason = conformance.explain(
        "test_core.py::test_fdiv_constant_in_range[x]", "wrong result", "AssertionError: x"
    )
    assert category == "hardware"
    assert reason.endswith("; AssertionError: x")
    # Only a wrong result is explained; a crash keeps its category.
    assert conformance.explain("test_core.py::test_fdiv_constant_in_range[x]", "crash", "y") == (
        "crash",
        "y",
    )


def test_rates() -> None:
    tests = [{"category": c} for c in ["passed"] * 6 + ["unsupported", "hardware", "skipped"] * 2]
    s = conformance.summarise(tests)
    assert s["in_scope"] == 8
    assert s["in_scope_pass_rate"] == 0.75
    assert s["ran_pass_rate"] == 0.6  # 6 of the 10 that did not skip


def test_recategorise_moves_only_changed_rules() -> None:
    old = {"id": "t", "category": "unsupported", "status": "failed",
           "reason": "ValueError: type fp8e5 not supported in this architecture."}  # fmt: skip
    moved = conformance.recategorise(old)
    assert moved is not None and moved["category"] == "non-goal" and not moved["in_scope"]
    wrong = {"id": "t", "category": "wrong result", "status": "failed", "reason": "boom"}
    kept = conformance.recategorise(wrong)
    assert kept is not None and kept["category"] == "wrong result" and kept["in_scope"]
    helper = {"id": "test_module.py", "category": "crash", "status": "failed",
              "reason": "collection failed (exit 5): no tests ran"}  # fmt: skip
    assert conformance.recategorise(helper) is None


def test_reasons_are_grouped() -> None:
    a = conformance_report.normalise(
        "mtl_triton.compiler.NotImplementedYetError: mtl-triton: 'tt.clampf' is not supported "
        "yet (test_core.py:1234)"
    )
    b = conformance_report.normalise(
        "mtl_triton.compiler.NotImplementedYetError: mtl-triton: 'tt.clampf' is not supported "
        "yet (test_core.py:99)"
    )
    assert a == b == "mtl-triton: 'tt.clampf' is not supported yet"


def test_readme_is_generated_from_the_committed_files() -> None:
    readme = ROOT / "conformance" / "README.md"
    newest = max(
        (json.loads(p.read_text()) for p in (ROOT / "conformance").glob("v*.json")),
        key=lambda d: d["generated"],
    )
    history = json.loads((ROOT / "conformance" / "history.json").read_text())
    assert readme.read_text() == conformance_report.render(newest, history), (
        "conformance/README.md is out of date: run scripts/conformance_report.py"
    )
