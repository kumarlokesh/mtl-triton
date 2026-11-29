"""Run Triton's own language tests on the Metal backend and record every result.

Each test file of python/test/unit/language at the pinned Triton tag runs in
its own pytest subprocess with `--device mps`, a per-test timeout, and a time
limit for the file, so a hang or a crash loses only the rest of that file. The
tests are run unmodified, with their own assertions and tolerances.

Every test gets one category, the first whose rule matches, in this order.
The first six are out of scope: the in-scope pass rate leaves them out of its
denominator.

  passed
  skipped            the test skipped itself (its reason is kept)
  hardware           something no Apple GPU has: fp64, fp8 MPS tensors, more
                     threadgroup memory than the device has, fp32 subnormals,
                     64-bit atomics that return a value, a shader clock
  torch-mps          PyTorch's MPS backend lacks an operator or API the test's
                     own setup uses
  cuda-only          the test itself needs CUDA (torch.cuda, a "cuda" device)
  non-goal           a feature mtl-triton does not intend to support: fp8 types,
                     tl.dot_scaled, an LLVM IR stage
  unsupported        a feature mtl-triton does not support yet (a named error)
  wrong result       the kernel ran and the test's own check failed
  crash              any other error
  hang               the test started and did not finish in time
  not run            collected, but the file ended before the test started

A full run (no test files named) also appends its summary to
conformance/history.json. scripts/conformance_report.py writes
conformance/README.md from both files.

Usage: scripts/conformance.py [test_file ...] [--out conformance/<tag>.json]
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
TRITON_PYTHON = ROOT / ".build" / "triton" / "python"
TEST_DIR = TRITON_PYTHON / "test" / "unit" / "language"
PER_TEST_TIMEOUT = 120  # seconds
PER_FILE_LIMIT = 3 * 3600  # seconds
HISTORY = ROOT / "conformance" / "history.json"

OUT_OF_SCOPE = ("skipped", "hardware", "torch-mps", "cuda-only", "non-goal")
IN_SCOPE = ("passed", "unsupported", "wrong result", "crash", "hang", "not run")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from env_report import report  # noqa: E402

# Failures investigated and explained; they keep the category given here.
EXPLAINED = [
    (
        r"test_core\.py::test_fdiv_constant_in_range\[",
        "hardware",
        "fp32 subnormals are flushed to zero on Apple GPUs: every mismatch is a subnormal "
        "input or quotient (measured)",
    ),
    (
        r"test_core\.py::test_math_fma_op_edge_cases\[float32\]",
        "hardware",
        "fp32 subnormals are flushed to zero on Apple GPUs: the only mismatches are the three "
        "cases whose exact result is subnormal (measured)",
    ),
    (
        r"test_conversions\.py::test_typeconvert_upcast\[float16-float32\]",
        "hardware",
        "fp32 subnormals are flushed to zero on Apple GPUs: the test's emulated upcast builds "
        "each fp16 subnormal as an fp32 subnormal before scaling it; the conversion itself is "
        "exact for all 65,536 fp16 values (measured)",
    ),
    (
        r"test_conversions\.py::test_typeconvert_downcast\[float32-bfloat16-",
        "hardware",
        "fp32 subnormals are flushed to zero on Apple GPUs: the mismatches are the fp32 "
        "subnormal inputs, which the test's bit-level emulation keeps (measured)",
    ),
    (
        r"test_reproducer\.py::test_triton_reproducer_path",
        "non-goal",
        "MLIR crash reproducers are written for make_ttir and make_ttgir; the test also expects "
        "a make_llir stage, which this backend does not have (it lowers to LLVM dialect inside "
        "mtl_triton._C and prints MSL from it)",
    ),
]

# Errors that name something no Apple GPU has.
HARDWARE = re.compile(
    r"Metal has no double type|MPS framework doesn't support float64|"
    r"Undefined type Float8|"  # MPS has no fp8 tensors
    r"OutOfResources: out of resource: shared memory|"  # beyond the device's threadgroup memory
    r"a 64-bit atomic whose result is used|64-bit atomic_cas|atomic loads of long|"
    r"atomic_poll with a timeout"  # Metal has no shader clock
)
# PyTorch's own MPS backend failing in a test's setup: a kernel it cannot
# create (for example `==` on unsigned tensors), or an API it lacks.
TORCH_MPS = re.compile(
    r"Failed to create function state object for: |module 'torch\.mps' has no attribute"
)
CUDA_ONLY = re.compile(
    r"Torch not compiled with CUDA|compiled without CUDA support|torch\.cuda|"
    r"Expected one of cpu, .*cuda|CUDA error|device type cuda|'cuda'|"
    r"backends/nvidia/bin/"  # NVIDIA's tools, e.g. ptxas
)
# Features an accepted design decision leaves out.
NON_GOAL = re.compile(
    r"type fp8\w* not supported in this architecture|"  # fp8 types
    r"'tt\.dot_scaled' is not supported|"
    r"Unknown key: 'llir'"  # tests that read an LLVM IR stage
)
UNSUPPORTED = re.compile(
    r"NotImplementedYetError|mtl-triton: .*not supported|"
    r"input_precision must be one of|"  # tl.dot modes
    r"mtl-triton: pointer argument .* must be a tensor on the mps device"
)


def categorise(outcome: str, reason: str) -> str:
    """The category of a test from its pytest outcome and its report (or, for
    a file whose collection failed, the log's tail)."""
    if outcome in ("passed", "skipped"):
        return outcome
    # Only the error lines: the rest of a report is test source and traceback.
    errors = "\n".join(line for line in reason.splitlines() if line.startswith("E ")) or reason
    for category, rule in (
        ("hardware", HARDWARE),
        ("torch-mps", TORCH_MPS),
        ("cuda-only", CUDA_ONLY),
        ("non-goal", NON_GOAL),
        ("unsupported", UNSUPPORTED),
    ):
        if rule.search(errors):
            return category
    first = errors.splitlines()[0] if errors else ""
    if re.match(
        r"E\s+(AssertionError|assert |Mismatched elements|Not equal to tolerance|"
        r"ValueError: \d+ elements mismatch)",  # test_conversions' own check
        first,
    ):
        return "wrong result"
    return "crash"


def explain(test_id: str, category: str, reason: str) -> tuple[str, str]:
    """Apply the explained failures to a wrong result."""
    if category == "wrong result":
        for pattern, explained_category, explanation in EXPLAINED:
            if re.match(pattern, test_id):
                return explained_category, f"{explanation}; {reason}"
    return category, reason


def recategorise(test: dict[str, Any]) -> dict[str, Any] | None:
    """A test entry from an older conformance file, with today's categories.
    Only the categories that the rules have changed are reassigned, from the
    short reason the file kept. A helper file that defines no tests is dropped
    (None)."""
    test = dict(test)
    if test["reason"].startswith("collection failed (exit 5)"):
        return None
    if test["category"] in ("unsupported", "crash"):
        category = categorise("failed", "E " + test["reason"])
        if category in OUT_OF_SCOPE or category == "unsupported":
            test["category"] = category
    for pattern, explained_category, _ in EXPLAINED:
        if re.match(pattern, test["id"]) and test["category"] in ("unsupported", "wrong result"):
            test["category"] = explained_category
    test["in_scope"] = test["category"] in IN_SCOPE
    return test


def summarise(tests: list[dict[str, Any]]) -> dict[str, Any]:
    totals = Counter(t["category"] for t in tests)
    ran = sum(totals.values()) - totals["skipped"]
    in_scope = sum(totals[c] for c in IN_SCOPE)
    return {
        "tests": sum(totals.values()),
        "passed": totals["passed"],
        "in_scope": in_scope,
        "in_scope_pass_rate": round(totals["passed"] / in_scope, 4) if in_scope else None,
        "ran_pass_rate": round(totals["passed"] / ran, 4) if ran else None,
        "categories": dict(sorted(totals.items())),
    }


def short_reason(reason: str) -> str:
    """The first exception line (for a Triton CompilationError, which first shows
    the kernel source, the last one), without local paths."""
    lines = [line[1:].strip() for line in reason.splitlines() if line.startswith("E ")]
    lines = [line for line in lines if line and not set(line) <= set("^~ ")]
    text = lines[0] if lines else reason.strip().splitlines()[-1] if reason.strip() else ""
    if "CompilationError" in text and len(lines) > 1:
        text = f"CompilationError: {lines[-1]}"
    text = text.replace(str(ROOT), "<repo>").replace(str(Path.home()), "~")
    return text[:240]


def _read_events(path: Path) -> tuple[list[str], list[str], dict[str, dict[str, Any]]]:
    """Collected ids (first-seen order), started ids (in order) and results."""
    collected: dict[str, None] = {}
    started: list[str] = []
    results: dict[str, dict[str, Any]] = {}
    if path.exists():
        for line in path.read_text().splitlines():
            event = json.loads(line)
            if event["event"] == "collected":
                collected.setdefault(event["id"])
            elif event["event"] == "start":
                started.append(event["id"])
            elif event["id"] not in results or event["outcome"] != "passed":
                results.setdefault(event["id"], event)
    return list(collected), started, results


def run_file(path: Path, workdir: Path) -> dict[str, Any]:
    """Run one test file. A test that outlives PER_TEST_TIMEOUT by a minute is
    killed from here (pytest-timeout cannot interrupt a call that holds the
    GIL), and so is its process; the file then resumes after that test, as it
    does after a test that ends the process."""
    events_path = workdir / f"{path.stem}.jsonl"
    events_path.unlink(missing_ok=True)
    skip_path = workdir / f"{path.stem}.skip"
    log_path = workdir / f"{path.stem}.log"
    ini = workdir / "pytest.ini"
    ini.write_text("[pytest]\n")
    env = dict(os.environ)
    env["MTL_CONFORMANCE_EVENTS"] = str(events_path)
    env["MTL_CONFORMANCE_SKIP"] = str(skip_path)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(Path(__file__).resolve().parent), str(TEST_DIR), env.get("PYTHONPATH", "")]
    )
    cmd = [
        sys.executable, "-m", "pytest", str(path), "--device", "mps",
        # The language directory as rootdir, so that pytest names each module
        # as the tests expect (test_frontend's FileCheck patterns match
        # `test_frontend:anchor`, not a package path).
        "-c", str(ini), "--rootdir", str(TEST_DIR),
        # importlib: keep Triton's source tree off sys.path, so `import triton`
        # finds the installed build, not the uncompiled sources.
        "--import-mode=importlib", "-p", "conformance_plugin", "-p", "no:cacheprovider",
        f"--timeout={PER_TEST_TIMEOUT}", "--timeout-method=thread", "-q", "--no-header",
    ]  # fmt: skip

    start = time.monotonic()
    hung: set[str] = set()
    ended: dict[str, str] = {}  # test id -> how its process ended
    endings: list[str] = []
    tail = ""
    while True:
        _, started, results = _read_events(events_path)
        skip_path.write_text("\n".join([*results, *hung, *ended]) + "\n")
        with open(log_path, "w") as log:
            proc = subprocess.Popen(cmd, cwd=workdir, env=env, stdout=log, stderr=subprocess.STDOUT)
        seen = len(started)
        current, since = None, time.monotonic()
        ending = ""
        while ending == "":
            try:
                code = proc.wait(timeout=5)
                ending = "completed" if code in (0, 1) else f"exit {code}"
                break
            except subprocess.TimeoutExpired:
                pass
            _, started, results = _read_events(events_path)
            running = started[-1] if len(started) > seen else None
            if running in results:
                running = None
            if running != current:
                current, since = running, time.monotonic()
            now = time.monotonic()
            if current and now - since > PER_TEST_TIMEOUT + 60:
                proc.kill()
                proc.wait()
                hung.add(current)
                ending = "killed a hung test"
            elif now - start > PER_FILE_LIMIT:
                proc.kill()
                proc.wait()
                ending = "file time limit"
        endings.append(ending)
        tail = log_path.read_text(errors="replace")[-3000:]
        collected, started, results = _read_events(events_path)
        new_started = started[seen:]
        if ending.startswith("exit") and new_started and new_started[-1] not in results:
            ended[new_started[-1]] = ending
        remaining = [t for t in collected if t not in results and t not in hung and t not in ended]
        if ending in ("completed", "file time limit") or not remaining or not new_started:
            break

    collected, started, results = _read_events(events_path)
    timed_out = "Timeout" in tail
    tests = []
    for test_id in collected:
        if test_id in results:
            r = results[test_id]
            category = categorise(r["outcome"], r["reason"])
            status = r["outcome"]
            reason = short_reason(r["reason"]) if category != "passed" else ""
            category, reason = explain(test_id.split("/")[-1], category, reason)
        elif test_id in hung:
            category, status = "hang", "failed"
            reason = f"did not finish in {PER_TEST_TIMEOUT + 60} s; killed"
        elif test_id in ended or test_id in started:
            category = "hang" if timed_out and test_id == started[-1] else "crash"
            status = "failed"
            how = ended.get(test_id, endings[-1])
            reason = "did not finish" if category == "hang" else f"the test process ended ({how})"
        else:
            category, status, reason = "not run", "not run", f"file ended early ({endings[-1]})"
        name = test_id.split("/")[-1]
        tests.append({"id": name, "status": status, "category": category, "reason": reason})
    helper = not collected and endings[-1] == "exit 5"  # pytest: no tests collected
    if not collected and not helper:
        tail_text = tail.replace(str(ROOT), "<repo>").replace(str(Path.home()), "~")
        errors = [line for line in tail_text.splitlines() if line.startswith("E ")]
        first_error = errors[0][1:].strip() if errors else tail_text.strip()[-240:]
        tests.append(
            {
                "id": path.name,
                "status": "failed",
                "category": categorise("failed", tail),
                "reason": f"collection failed ({endings[-1]}): {first_error[:240]}",
            }
        )
    for t in tests:
        t["in_scope"] = t["category"] in IN_SCOPE
    counts = Counter(t["category"] for t in tests)
    ending = endings[-1] if len(endings) == 1 else f"{endings[-1]} after {len(endings)} runs"
    seconds = round(time.monotonic() - start, 1)
    return {"file": path.name, "seconds": seconds, "ending": ending, "counts": counts,
            "tests": tests, "helper": helper}  # fmt: skip


def history_entry(document: dict[str, Any], recomputed: bool = False) -> dict[str, Any]:
    env = document["environment"]
    entry = {
        "generated": document["generated"],
        "triton_tag": document["triton_tag"],
        "mtl_triton_git_sha": env["mtl_triton_git_sha"],
        "dirty": env["dirty"],
        "summary": document["summary"],
    }
    if recomputed:
        entry["recomputed"] = "categories reassigned from the committed file with today's rules"
    return entry


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="*", help="test file names (default: all)")
    parser.add_argument("--out", type=Path, help="output JSON (default: conformance/<tag>.json)")
    args = parser.parse_args()

    files = [TEST_DIR / f for f in args.files] if args.files else sorted(TEST_DIR.glob("test_*.py"))
    env = report()
    tag = "v" + env["triton"].split("+")[0]
    out = args.out or ROOT / "conformance" / f"{tag}.json"

    per_file = []
    with tempfile.TemporaryDirectory() as tmp:
        for path in files:
            result = run_file(path, Path(tmp))
            per_file.append(result)
            summary = ", ".join(f"{k} {v}" for k, v in sorted(result["counts"].items()))
            print(f"{path.name}: {summary} ({result['seconds']} s, {result['ending']})", flush=True)

    helpers = [f["file"] for f in per_file if f["helper"]]
    per_file = [f for f in per_file if not f["helper"]]
    tests = [dict(t, file=f["file"]) for f in per_file for t in f["tests"]]
    document = {
        "triton_tag": tag,
        "generated": datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "environment": env,
        "per_test_timeout_s": PER_TEST_TIMEOUT,
        "summary": summarise(tests),
        "helper_files": helpers,  # define no tests; left out of every count
        "files": [
            {
                "file": f["file"],
                "seconds": f["seconds"],
                "ending": f["ending"],
                "categories": dict(sorted(f["counts"].items())),
            }
            for f in per_file
        ],  # fmt: skip
        "tests": tests,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(document, indent=1) + "\n")
    print(f"wrote {out}: {document['summary']}")
    if not args.files:
        history = json.loads(HISTORY.read_text()) if HISTORY.exists() else []
        history.append(history_entry(document))
        HISTORY.write_text(json.dumps(history, indent=1) + "\n")
        print(f"appended to {HISTORY}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
