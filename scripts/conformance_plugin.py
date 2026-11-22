"""pytest plugin for scripts/conformance.py: writes each collected test, test
start and test result as a JSON line as soon as it happens, so the results of a
file survive a hang or a crash that ends the pytest process.

MTL_CONFORMANCE_SKIP, if set, names a file of test ids (one per line) that are
deselected after collection: the runner uses it to resume a file after the
test that ended or hung the previous pytest process."""

from __future__ import annotations

import json
import os
from typing import Any

import pytest

_OUT = os.environ["MTL_CONFORMANCE_EVENTS"]
_SKIP = os.environ.get("MTL_CONFORMANCE_SKIP")


def _write(event: dict[str, Any]) -> None:
    with open(_OUT, "a", encoding="utf-8") as f:
        f.write(json.dumps(event) + "\n")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    for item in items:
        _write({"event": "collected", "id": item.nodeid})
    if _SKIP:
        with open(_SKIP, encoding="utf-8") as f:
            skip = set(f.read().splitlines())
        config.hook.pytest_deselected(items=[i for i in items if i.nodeid in skip])
        items[:] = [i for i in items if i.nodeid not in skip]


def _trim(reason: str) -> str:
    """The report's error lines (all of them: a chained exception's cause can
    be far from the end) and its last lines, which is what the runner reads."""
    errors = "\n".join(line for line in reason.splitlines() if line.startswith("E "))
    return (errors[-8000:] + "\n" + reason[-2000:]) if errors else reason[-4000:]


def pytest_runtest_logstart(nodeid: str, location: Any) -> None:
    _write({"event": "start", "id": nodeid})


def pytest_runtest_logreport(report: pytest.TestReport) -> None:
    # A test's result is its first failure, or else its call phase.
    if report.when != "call" and report.passed:
        return
    reason = ""
    if report.failed:
        reason = report.longreprtext
    elif report.skipped and isinstance(report.longrepr, tuple):
        reason = str(report.longrepr[2])
    _write(
        {
            "event": "result",
            "id": report.nodeid,
            "when": report.when,
            "outcome": report.outcome,
            "reason": _trim(reason),
        }
    )
