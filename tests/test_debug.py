"""device_print and device_assert through the debug buffer.

The formatting test runs on the host; the kernel tests run on the GPU (the
interpreter prints and asserts on the host, not through this backend).
"""

from __future__ import annotations

import math
from collections import Counter

import pytest
import torch

from mtl_triton.debug import format_record
from tests.kernels import assert_kernel, print_kernel


@pytest.mark.parametrize(
    ("fmt", "kinds", "values", "expected"),
    [
        (
            "pid (%i, %i, %i) idx (%3i) x: %i\n",
            "iiiii",
            [0, 1, 2, 7, -5],
            "pid (0, 1, 2) idx (  7) x: -5\n",
        ),
        ("%u %llu", "uU", [2**31, 2**63], f"{2**31} {2**63}"),
        ("%lli", "I", [-(2**40)], f"{-(2**40)}"),
        ("0x%08x 0x%016llx", "iI", [-3, -1], "0xfffffffd 0xffffffffffffffff"),
        ("%f %f", "ff", [42.0, -1.5], "42.000000 -1.500000"),
        ("%a %a %a", "fff", [1.0, -0.0, math.inf], f"{(1.0).hex()} {(-0.0).hex()} inf"),
        ("%p", "p", [0x1234], "0x1234"),
        ("100%%", "", [], "100%"),
    ],
)
def test_printf_formatting_follows_c(
    fmt: str, kinds: str, values: list[int | float], expected: str
) -> None:
    assert format_record(fmt, kinds, values) == expected


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64, torch.uint8, torch.float32])
def test_device_print(dtype: torch.dtype, capfd: pytest.CaptureFixture[str]) -> None:
    n = 128
    x = torch.arange(n).to(dtype)
    print_kernel[(2,)](x.to("mps"), BLOCK=n, num_warps=4)
    lines = Counter(capfd.readouterr().out.splitlines())
    suffix = ".000000" if dtype.is_floating_point else ""
    for pid in range(2):
        for i in range(n):
            assert lines[f"pid ({pid}, 0, 0) idx ({i:3}) x: {i}{suffix}"] == 1
        assert lines[f"pid ({pid}, 0, 0) idx () pid: {pid}"] == n
    hex_line = f"pid (1, 0, 0) idx (  5) h: {(5.0).hex() if dtype.is_floating_point else ''}"
    if not dtype.is_floating_point:
        hex_line += "0x" + f"{5:0{2 * dtype.itemsize}x}"
    assert lines[hex_line] == 1


@pytest.mark.gpu
def test_device_print_reports_a_full_buffer(
    monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    # The launcher reads the size when the kernel is first loaded; int16 gives a
    # kernel no other test loads.
    monkeypatch.setenv("MTL_TRITON_DEBUG_BUFFER_BYTES", "4096")
    x = torch.arange(128, dtype=torch.int16)
    with pytest.warns(UserWarning, match="dropped because the debug buffer"):
        print_kernel[(1,)](x.to("mps"), BLOCK=128, num_warps=4)
    assert len(capfd.readouterr().out.splitlines()) > 0


@pytest.mark.gpu
def test_device_assert_raises_after_the_kernel() -> None:
    x = torch.arange(128, dtype=torch.int32, device="mps")
    assert_kernel[(3,)](x, 1000, BLOCK=128)  # holds: no error
    with pytest.raises(AssertionError, match=r"Assertion `x below limit` failed"):
        assert_kernel[(3,)](x, 100, BLOCK=128)
