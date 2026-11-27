"""The harness's floating-point correctness rule (host tier)."""

from __future__ import annotations

import pytest
import torch

from tests.harness import FLOORS, assert_close, ulp


def softmax_row(dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """A kernel output whose elements span many orders of magnitude, its float64
    reference, and the same-dtype reference."""
    x = torch.linspace(-12, 3, 512, dtype=torch.float64)
    ref = torch.softmax(x, dim=0)
    low = torch.softmax(x.float(), dim=0).to(dtype)
    return low.clone(), ref, low


def test_ulp_is_the_dtype_spacing() -> None:
    x = torch.tensor([1.0, 1.5, 2.0, 0.25])
    assert ulp(x, torch.float32).tolist() == [2**-23, 2**-23, 2**-22, 2**-25]
    assert ulp(x, torch.float16).tolist() == [2**-10, 2**-10, 2**-9, 2**-12]
    assert ulp(x, torch.bfloat16).tolist() == [2**-7, 2**-7, 2**-6, 2**-9]


@pytest.mark.parametrize("dtype", list(FLOORS))
def test_the_bound_is_twice_the_reference_error_plus_the_floor(dtype: torch.dtype) -> None:
    ref = torch.zeros(4, dtype=torch.float64)
    out = torch.zeros(4, dtype=dtype)
    out[0] = FLOORS[dtype] * 0.9
    assert_close(out, ref, torch.zeros(4, dtype=dtype))
    out[0] = FLOORS[dtype] * 1.5
    with pytest.raises(AssertionError, match="bound"):
        assert_close(out, ref, torch.zeros(4, dtype=dtype))


# In fp32 the floor is small enough that the max-error rule catches this too.
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_a_wrong_small_element_needs_the_per_element_check(dtype: torch.dtype) -> None:
    out, ref, low = softmax_row(dtype)
    assert_close(out, ref, low, ulps=32)
    small = int((ref - ref.median()).abs().argmin())
    out[small] = 0
    assert_close(out, ref, low)  # the max-error rule is set by the largest elements
    with pytest.raises(AssertionError, match="ulps"):
        assert_close(out, ref, low, ulps=32)


def test_special_values_must_match() -> None:
    ref = torch.tensor([float("nan"), float("inf"), 1.0], dtype=torch.float64)
    assert_close(ref.float(), ref, ref.float())
    with pytest.raises(AssertionError, match="infinity signs"):
        assert_close(torch.tensor([float("nan"), -float("inf"), 1.0]), ref, ref.float())
    with pytest.raises(AssertionError, match="NaN"):
        assert_close(torch.tensor([0.0, float("inf"), 1.0]), ref, ref.float())
