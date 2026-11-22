"""Fits the polynomial the MSL math prelude uses for erfc and erfcx.

For x >= 0.5, erfc(x) = t * exp(P(t)) * exp(-x * x) with t = 1 / (1 + x / 2),
the form of the rational Chebyshev approximations of W. J. Cody, "Rational
Chebyshev approximations for the error function", Math. Comp. 23 (1969). P is
fitted here (not taken from any library): least squares on log(erfcx(x) / t)
over t in (0, 0.8], reweighted towards the largest errors until the maximum
error stops falling. The reference is mpmath at 50 digits.

Prints the coefficients (lowest degree first) and the fit's maximum absolute
error in P, which is the relative error of erfc before float rounding.

Usage: uv run --inexact python scripts/fit_erfc.py [degree]
"""

from __future__ import annotations

import sys

import mpmath
import numpy as np

mpmath.mp.dps = 50


def target(t: float) -> float:
    x = 2 / mpmath.mpf(t) - 2
    return float(mpmath.log(mpmath.erfc(x) * mpmath.exp(x * x) / t))


def main() -> None:
    degree = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    # Chebyshev points on (0, 0.8], plus the end points.
    k = np.arange(4000)
    ts = 0.4 - 0.4 * np.cos((2 * k + 1) * np.pi / (2 * len(k)))
    ts = np.concatenate([[1e-6], ts, [0.8]])
    ys = np.array([target(t) for t in ts])
    basis = np.vander(ts, degree + 1, increasing=True)
    weights = np.ones_like(ts)
    best: tuple[float, np.ndarray] | None = None
    for _ in range(60):
        coef, *_ = np.linalg.lstsq(basis * weights[:, None], ys * weights, rcond=None)
        err = basis @ coef - ys
        worst = float(np.max(np.abs(err)))
        if best is None or worst < best[0]:
            best = (worst, coef)
        weights *= 1 + np.abs(err) / worst
        weights /= weights.mean()
    assert best is not None
    worst, coef = best
    print(f"degree {degree}: max |P - log(erfcx(x)/t)| = {worst:.3e}")
    for c in coef:
        print(f"{c:.9e}f,")


if __name__ == "__main__":
    main()
