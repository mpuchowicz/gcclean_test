"""icc -- ICC(A,1): two-way random effects, absolute agreement, single rater (McGraw & Wong
1996, case 2A), with its F-based confidence interval.

# Failure modes this code guards against (each would otherwise give a plausible-looking wrong value):
# - A degenerate table (fewer than 2 subjects, no variance) producing NaN or inf read as a
#   reliability.
#   Handling: icc_a1 RAISES unless n >= 2, k >= 2 and every mean square is finite with the
#   denominator > 0.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.stats import f as f_dist


def icc_a1(y: np.ndarray, ci_level: float) -> dict:
    """y: n subjects x k raters. Returns icc, ci_low, ci_high, n and the mean squares."""
    y = np.asarray(y, dtype=float)
    n, k = y.shape
    if n < 2 or k < 2 or not np.isfinite(y).all():
        raise ValueError(f"ICC needs >= 2 subjects and raters and finite values: {y.shape}")
    grand = y.mean()
    ss_r = k * ((y.mean(axis=1) - grand) ** 2).sum()
    ss_c = n * ((y.mean(axis=0) - grand) ** 2).sum()
    ss_e = ((y - grand) ** 2).sum() - ss_r - ss_c
    msr, msc, mse = ss_r / (n - 1), ss_c / (k - 1), ss_e / ((n - 1) * (k - 1))
    denom = msr + (k - 1) * mse + k * (msc - mse) / n
    if not (math.isfinite(denom) and denom > 0):
        raise ValueError(f"ICC denominator {denom} is not positive")
    icc = (msr - mse) / denom
    alpha = 1 - ci_level
    a = k * icc / (n * (1 - icc))
    b = 1 + k * icc * (n - 1) / (n * (1 - icc))
    v = (a * msc + b * mse) ** 2 / ((a * msc) ** 2 / (k - 1)
                                     + (b * mse) ** 2 / ((n - 1) * (k - 1)))
    f_lo = f_dist.ppf(1 - alpha / 2, n - 1, v)
    f_hi = f_dist.ppf(1 - alpha / 2, v, n - 1)
    lo = n * (msr - f_lo * mse) / (f_lo * (k * msc + (k * n - k - n) * mse) + n * msr)
    hi = n * (f_hi * msr - mse) / (k * msc + (k * n - k - n) * mse + n * f_hi * msr)
    return {"icc": float(icc), "ci_low": float(lo), "ci_high": float(hi), "n": int(n),
            "ms_rows": float(msr), "ms_cols": float(msc), "ms_error": float(mse)}
