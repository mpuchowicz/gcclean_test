"""The pass-1 crop of the hand-marked review sample (drawn April 2026): the code of the build
version the annotator worked against (resample_to_1hz, CropResult and crop_dead_signal,
unchanged). The hand-marked HMM annotations were made on this crop: their seconds count from
its start. It is reproduced here only to put those marks on the raw-CSV clock
for the deposited-configuration calibration (deposited.py); the build does not use it.

Constants are that build's values: MAX_SAMPLE_HOLD_S = 3.0 and DEAD_MAX_RIDE_DURATION_S =
24 * 3600.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MAX_SAMPLE_HOLD_S = 3.0
DEAD_MAX_RIDE_DURATION_S = 24 * 3600


@dataclass(frozen=True)
class CropResult:
    start_idx: int
    end_idx: int
    duration_capped: bool
    n_input_seconds: int
    n_output_seconds: int


def crop_dead_signal(power: np.ndarray) -> CropResult:
    """Cap a 1 Hz power array to the 24 h max-work window.

    Parameters
    ----------
    power : np.ndarray
        Per-second power in watts, 1 Hz regular sampling.

    Returns
    -------
    CropResult with start_idx / end_idx into the ORIGINAL input array.
    end_idx is exclusive.
    """
    power = np.asarray(power, dtype=np.float64)
    n = len(power)
    if n == 0:
        return CropResult(0, 0, False, 0, 0)

    w = DEAD_MAX_RIDE_DURATION_S
    if n <= w:
        return CropResult(0, n, False, n, n)

    csum = np.concatenate([[0.0], np.cumsum(power, dtype=np.float64)])
    window_work = csum[w:] - csum[:-w]
    best_start = int(np.argmax(window_work))
    return CropResult(
        start_idx=best_start,
        end_idx=best_start + w,
        duration_capped=True,
        n_input_seconds=n,
        n_output_seconds=w,
    )


def resample_to_1hz(secs: list[float], power: list[float]) -> np.ndarray:
    """Step-hold resample (secs, power) to a 1 Hz regular grid.

    A sample's power holds for at most MAX_SAMPLE_HOLD_S seconds;
    grid points beyond that hold window (recording gaps / pauses) are
    zeroed out instead of extrapolating the last-seen value. Without
    this, multi-minute gaps appear as flat nonzero plateaus and masquerade
    as real riding.

    Returns a 1-D array of length ceil(secs[-1]) + 1. NaN and negative
    powers are bucketed to 0.
    """
    if len(secs) == 0:
        return np.zeros(0, dtype=np.float64)
    s = np.asarray(secs, dtype=np.float64)
    p = np.asarray(power, dtype=np.float64)
    p = np.where(np.isnan(p) | (p < 0), 0.0, p)
    t_end = int(np.ceil(s[-1]))
    grid = np.arange(t_end + 1, dtype=np.float64)
    idx = np.searchsorted(s, grid, side="right") - 1
    idx = np.clip(idx, 0, len(p) - 1)
    held = p[idx].copy()
    stale = (grid - s[idx]) > float(MAX_SAMPLE_HOLD_S)
    held[stale] = 0.0
    return held
