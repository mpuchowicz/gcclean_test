"""Pass-1 crop, the crop applied to a ride's dense 1 Hz power before the HMM sets its active
window: a ride longer than DEAD_MAX_RIDE_DURATION_S is cut to the window of that length with the
most work; a shorter ride is kept whole."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from gcclean.build.config import DEAD_MAX_RIDE_DURATION_S


@dataclass(frozen=True)
class CropResult:
    start_idx: int
    end_idx: int
    duration_capped: bool
    n_input_seconds: int
    n_output_seconds: int


def crop_dead_signal(power: np.ndarray) -> CropResult:
    power = np.asarray(power, dtype=np.float64)
    if power.ndim != 1:
        raise ValueError(f"power must be 1-D, got shape {power.shape}")
    n = len(power)
    if n == 0:
        return CropResult(0, 0, False, 0, 0)
    if not np.all(np.isfinite(power)):
        n_nan = int(np.isnan(power).sum())
        n_inf = int(np.isinf(power).sum())
        raise ValueError(
            f"power contains non-finite values (NaN={n_nan}, inf={n_inf}); resample / zero-fill upstream"
        )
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
