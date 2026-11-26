"""One power path for every deliverable-phase step: substrate samples to dense 1 Hz power with its
gap mask, the Pass-1 crop, and the slice to the HMM active window. Gap seconds are 0 W and
marked in the gap mask."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from gcclean.build.resample import densify_from_substrate
from gcclean.build.dead_recording import crop_dead_signal
from gcclean.build.active_window import resolve_active_window, WINDOW_OK


@dataclass
class DensifiedRide:
    p_1hz: np.ndarray
    gap_1hz: np.ndarray
    crop_start: int
    crop_end: int
    p_crop: np.ndarray
    gap_crop: np.ndarray
    duration_capped: bool
    n_input_seconds: int
    n_output_seconds: int


def densify_and_crop(secs, power) -> DensifiedRide | None:
    p_1hz, gap_1hz = densify_from_substrate(secs, power, return_gap_mask=True)
    if p_1hz.size == 0:
        return None
    crop = crop_dead_signal(p_1hz)
    return DensifiedRide(
        p_1hz=p_1hz,
        gap_1hz=gap_1hz,
        crop_start=int(crop.start_idx),
        crop_end=int(crop.end_idx),
        p_crop=p_1hz[crop.start_idx : crop.end_idx],
        gap_crop=gap_1hz[crop.start_idx : crop.end_idx],
        duration_capped=bool(crop.duration_capped),
        n_input_seconds=int(crop.n_input_seconds),
        n_output_seconds=int(crop.n_output_seconds),
    )


def active_window_power(dr: DensifiedRide, start_s, end_s):
    a, b, win_status = resolve_active_window(dr.p_crop.size, start_s, end_s)
    if win_status != WINDOW_OK:
        return (None, None, a, b, win_status)
    return (dr.p_crop[a:b], dr.gap_crop[a:b], a, b, win_status)
