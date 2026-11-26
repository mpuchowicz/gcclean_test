"""Maps a persisted HMM active window (start and end seconds) onto a ride's cropped power axis: the
bounds are rounded one way, and a window that is missing or falls outside the axis gets a
status, never a clamped window."""

from __future__ import annotations



WINDOW_OK = "ok"
WINDOW_NO_ENVELOPE = "no_envelope"
WINDOW_OUT_OF_RANGE = "out_of_range"


def active_window_bounds(start_s, end_s) -> tuple[int | None, int | None]:
    if start_s is None or end_s is None:
        return (None, None)
    return (int(round(float(start_s))), int(round(float(end_s))))


def resolve_active_window(n_crop: int, start_s, end_s):
    a, b = active_window_bounds(start_s, end_s)
    if a is None:
        return (None, None, WINDOW_NO_ENVELOPE)
    if b <= a or a < 0 or b > n_crop:
        return (None, None, WINDOW_OUT_OF_RANGE)
    return (a, b, WINDOW_OK)


