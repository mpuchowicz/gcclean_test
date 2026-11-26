"""The 1 Hz substrate. A ride's CSV is binned to whole seconds by mean; a ride whose samples go backwards in time, or whose usual sampling interval is longer than INTERVAL_MAX_S, is excluded with that reason. densify_from_substrate lays a ride's power on a full 1 s grid from 0 to its last second, with seconds that have no sample set to 0 W (the rider was not pedalling) and marked as gaps."""

from __future__ import annotations

import numpy as np
import polars as pl


INTERVAL_MAX_S = 1.1


class SubstrateInvariantError(ValueError):
    pass


def modal_interval_s(secs) -> float | None:
    s = np.asarray(secs, dtype=np.float64)
    if s.size < 2:
        return None
    d = np.diff(s)
    pos = d[d > 0]
    if pos.size == 0:
        return None
    vals, counts = np.unique(np.round(pos, 3), return_counts=True)
    return float(vals[int(np.argmax(counts))])


def classify_sample_rate(secs, max_interval_s: float = INTERVAL_MAX_S) -> str:
    s = np.asarray(secs, dtype=np.float64)
    if s.size >= 2 and np.any(np.diff(s) < 0):
        return "non_monotonic"
    modal = modal_interval_s(s)
    if modal is None or modal <= 0:
        return "interval_degenerate"
    if modal > max_interval_s:
        return "interval_too_long"
    return "ok"


def bin_to_1hz_mean(df: pl.DataFrame, channels: list[str]) -> pl.DataFrame:
    if df.height == 0:
        return df.select(["secs"] + channels)
    out = (
        df.with_columns(pl.col("secs").floor().cast(pl.Int64).alias("_sec"))
        .group_by("_sec")
        .agg([pl.col(c).mean().alias(c) for c in channels])
        .sort("_sec")
        .with_columns(pl.col("_sec").cast(pl.Float64).alias("secs"))
        .select(["secs"] + channels)
    )
    return out


def densify_from_substrate(secs, power, return_gap_mask: bool = False):
    s = np.asarray(secs, dtype=np.float64)
    p = np.asarray(power, dtype=np.float64)
    if s.size == 0:
        empty = np.zeros(0, dtype=np.float64)
        return (empty, np.zeros(0, dtype=bool)) if return_gap_mask else empty
    idx = s.astype(np.int64)
    if idx.min() < 0:
        raise SubstrateInvariantError(f"densify_from_substrate: a second index is negative ({int(idx.min())})")
    finite_p = np.isfinite(p)
    n = int(idx.max()) + 1
    from gcclean.build.config import MAX_WORKOUT_GRID_S

    if n > MAX_WORKOUT_GRID_S:
        raise SubstrateInvariantError(
            f"substrate span {n} s exceeds MAX_WORKOUT_GRID_S={MAX_WORKOUT_GRID_S}; densifying would allocate {n * 8 / 1000000000.0:.1f} GB"
        )
    grid = np.zeros(n, dtype=np.float64)
    gap = np.ones(n, dtype=bool)
    usable = finite_p & (p >= 0.0)
    grid[idx[usable]] = p[usable]
    gap[idx[usable]] = False
    if return_gap_mask:
        return (grid, gap)
    return grid
