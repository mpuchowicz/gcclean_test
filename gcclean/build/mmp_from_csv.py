"""Mean maximal power (MMP) from a ride's CSV: the 1 s power series is binned to whole seconds over the ride's elapsed time (seconds with no sample are 0 W), and the MMP at each duration is the highest rolling mean of that length."""

from __future__ import annotations

import numpy as np
import polars as pl

from gcclean.build.config import MAX_WORKOUT_GRID_S
from gcclean.common import halt


def power_bins(secs, power, workout_time: int) -> pl.DataFrame:
    """Mean power in each whole second of the ride's elapsed time that has a finite sample."""
    secs_s = secs if isinstance(secs, pl.Series) else pl.Series("secs", secs, dtype=pl.Float64)
    power_s = power if isinstance(power, pl.Series) else pl.Series("power", power, dtype=pl.Float64)
    df = (
        pl.DataFrame({"secs": secs_s, "power": power_s})
        .drop_nulls()
        .with_columns(
            pl.col("secs").floor().cast(pl.Int64).alias("bin"),
            pl.col("power").cast(pl.Float64),
        )
        .filter((pl.col("bin") >= 0) & (pl.col("bin") < workout_time))
    )
    return (
        df.group_by("bin")
        .agg(pl.col("power").mean().alias("bin_power"))
        .filter(pl.col("bin_power").is_finite())
    )


def compute_mmp(
    secs: pl.Series | list[float],
    power: pl.Series | list[float],
    workout_time: int,
    durations: list[int],
) -> dict[int, float | None]:
    # A ride with no usable duration or no power is excluded, with its reason, before MMP is
    # computed, so reaching here with one is a fault in the code, not in the data.
    if workout_time is None or workout_time <= 0 or workout_time > MAX_WORKOUT_GRID_S:
        halt(f"compute_mmp: workout_time {workout_time!r} should have been excluded at source")
    bin_means = power_bins(secs, power, workout_time)
    if bin_means.height == 0:
        halt("compute_mmp: a ride with no finite power should have been excluded at source")
    grid = np.zeros(workout_time, dtype=np.float64)
    bins = bin_means["bin"].to_numpy()
    vals = bin_means["bin_power"].to_numpy()
    grid[bins] = vals
    cumsum = np.concatenate([[0.0], np.cumsum(grid)])
    results: dict[int, float | None] = {}
    for D in durations:
        if D > workout_time:
            results[D] = None
            continue
        window_sums = cumsum[D:] - cumsum[:-D]
        results[D] = float(window_sums.max() / D)
    return results
