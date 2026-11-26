"""Golden Cheetah's own MMP for a ride, read from the JSON at the screening durations, for comparison with the MMP computed from the CSV."""

from __future__ import annotations

import polars as pl


RIDE_KEY = ["athlete_id", "year", "ride_idx"]


def gc_comparand_mmp(
    metrics: pl.DataFrame, raw_mmp: pl.DataFrame, durations: list[int]
) -> pl.DataFrame:
    rides = metrics.select(RIDE_KEY + ["workout_time_s"]).join(
        raw_mmp.select(RIDE_KEY + ["power_mmp_w", "power_mmp_durations_s"]),
        on=RIDE_KEY,
        how="inner",
    )
    cols = []
    for D in durations:
        dist = pl.col("power_mmp_durations_s").list.eval((pl.element() - D).abs())
        idx = dist.list.arg_min()
        val = pl.col("power_mmp_w").list.get(idx, null_on_oob=True)
        tol = max(2.0, 0.1 * D)
        near = dist.list.min() <= tol
        cols.append(
            pl.when((pl.col("workout_time_s") >= D) & near)
            .then(val)
            .otherwise(None)
            .alias(f"_g{D}")
        )
    return (
        rides.with_columns(cols)
        .with_columns(pl.concat_list([pl.col(f"_g{D}") for D in durations]).alias("gc_mmp"))
        .select(RIDE_KEY + ["gc_mmp"])
    )
