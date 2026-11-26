"""Cut 1, ride count: rides shorter than MIN_WORKOUT_TIME_S are excluded, and an athlete-year is cut when it has too few qualifying or long rides (see cut1_recount)."""

from __future__ import annotations

import polars as pl

from gcclean.build.config import MIN_LONG_RIDES, MIN_QUALIFYING_RIDES, MIN_WORKOUT_TIME_S
from gcclean.build.cut1_recount import CUT1_POWERED_DURATION_MISSING, cut1_counts, cut1_ride_table


_MANIFEST_SCHEMA = {
    "athlete_id": pl.Utf8,
    "year": pl.Int64,
    "cut_number": pl.Utf8,
    "cut_name": pl.Utf8,
    "reason": pl.Utf8,
    "details": pl.Utf8,
}
RIDE_KEY = ["athlete_id", "year", "ride_idx"]
STEP_LABEL = "step_05_cut1_ride_count"


def identify_duration_too_short(
    metrics: pl.DataFrame, surviving_ay: pl.DataFrame, other_ledger_keys: pl.DataFrame
) -> pl.DataFrame:
    rides = (
        metrics.select(RIDE_KEY + ["workout_time_s"])
        .join(surviving_ay.select(["athlete_id", "year"]), on=["athlete_id", "year"], how="inner")
        .join(other_ledger_keys, on=RIDE_KEY, how="anti")
    )
    return (
        rides.filter((pl.col("workout_time_s") < MIN_WORKOUT_TIME_S).fill_null(False))
        .select(
            RIDE_KEY
            + [
                pl.lit("duration_too_short").alias("flag"),
                pl.lit(STEP_LABEL).alias("excluded_at"),
                pl.lit(None, dtype=pl.Utf8).alias("details"),
            ]
        )
        .sort(RIDE_KEY)
    )


def compute_ride_counts(
    metrics: pl.DataFrame,
    mmp: pl.DataFrame,
    surviving_ay: pl.DataFrame,
    excluded_rides: pl.DataFrame,
) -> pl.DataFrame:
    return cut1_counts(cut1_ride_table(metrics, mmp, surviving_ay, excluded_rides), surviving_ay)


def powered_no_duration_rides(
    metrics: pl.DataFrame,
    mmp: pl.DataFrame,
    surviving_ay: pl.DataFrame,
    excluded_rides: pl.DataFrame,
) -> pl.DataFrame:
    rides = cut1_ride_table(metrics, mmp, surviving_ay, excluded_rides)
    return (
        rides.filter(pl.col("cut1_reason") == CUT1_POWERED_DURATION_MISSING)
        .select(RIDE_KEY + [pl.col("power_mmp_n").cast(pl.Int64), "cut1_reason"])
        .sort(RIDE_KEY)
    )


def build_manifest(ride_counts: pl.DataFrame) -> pl.DataFrame:
    flagged = ride_counts.filter(
        (pl.col("n_qualifying_rides") < MIN_QUALIFYING_RIDES)
        | (pl.col("n_long_rides") < MIN_LONG_RIDES)
    )
    rows = []
    for r in flagged.iter_rows(named=True):
        reasons = []
        if r["n_qualifying_rides"] < MIN_QUALIFYING_RIDES:
            reasons.append(f"qualifying_rides={r['n_qualifying_rides']}<{MIN_QUALIFYING_RIDES}")
        if r["n_long_rides"] < MIN_LONG_RIDES:
            reasons.append(f"long_rides={r['n_long_rides']}<{MIN_LONG_RIDES}")
        rows.append(
            {
                "athlete_id": r["athlete_id"],
                "year": r["year"],
                "cut_number": "1",
                "cut_name": "ride_count",
                "reason": "insufficient_rides",
                "details": "; ".join(reasons),
            }
        )
    return pl.DataFrame(rows, schema=_MANIFEST_SCHEMA)


def write_n_qualifying(ay_tk: pl.DataFrame, ride_counts: pl.DataFrame) -> pl.DataFrame:
    updated = ay_tk.join(
        ride_counts.select(["athlete_id", "year", "n_qualifying_rides"]),
        on=["athlete_id", "year"],
        how="left",
        suffix="_new",
    )
    return updated.with_columns(
        pl.when(pl.col("n_qualifying_rides_new").is_not_null())
        .then(pl.col("n_qualifying_rides_new"))
        .otherwise(pl.col("n_qualifying_rides"))
        .alias("n_qualifying_rides")
    ).drop("n_qualifying_rides_new")
