"""Cut 1 ride counting. A ride qualifies when GoldenCheetah flags it as carrying power (the P
flag, position 4 of the 15-character gc_data_flags string TDSPHCNAGLWEVOR) and lasts at least QUALIFYING_RIDE_DURATION_S, and is long at LONG_RIDE_DURATION_S; an athlete-year needs MIN_QUALIFYING_RIDES qualifying and MIN_LONG_RIDES long rides. The same count is repeated later on the active window found by the HMM and on the rides as finally shipped."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import polars as pl
import pyarrow.parquet as pq

from gcclean.build.config import (
    LONG_RIDE_DURATION_S,
    MIN_LONG_RIDES,
    MIN_QUALIFYING_RIDES,
    QUALIFYING_RIDE_DURATION_S,
)


AY_KEY = ["athlete_id", "year"]
RIDE_KEY = ["athlete_id", "year", "ride_idx"]
CUT1_QUALIFYING_LONG = "qualifying_long"
CUT1_QUALIFYING = "qualifying"
CUT1_POWERED_SHORT = "powered_short"
CUT1_POWERLESS = "powerless"
CUT1_POWERED_DURATION_MISSING = "powered_duration_missing"
COUNT_COLUMNS = ["athlete_id", "year", "n_qualifying_rides", "n_long_rides"]


# Position of P in GoldenCheetah's data-flags key (deliverable_checks.GC_DATA_FLAG_KEY).
P_FLAG_INDEX = 3


def mmp_point_counts(mmp_path: Path) -> pl.DataFrame:
    """One row per ride of the GoldenCheetah summary (ride_json_metrics, beside mmp_path):
    has_p_flag (the ride's data flags carry P, the powered test Cut 1 uses) and power_mmp_n
    (the length of its JSON power-duration curve, null when it has none; kept for the record)."""
    from gcclean.build.deliverable_checks import GC_DATA_FLAG_KEY
    from gcclean.common import halt

    if GC_DATA_FLAG_KEY[P_FLAG_INDEX] != "P":
        halt("cut1: P_FLAG_INDEX does not point at P in GC_DATA_FLAG_KEY")
    flags = pl.read_parquet(
        mmp_path.parent / "ride_json_metrics.parquet", columns=["athlete_id", "ride_idx", "gc_data_flags"]
    )
    if flags["gc_data_flags"].null_count():
        halt("cut1: a ride in ride_json_metrics has a null gc_data_flags")
    flags = flags.select(
        "athlete_id", "ride_idx",
        (pl.col("gc_data_flags").str.slice(P_FLAG_INDEX, 1) == "P").alias("has_p_flag"),
    )
    pf = pq.ParquetFile(mmp_path)
    parts = [
        pl.from_arrow(
            pf.read_row_group(i, columns=["athlete_id", "ride_idx", "power_mmp_w"])
        ).select("athlete_id", "ride_idx", pl.col("power_mmp_w").list.len().alias("power_mmp_n"))
        for i in range(pf.num_row_groups)
    ]
    curves = pl.concat(parts, how="vertical")
    return flags.join(curves, on=["athlete_id", "ride_idx"], how="left", validate="1:1")


def cut1_reason_expr() -> pl.Expr:
    has_power = pl.col("has_p_flag")
    dur = pl.col("workout_time_s")
    return (
        pl.when(~has_power)
        .then(pl.lit(CUT1_POWERLESS))
        .when(dur.is_null())
        .then(pl.lit(CUT1_POWERED_DURATION_MISSING))
        .when(dur >= LONG_RIDE_DURATION_S)
        .then(pl.lit(CUT1_QUALIFYING_LONG))
        .when(dur >= QUALIFYING_RIDE_DURATION_S)
        .then(pl.lit(CUT1_QUALIFYING))
        .otherwise(pl.lit(CUT1_POWERED_SHORT))
        .alias("cut1_reason")
    )


def cut1_ride_table(
    metrics: pl.DataFrame,
    mmp_counts: pl.DataFrame,
    surviving_ay: pl.DataFrame,
    excluded_keys: pl.DataFrame,
) -> pl.DataFrame:
    surv = surviving_ay.select(AY_KEY).unique()
    rides = (
        metrics.select(RIDE_KEY + ["workout_time_s"])
        .join(surv, on=AY_KEY, how="inner")
        .join(
            mmp_counts.select(["athlete_id", "ride_idx", "power_mmp_n", "has_p_flag"]),
            on=["athlete_id", "ride_idx"],
            how="left",
        )
        .join(excluded_keys.select(RIDE_KEY).unique(), on=RIDE_KEY, how="anti")
    )
    rides = rides.with_columns(cut1_reason_expr())
    return rides.with_columns(
        pl.col("cut1_reason").is_in([CUT1_QUALIFYING_LONG, CUT1_QUALIFYING]).alias("is_qualifying"),
        (pl.col("cut1_reason") == CUT1_QUALIFYING_LONG).alias("is_long"),
    )


def cut1_counts(rides: pl.DataFrame, surviving_ay: pl.DataFrame) -> pl.DataFrame:
    counts = rides.group_by(AY_KEY).agg(
        pl.col("is_qualifying").sum().cast(pl.Int64).alias("n_qualifying_rides"),
        pl.col("is_long").sum().cast(pl.Int64).alias("n_long_rides"),
    )
    return (
        surviving_ay.select(AY_KEY)
        .unique(maintain_order=True)
        .join(counts, on=AY_KEY, how="left")
        .with_columns(pl.col("n_qualifying_rides", "n_long_rides").fill_null(0).cast(pl.Int64))
        .select(COUNT_COLUMNS)
    )


def recount_cut1(
    excluded_keys: pl.DataFrame, surviving_ay: pl.DataFrame, metrics_path: Path, mmp_path: Path
) -> pl.DataFrame:
    metrics = pl.read_parquet(metrics_path, columns=RIDE_KEY + ["workout_time_s"])
    rides = cut1_ride_table(metrics, mmp_point_counts(mmp_path), surviving_ay, excluded_keys)
    return cut1_counts(rides, surviving_ay)


def flag_below_threshold(recount: pl.DataFrame) -> pl.DataFrame:
    return recount.filter(
        (pl.col("n_qualifying_rides") < MIN_QUALIFYING_RIDES)
        | (pl.col("n_long_rides") < MIN_LONG_RIDES)
    )


def recount_cut1_active_window(
    excluded_keys: pl.DataFrame, surviving_ay: pl.DataFrame, hmm_path: Path
) -> pl.DataFrame:
    hmm = pl.read_parquet(hmm_path).select(
        ["athlete_id", "year", "ride_idx", "active_start_s", "active_end_s", "skipped"]
    )
    n_null_skipped = hmm["skipped"].null_count()
    if n_null_skipped:
        raise AssertionError(
            f"recount_cut1_active_window: {n_null_skipped} row(s) in {Path(hmm_path).name} have a null `skipped` -- the ride would be dropped from the recount (and from step_20f's ledger and step_20g's survivor filter) unrecorded. Fix step_20d/20e."
        )
    kept = hmm.filter(~pl.col("skipped"))
    n_null_bound = kept.filter(
        pl.col("active_start_s").is_null() | pl.col("active_end_s").is_null()
    ).height
    if n_null_bound:
        raise AssertionError(
            f"recount_cut1_active_window: {n_null_bound} non-skipped row(s) in {Path(hmm_path).name} have a null active-window bound -- the ride would read as non-qualifying. Fix step_20d/20e."
        )
    bad_bound = kept.filter(
        ~pl.col("active_start_s").cast(pl.Float64).is_finite()
        | ~pl.col("active_end_s").cast(pl.Float64).is_finite()
    )
    if bad_bound.height:
        raise AssertionError(
            f"recount_cut1_active_window: {bad_bound.height} non-skipped row(s) in {Path(hmm_path).name} have a non-finite (NaN/inf) active-window bound -- polars orders NaN above every number, so the ride would silently qualify. Fix step_20d/20e; e.g. {bad_bound.select(RIDE_KEY).head(3).to_dicts()}"
        )
    clean_rides = (
        kept.join(surviving_ay.select(AY_KEY).unique(), on=AY_KEY, how="inner")
        .join(excluded_keys.select(RIDE_KEY).unique(), on=RIDE_KEY, how="anti")
        .with_columns((pl.col("active_end_s") - pl.col("active_start_s")).alias("active_window_s"))
        .with_columns(
            (pl.col("active_window_s") >= QUALIFYING_RIDE_DURATION_S).alias("is_qualifying"),
            (pl.col("active_window_s") >= LONG_RIDE_DURATION_S).alias("is_long"),
        )
    )
    return cut1_counts(clean_rides, surviving_ay)


def recount_cut1_shipped(partitions: Iterable[tuple[str, pl.DataFrame]]) -> pl.DataFrame:
    parts = []
    for aid, df in partitions:
        missing = {"year", "ride_idx", "time_s"} - set(df.columns)
        if missing:
            raise AssertionError(f"recount_cut1_shipped: partition {aid} lacks {sorted(missing)}")
        per_ride = df.group_by(["year", "ride_idx"]).agg(
            pl.len().alias("n_rows"),
            pl.col("time_s").min().alias("t_min"),
            pl.col("time_s").max().alias("t_max"),
            pl.col("time_s").n_unique().alias("t_unique"),
        )
        bad = per_ride.filter(
            (pl.col("t_min") != 0)
            | (pl.col("t_unique") != pl.col("n_rows"))
            | (pl.col("t_max") + 1 != pl.col("n_rows"))
        )
        if bad.height:
            raise AssertionError(
                f"recount_cut1_shipped: partition {aid} has {bad.height} ride(s) whose time_s is not 0..N-1 contiguous -- row count is not the active-window duration; e.g. {bad.head(3).to_dicts()}"
            )
        parts.append(
            per_ride.select(
                pl.lit(aid).alias("athlete_id"),
                pl.col("year").cast(pl.Int64),
                pl.col("ride_idx").cast(pl.Int64),
                "n_rows",
            )
        )
    if not parts:
        raise AssertionError("recount_cut1_shipped: no partitions -- nothing shipped to count")
    rides = pl.concat(parts, how="vertical")
    n_dup = rides.height - rides.select(RIDE_KEY).n_unique()
    if n_dup:
        raise AssertionError(
            f"recount_cut1_shipped: {n_dup} ride key(s) appear in more than one partition"
        )
    return (
        rides.group_by(AY_KEY)
        .agg(
            (pl.col("n_rows") >= QUALIFYING_RIDE_DURATION_S)
            .sum()
            .cast(pl.Int64)
            .alias("n_qualifying_rides"),
            (pl.col("n_rows") >= LONG_RIDE_DURATION_S).sum().cast(pl.Int64).alias("n_long_rides"),
            pl.len().cast(pl.Int64).alias("n_rides_shipped"),
        )
        .sort(AY_KEY)
    )


