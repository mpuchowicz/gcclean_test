"""Step 10b: every ride the substrate could not use is excluded with its disposition as the reason, and Cut 1 is counted again on the rides that remain; an athlete-year that now falls below the thresholds is cut."""

from __future__ import annotations

from pathlib import Path

import polars as pl

from gcclean.common import halt

from gcclean.build.config import MIN_LONG_RIDES, MIN_QUALIFYING_RIDES
from gcclean.build.substrate import DISPOSITION_TO_FLAG as DISPOSITION_FLAG


STEP_NAME = "step_10b"
STEP_LABEL = "step_10b_dispositions_and_recount"
MANIFEST_SCHEMA = {
    "athlete_id": pl.Utf8,
    "year": pl.Int64,
    "step": pl.Utf8,
    "cut_number": pl.Utf8,
    "cut_name": pl.Utf8,
    "reason": pl.Utf8,
    "details": pl.Utf8,
}


def build_ledger_rows(dispositions: pl.DataFrame) -> pl.DataFrame:
    nonmat = dispositions.filter(pl.col("disposition") != "materialized")
    return nonmat.with_columns(
        [
            pl.col("disposition").replace_strict(DISPOSITION_FLAG).alias("flag"),
            pl.lit(STEP_LABEL).alias("excluded_at"),
            pl.col("detail").alias("details"),
        ]
    ).select(["athlete_id", "year", "ride_idx", "flag", "excluded_at", "details"])


def build_manifest(flagged: pl.DataFrame) -> pl.DataFrame:
    if flagged.height == 0:
        return pl.DataFrame(schema=MANIFEST_SCHEMA)
    rows = []
    for row in flagged.iter_rows(named=True):
        reasons = []
        if row["n_qualifying_rides"] < MIN_QUALIFYING_RIDES:
            reasons.append(f"qualifying_rides={row['n_qualifying_rides']}<{MIN_QUALIFYING_RIDES}")
        if row["n_long_rides"] < MIN_LONG_RIDES:
            reasons.append(f"long_rides={row['n_long_rides']}<{MIN_LONG_RIDES}")
        rows.append(
            {
                "athlete_id": row["athlete_id"],
                "year": row["year"],
                "step": STEP_NAME,
                "cut_number": "1",
                "cut_name": "ride_count_recount",
                "reason": "insufficient_rides_after_gcworking_dispositions",
                "details": "; ".join(reasons),
            }
        )
    return pl.DataFrame(rows, schema=MANIFEST_SCHEMA)


def dispositions_and_recount(
    out: Path, ay_tk: pl.DataFrame, ledger: pl.DataFrame, dispositions: pl.DataFrame
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Step 10b. Writes excl/03_dispositions, manifest_phase2_cuts and tk_ay/04_cut1_recount.
    Returns the athlete-year table and the ledger."""
    from gcclean.build.ay_cuts import apply_ay_cut, _write_json
    from gcclean.build.cut1_recount import flag_below_threshold, recount_cut1

    key = ["athlete_id", "year", "ride_idx"]
    rows = build_ledger_rows(dispositions)
    ledger = pl.concat(
        [ledger.filter(pl.col("excluded_at") != STEP_LABEL), rows.select(ledger.columns)],
        how="vertical",
    ).sort(key)
    ledger.write_parquet(out / "excl" / "03_dispositions.parquet")
    surviving = ay_tk.filter(pl.col("status") == "surviving").select(["athlete_id", "year"])
    recount = recount_cut1(
        ledger.select(key).unique(),
        surviving,
        out / "ride_json_metrics.parquet",
        out / "ride_json_power_mmp.parquet",
    )
    manifest = build_manifest(flag_below_threshold(recount)).sort(["athlete_id", "year"])
    manifest.write_parquet(out / "manifest_phase2_cuts.parquet")
    ay, entries = apply_ay_cut(ay_tk, manifest)
    ay.write_parquet(out / "tk_ay" / "04_cut1_recount.parquet")
    _write_json(entries, out / "cut_log" / "10b.json")
    n_left = ay.filter(pl.col("status") == "surviving").height
    if n_left == 0:
        halt("the Cut 1 recount cut every athlete-year")
    n_err = dispositions.filter(pl.col("disposition") == "errored").height
    print(
        f"step 10b: {rows.height} rides excluded by disposition ({n_err} unreadable CSVs); "
        f"recount cut {manifest.height} athlete-years; {n_left} remain"
    )
    return ay, ledger
