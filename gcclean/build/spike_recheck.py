"""Isolated-spike, flat-top and cluster recheck after the salvage cuts: step 06's artifact rule,
with step 06's thresholds, run again on the rides left after Cuts 4 and 5. Removing a high ride
that set an athlete-year's baseline can leave an artifact that did not stand out at step 06 as
the season best; this cut catches it."""

from __future__ import annotations

import polars as pl
from gcclean.build.cut1_recount import flag_below_threshold


STEP_STEM = "step_15b_spike_recheck"
RIDE_KEY = ["athlete_id", "year", "ride_idx"]
AY_COLS = ["athlete_id", "year"]
SPIKE_RECHECK_FLAG = "mmp_suspect_spike_iso_recheck"
FLATTOP_RECHECK_FLAG = "mmp_suspect_flattop_recheck"
CLUSTER_RECHECK_FLAG = "mmp_suspect_cluster_recheck"
_MANIFEST_SCHEMA = {
    "athlete_id": pl.Utf8,
    "year": pl.Int64,
    "cut_number": pl.Utf8,
    "cut_name": pl.Utf8,
    "reason": pl.Utf8,
    "details": pl.Utf8,
}


def build_manifest(recount):
    below = flag_below_threshold(recount)
    if below.height == 0:
        return pl.DataFrame(schema=_MANIFEST_SCHEMA)
    rows = []
    for r in below.iter_rows(named=True):
        rows.append(
            {
                "athlete_id": r["athlete_id"],
                "year": r["year"],
                "cut_number": "spike_recheck",
                "cut_name": "spike_recheck_recount",
                "reason": "insufficient_rides_after_spike_recheck",
                "details": f"qualifying={r['n_qualifying_rides']} long={r['n_long_rides']}",
            }
        )
    return pl.DataFrame(rows, schema=_MANIFEST_SCHEMA)


def scan_artifact_recheck(deposit, surviving, ledger_other_keys, out_dir):
    from gcclean.build.flattop import load_artifact_thresholds
    from gcclean.build.plausibility import _artifact_flag_columns, _cheap_flag_expressions

    feat = ("flat_run_s", "flat_peak_w", "spike_iso", "exc_support", "n_ramp", "exc_len")
    missing = [c for c in feat if c not in deposit.columns]
    if missing:
        raise AssertionError(
            f"step_15b precondition: deposit lacks artifact feature(s) {missing}; the recheck "
            f"would silently no-op (re-opening the glitch class). Run step_12's trace pass."
        )
    rides = (
        deposit.select(RIDE_KEY + ["mmp_9_w", "mmp_spike_w", *feat])
        .join(surviving, on=AY_COLS, how="inner")
        .join(ledger_other_keys, on=RIDE_KEY, how="anti")
    )
    min_flat_run_s, spike_isolation_min = load_artifact_thresholds(out_dir)
    rides = rides.with_columns(_cheap_flag_expressions())
    rides = _artifact_flag_columns(rides, min_flat_run_s, spike_isolation_min)
    # Step 06's order: an isolated spike, then a flat top, then a cluster. A hard spike was
    # already cut at step 06, so it is not in this cohort.
    rides = rides.with_columns(
        pl.when(pl.col("_f_spike_iso"))
        .then(pl.lit(SPIKE_RECHECK_FLAG))
        .when(pl.col("_f_flattop"))
        .then(pl.lit(FLATTOP_RECHECK_FLAG))
        .when(pl.col("_f_cluster"))
        .then(pl.lit(CLUSTER_RECHECK_FLAG))
        .otherwise(None)
        .alias("flag")
    )
    # Step 06 removed every ride over SPIKE_WATTS; one still live means the ledger is wrong.
    if rides.filter(pl.col("_f_spike")).height:
        from gcclean.common import halt

        halt("step 15b: a live ride is over the hard-spike ceiling that step 06 removes")
    flagged = (
        rides.filter(pl.col("flag").is_not_null())
        .select(
            RIDE_KEY
            + [
                pl.col("flag"),
                pl.lit(STEP_STEM).alias("excluded_at"),
                pl.lit(None, dtype=pl.Utf8).alias("details"),
            ]
        )
        .sort(RIDE_KEY)
    )
    return flagged, rides.select(RIDE_KEY)
