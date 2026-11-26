"""Step 06: MMP plausibility. Each live ride is excluded, under the first rule that applies, when its substrate spans more than MAX_WORKOUT_GRID_S (a clock jump), its 1-10 s MMP exceeds SPIKE_WATTS, its peak is an isolated spike, its 1 s MMP is a virtual-power constant, its peak is a flat top or a narrow cluster standing above the athlete-year's clean rides, or its MMP does not fall with duration (Spearman rho > 0). Cut 1 is then counted again."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import rankdata

from gcclean.build.config import (
    DEAD_MAX_RIDE_DURATION_S,
    MAX_WORKOUT_GRID_S,
    MIN_LONG_RIDES,
    MIN_QUALIFYING_RIDES,
    SCREENING_DURATIONS_S,
    SPIKE_DURATIONS_S,
    SPIKE_WATTS,
    VIRTUAL_WATTS,
)
from gcclean.build.cut1_recount import cut1_counts, cut1_ride_table, flag_below_threshold
from gcclean.build.flattop import (
    CLUSTER_WARP_RATIO,
    EXC_MAX_S,
    EXC_SUPPORT_MAX,
    MAX_SPIKE_RUN_S,
    load_artifact_thresholds,
)


STEP_STEM = "step_06_plausibility_and_ride_ledger"
TIMESTAMP_OVER_CAP_FLAG = "timestamp_span_over_cap"
FLAG_WITHOUT_OVER_CAP_COL = "flag_without_over_cap_arm"
FLAG_PRECEDENCE = [
    TIMESTAMP_OVER_CAP_FLAG,
    "mmp_suspect_spike",
    "mmp_suspect_spike_iso",
    "mmp_suspect_virtual",
    "mmp_suspect_flattop",
    "mmp_suspect_cluster",
    "mmp_suspect_shape",
]
RIDE_KEY = ["athlete_id", "year", "ride_idx"]
_MANIFEST_SCHEMA = {
    "athlete_id": pl.Utf8,
    "year": pl.Int64,
    "cut_number": pl.Utf8,
    "cut_name": pl.Utf8,
    "reason": pl.Utf8,
    "details": pl.Utf8,
}


def _cheap_flag_expressions() -> list[pl.Expr]:
    return [
        (pl.col("mmp_spike_w").list.max() > SPIKE_WATTS).fill_null(False).alias("_f_spike"),
        pl.col("mmp_spike_w")
        .list.first()
        .is_in(VIRTUAL_WATTS)
        .fill_null(False)
        .alias("_f_virtual"),
    ]


def _spearman_rho(values: np.ndarray) -> float:
    mask = np.isfinite(values)
    n = int(mask.sum())
    if n < 3:
        return float("nan")
    y = values[mask]
    x_ranks = np.arange(1, n + 1, dtype=float)
    y_ranks = rankdata(y, method="average")
    xm = x_ranks - x_ranks.mean()
    ym = y_ranks - y_ranks.mean()
    denom = float(np.sqrt((xm**2).sum() * (ym**2).sum()))
    if denom == 0.0:
        return float("nan")
    return float((xm * ym).sum() / denom)


def _artifact_flag_columns(
    rides: pl.DataFrame, min_flat_run_s: int, spike_isolation_min: float
) -> pl.DataFrame:
    if not {"flat_run_s", "flat_peak_w", "spike_iso"} <= set(rides.columns):
        return rides.with_columns(
            [
                pl.lit(False).alias("_f_flattop"),
                pl.lit(False).alias("_f_spike_iso"),
                pl.lit(False).alias("_f_cluster"),
            ]
        )
    have_cluster = {"exc_support", "n_ramp", "exc_len"} <= set(rides.columns)
    is_cluster = (
        (pl.col("exc_support") < EXC_SUPPORT_MAX)
        & (pl.col("n_ramp") == 0)
        & (pl.col("exc_len") >= 1)
        & (pl.col("exc_len") <= EXC_MAX_S)
        if have_cluster
        else pl.lit(False)
    )
    r = rides.with_columns(
        [
            (pl.col("flat_run_s") >= min_flat_run_s).alias("_is_flat"),
            (
                (pl.col("flat_run_s") <= MAX_SPIKE_RUN_S)
                & (pl.col("spike_iso") >= spike_isolation_min)
            ).alias("_is_spike"),
            is_cluster.alias("_is_cluster"),
        ]
    )
    base = (
        r.filter(~(pl.col("_is_flat") | pl.col("_is_spike") | pl.col("_is_cluster")))
        .group_by(["athlete_id", "year"])
        .agg(
            [
                pl.col("mmp_spike_w").list.get(0).max().alias("_base1"),
                pl.col("mmp_spike_w").list.get(1).max().alias("_base5"),
                pl.col("mmp_spike_w").list.get(2).max().alias("_base10"),
            ]
        )
    )
    r = r.with_row_index("_ri").join(base, on=["athlete_id", "year"], how="left")
    neg_inf = float("-inf")
    r = r.with_columns(
        pl.when(pl.col("flat_run_s") >= SPIKE_DURATIONS_S[2])
        .then(pl.col("_base10"))
        .otherwise(pl.col("_base5"))
        .alias("_flat_baseline")
    )
    r = r.with_columns(
        [
            (
                pl.col("_is_flat")
                & (pl.col("flat_peak_w") > pl.col("_flat_baseline").fill_null(neg_inf))
            ).alias("_f_flattop"),
            (
                pl.col("_is_spike") & (pl.col("flat_peak_w") > pl.col("_base1").fill_null(neg_inf))
            ).alias("_f_spike_iso"),
            (
                pl.col("_is_cluster")
                & (pl.col("flat_peak_w") > CLUSTER_WARP_RATIO * pl.col("_base1").fill_null(neg_inf))
            ).alias("_f_cluster"),
        ]
    ).sort("_ri")
    return r.drop(
        [
            "_ri",
            "_is_flat",
            "_is_spike",
            "_is_cluster",
            "_base1",
            "_base5",
            "_base10",
            "_flat_baseline",
        ]
    )


def _shape_flag_series(df: pl.DataFrame) -> pl.Series:
    n_D = len(SCREENING_DURATIONS_S)
    if len(df) == 0:
        return pl.Series("_f_shape", [], dtype=pl.Boolean)
    mmp_lists = df["mmp_9_w"].to_list()
    arr = np.full((len(df), n_D), np.nan, dtype=float)
    for i, lst in enumerate(mmp_lists):
        if lst is None:
            continue
        for j, v in enumerate(lst):
            if v is not None:
                arr[i, j] = v
    flags = np.empty(len(df), dtype=bool)
    for i in range(len(df)):
        rho = _spearman_rho(arr[i])
        flags[i] = not np.isfinite(rho) or rho > 0.0
    return pl.Series("_f_shape", flags, dtype=pl.Boolean)


def scan_flags(
    deposit: pl.DataFrame, surviving: pl.DataFrame, entry_other_keys: pl.DataFrame, out_dir
) -> tuple[pl.DataFrame, pl.DataFrame]:
    art_cols = [
        c
        for c in ("flat_run_s", "flat_peak_w", "spike_iso", "exc_support", "n_ramp", "exc_len")
        if c in deposit.columns
    ]
    rides = (
        deposit.select(RIDE_KEY + ["mmp_9_w", "mmp_spike_w", "substrate_span_s"] + art_cols)
        .join(surviving, on=["athlete_id", "year"], how="inner")
        .join(entry_other_keys, on=RIDE_KEY, how="anti")
    )
    n_rides = len(rides)
    print(
        f"Scanning {n_rides} live surviving rides for MMP plausibility (parquet deposit; residual library, other-step ledger anti-joined)."
    )
    rides = rides.with_columns(_cheap_flag_expressions())
    rides = rides.with_columns(
        (pl.col("substrate_span_s") > MAX_WORKOUT_GRID_S).alias("_f_over_cap")
    )
    bad_link = rides.filter(
        pl.col("_f_over_cap") & (pl.col("mmp_9_w").list.drop_nulls().list.len() > 0)
    )
    if bad_link.height:
        raise AssertionError(
            f"step_06: {bad_link.height} over-cap ride(s) carry a non-null mmp_9_w -- the step_12 span cap and compute_mmp disagree; e.g. {bad_link.select(RIDE_KEY).head(3).to_dicts()}"
        )
    min_flat_run_s, spike_isolation_min = load_artifact_thresholds(out_dir)
    print(
        f"Artifact thresholds: MIN_FLAT_RUN_S={min_flat_run_s}, SPIKE_ISOLATION_MIN={spike_isolation_min}"
    )
    rides = _artifact_flag_columns(rides, min_flat_run_s, spike_isolation_min)
    flagged_by_lower_arm = (
        pl.col("_f_spike")
        | pl.col("_f_spike_iso")
        | pl.col("_f_virtual")
        | pl.col("_f_flattop")
        | pl.col("_f_cluster")
    )
    need_shape = rides.filter(~flagged_by_lower_arm)
    shape_flags = _shape_flag_series(need_shape)
    need_shape = need_shape.with_columns(shape_flags).select(RIDE_KEY + ["_f_shape"])
    rides = rides.join(need_shape, on=RIDE_KEY, how="left").with_columns(
        pl.col("_f_shape").fill_null(False)
    )
    lower_arms = (
        pl.when(pl.col("_f_spike"))
        .then(pl.lit("mmp_suspect_spike"))
        .when(pl.col("_f_spike_iso"))
        .then(pl.lit("mmp_suspect_spike_iso"))
        .when(pl.col("_f_virtual"))
        .then(pl.lit("mmp_suspect_virtual"))
        .when(pl.col("_f_flattop"))
        .then(pl.lit("mmp_suspect_flattop"))
        .when(pl.col("_f_cluster"))
        .then(pl.lit("mmp_suspect_cluster"))
        .when(pl.col("_f_shape"))
        .then(pl.lit("mmp_suspect_shape"))
        .otherwise(None)
    )
    rides = rides.with_columns(lower_arms.alias(FLAG_WITHOUT_OVER_CAP_COL)).with_columns(
        pl.when(pl.col("_f_over_cap"))
        .then(pl.lit(TIMESTAMP_OVER_CAP_FLAG))
        .otherwise(pl.col(FLAG_WITHOUT_OVER_CAP_COL))
        .alias("flag")
    )
    unlabelled = rides.filter(pl.col("_f_over_cap") & pl.col(FLAG_WITHOUT_OVER_CAP_COL).is_null())
    if unlabelled.height:
        raise AssertionError(
            f"step_06: {unlabelled.height} over-cap ride(s) would NOT be cut by any MMP arm without {TIMESTAMP_OVER_CAP_FLAG} -- the span arm would change the cohort, not only the label; e.g. {unlabelled.select(RIDE_KEY).head(3).to_dicts()}"
        )
    mid = rides.filter(
        (pl.col("substrate_span_s") > DEAD_MAX_RIDE_DURATION_S)
        & (pl.col("substrate_span_s") <= MAX_WORKOUT_GRID_S)
    )
    n_mid_flagged = mid.filter(pl.col("flag").is_not_null()).height
    print(
        f"Rides with substrate span in ({DEAD_MAX_RIDE_DURATION_S}, {MAX_WORKOUT_GRID_S}] s (over the 24 h ride cap, under the clock-jump threshold; NOT cut by {TIMESTAMP_OVER_CAP_FLAG}): {mid.height} ({n_mid_flagged} cut by an MMP arm, {mid.height - n_mid_flagged} pass)"
    )
    flagged = (
        rides.filter(pl.col("flag").is_not_null())
        .select(
            RIDE_KEY
            + [
                "flag",
                pl.lit(STEP_STEM).alias("excluded_at"),
                pl.lit(None, dtype=pl.Utf8).alias("details"),
            ]
        )
        .sort(RIDE_KEY)
    )
    counts_map = {
        row["flag"]: row["n"]
        for row in flagged.group_by("flag").agg(pl.len().alias("n")).iter_rows(named=True)
    }
    print("Flag counts (first-match precedence, one flag per ride):")
    for f in FLAG_PRECEDENCE:
        print(f"  {f:<24s}: {counts_map.get(f, 0):>8d}")
    pct = 100.0 * len(flagged) / n_rides if n_rides else 0.0
    print(f"Total rides flagged:     {len(flagged):>8d} ({pct:.2f}% of live)")
    return (flagged, rides.select(RIDE_KEY + ["substrate_span_s", FLAG_WITHOUT_OVER_CAP_COL]))


IMPACT_COLUMNS = [
    "athlete_id",
    "year",
    "n_over_cap_rides",
    "n_qualifying_rides",
    "n_long_rides",
    "n_qualifying_rides_without_cut",
    "n_long_rides_without_cut",
    "pushed_below_cut1",
]


def over_cap_ay_impact(
    over_cap_keys: pl.DataFrame,
    full_ledger_keys: pl.DataFrame,
    entry_surviving: pl.DataFrame,
    metrics: pl.DataFrame,
    mmp_counts: pl.DataFrame,
) -> pl.DataFrame:
    ays = (
        over_cap_keys.group_by(["athlete_id", "year"])
        .agg(pl.len().cast(pl.Int64).alias("n_over_cap_rides"))
        .join(entry_surviving.select(["athlete_id", "year"]), on=["athlete_id", "year"], how="semi")
    )
    if ays.height == 0:
        return pl.DataFrame(
            schema={
                c: pl.Utf8
                if c == "athlete_id"
                else pl.Boolean
                if c == "pushed_below_cut1"
                else pl.Int64
                for c in IMPACT_COLUMNS
            }
        )
    with_cut = cut1_counts(cut1_ride_table(metrics, mmp_counts, ays, full_ledger_keys), ays)
    ledger_without = full_ledger_keys.select(RIDE_KEY).join(
        over_cap_keys.select(RIDE_KEY), on=RIDE_KEY, how="anti"
    )
    without = cut1_counts(cut1_ride_table(metrics, mmp_counts, ays, ledger_without), ays)
    out = ays.join(with_cut, on=["athlete_id", "year"], how="left").join(
        without.rename(
            {
                "n_qualifying_rides": "n_qualifying_rides_without_cut",
                "n_long_rides": "n_long_rides_without_cut",
            }
        ),
        on=["athlete_id", "year"],
        how="left",
    )
    fails = (pl.col("n_qualifying_rides") < MIN_QUALIFYING_RIDES) | (
        pl.col("n_long_rides") < MIN_LONG_RIDES
    )
    passes_without = (pl.col("n_qualifying_rides_without_cut") >= MIN_QUALIFYING_RIDES) & (
        pl.col("n_long_rides_without_cut") >= MIN_LONG_RIDES
    )
    return (
        out.with_columns((fails & passes_without).alias("pushed_below_cut1"))
        .select(IMPACT_COLUMNS)
        .sort(["athlete_id", "year"])
    )


def build_manifest(recount: pl.DataFrame) -> pl.DataFrame:
    flagged = flag_below_threshold(recount)
    if len(flagged) == 0:
        return pl.DataFrame(schema=_MANIFEST_SCHEMA)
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
                "cut_number": "plausibility",
                "cut_name": "plausibility_recount",
                "reason": "insufficient_rides_after_plausibility",
                "details": "; ".join(reasons),
            }
        )
    return pl.DataFrame(rows, schema=_MANIFEST_SCHEMA)


def plausibility_and_recount(
    out: Path,
    ay_tk: pl.DataFrame,
    ledger: pl.DataFrame,
    deposit: pl.DataFrame,
    over_cap: pl.DataFrame,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Step 06. Writes excl/04_plausibility, timestamp_span_over_cap_ays,
    manifest_plausibility_recount and tk_ay/05_plausibility. `over_cap` is step 12's list of
    rides whose substrate spans more than MAX_WORKOUT_GRID_S; they are excluded here, first in
    the rule order. Returns the athlete-year table and the ledger."""
    from gcclean.build.ay_cuts import _write_json, apply_ay_cut
    from gcclean.build.cut1_recount import mmp_point_counts, recount_cut1
    from gcclean.common import halt

    entry_surviving = ay_tk.filter(pl.col("status") == "surviving").select(["athlete_id", "year"])
    entry_other = ledger.filter(pl.col("excluded_at") != STEP_STEM).select(RIDE_KEY).unique()
    if (
        over_cap.join(entry_other, on=RIDE_KEY, how="semi").height
        or over_cap.join(entry_surviving, on=["athlete_id", "year"], how="anti").height
    ):
        halt("step 12's over-cap rides are not all live at step 06")
    flagged, _scanned = scan_flags(deposit, entry_surviving, entry_other, out)
    over_cap_rows = over_cap.select(
        RIDE_KEY
        + [
            pl.lit(TIMESTAMP_OVER_CAP_FLAG).alias("flag"),
            pl.lit(STEP_STEM).alias("excluded_at"),
            pl.lit(None, dtype=pl.Utf8).alias("details"),
        ]
    )
    flagged = pl.concat([flagged, over_cap_rows]).sort(RIDE_KEY)
    ledger = pl.concat(
        [ledger.filter(pl.col("excluded_at") != STEP_STEM), flagged.select(ledger.columns)],
        how="vertical",
    ).sort(RIDE_KEY)
    ledger.write_parquet(out / "excl" / "04_plausibility.parquet")
    full_keys = ledger.select(RIDE_KEY).unique()
    metrics = pl.read_parquet(
        out / "ride_json_metrics.parquet", columns=RIDE_KEY + ["workout_time_s"]
    )
    mmp_counts = mmp_point_counts(out / "ride_json_power_mmp.parquet")
    over_cap_ay_impact(
        over_cap.select(RIDE_KEY), full_keys, entry_surviving, metrics, mmp_counts
    ).write_parquet(out / "timestamp_span_over_cap_ays.parquet")
    recount = recount_cut1(
        full_keys,
        entry_surviving,
        out / "ride_json_metrics.parquet",
        out / "ride_json_power_mmp.parquet",
    )
    manifest = build_manifest(recount).sort(["athlete_id", "year"])
    manifest.write_parquet(out / "manifest_plausibility_recount.parquet")
    ay, entries = apply_ay_cut(ay_tk, manifest)
    ay.write_parquet(out / "tk_ay" / "05_plausibility.parquet")
    _write_json(entries, out / "cut_log" / "06.json")
    counts = dict(flagged.group_by("flag").len().iter_rows())
    print(
        f"step 06: {flagged.height} rides excluded {counts}; recount cut {manifest.height} "
        f"athlete-years; {ay.filter(pl.col('status') == 'surviving').height} remain"
    )
    return ay, ledger
