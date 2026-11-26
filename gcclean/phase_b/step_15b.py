"""
Step 15b -- Cohort descriptives of the ride characterization: rides per AY, ride power, and
the FPCA-modelled curves' QP and tie-break disclosure, stratified pooled / male / female.

Built from step 15a's deposits. A stratum's rows are the athletes whose sex in the athletes table is
that stratum, taken in the deposit's row order (athlete_id, year, ride_idx), so each
statistic accumulates in a fixed order.

Outputs:
    descr_rides_per_ay         AY-stratum summary: 3 strata x 1 metric (rides_per_ay) x 8
                               statistics = 24 rows
    descr_ride_power           ride-power stratum summary: 3 strata x
                               DESCR_RIDE_POWER_METRICS (10) x 8 statistics = 240 rows
    modelled_curve_disclosure  one row per stratum: the FPCA-modelled curves' tie-break and QP
                               solver counts over the stratum's athletes (n_athletes,
                               n_athletes_qp_optimal, n_athletes_qp_nonoptimal,
                               n_athletes_qp_bound_unknown, n_athletes_qp_constraint_bound,
                               n_values_nudged, n_athletes_nudged, n_curve_ties,
                               n_curve_upward_violations, max_curve_upward_violation_wkg),
                               from per_athlete_modelled_curve; the counts step 15a's
                               receipt reports, deposited as data. Upward violations are
                               rises above step 15a's CURVE_RISE_TOL_WKG; step 15a halts on
                               any, so a completed run carries 0 and 0.0

Inputs (READS): per_ride_metrics and per_athlete_modelled_curve (step 15a), cohort_ays
(phase A), athlete_meta (the deposit's athletes table; sex).

# Failure modes this code guards against (each would otherwise give a plausible-looking wrong value):
# - Stratified tables silently dropping athletes with a missing or unknown sex.
#   Handling: athlete_meta.check_sex_known HALTs before any table if a ride or cohort
#   athlete (full set of both) has no row in the athletes table or a sex outside {male, female};
#   step 15a's finish runs the same check before 15a writes.
# - Duplicate athlete_id in the athletes table fanning out the sex split.
#   Handling: require_unique_athlete_ids RAISES before any use.
# - Tie-break and QP solver counts kept only as receipt prose.
#   Handling: modelled_curve_disclosure deposits them per stratum; disclosure_counts RAISES
#   on a null status, tie or violation value, unless the stratum's athletes each carry one
#   QP status, one bound value and one tie / violation count, on an empty stratum, unless
#   optimal + non-optimal = n_athletes, and unless pooled counts equal male + female.
# - Non-finite values summarised as if absent.
#   Handling: summary_statistics drops nulls (counted out) and RAISES on NaN / inf.
# - Float accumulation order of the statistics.
#   Handling: every group's rows come in a fixed order (the deposit's sort order) and every
#   group_by keeps order (maintain_order=True).
"""
from __future__ import annotations

import polars as pl

from gcclean.phase_b.config import STRATA
from gcclean.phase_b.athlete_meta import check_sex_known, require_unique_athlete_ids
from gcclean.phase_b.ride_curves import CURVE_SOURCE_NUDGED
from gcclean.phase_b.summary_statistics import STATISTICS, summary_statistics

# The metrics descr_ride_power summarises (8 statistics x 3 strata each).
DESCR_RIDE_POWER_METRICS = (
    "active_window_mean_power_w", "active_window_mean_power_wkg",
    "active_window_nongap_mean_power_w", "active_window_nongap_mean_power_wkg",
    "live_mean_power_w", "live_mean_power_wkg",
    "live_nongap_mean_power_w", "live_nongap_mean_power_wkg",
    "gap_n_samples_s", "live_gap_n_samples_s",
)

READS = {
    "per_ride_metrics": ["athlete_id", "year", "ride_idx", "active_window_n_samples_s",
                         *DESCR_RIDE_POWER_METRICS],
    "per_athlete_modelled_curve": ["athlete_id", "anchor_idx", "source", "score_status",
                                   "monotone_constraint_bound", "n_curve_ties",
                                   "n_curve_upward_violations",
                                   "max_curve_upward_violation_wkg"],
    "cohort_ays": ["athlete_id", "year"],
    "athlete_meta": ["athlete_id", "sex"],
}
OUTPUTS = {
    "descr_rides_per_ay": "outputs/descr_rides_per_ay.parquet",
    "descr_ride_power": "outputs/descr_ride_power.parquet",
    "modelled_curve_disclosure": "outputs/modelled_curve_disclosure.parquet",
}

_DESCR_SCHEMA = {"stratum": pl.String, "metric": pl.String,
                 "statistic": pl.String, "value": pl.Float64}
DISCLOSURE_SCHEMA = {
    "stratum": pl.String, "n_athletes": pl.Int64,
    "n_athletes_qp_optimal": pl.Int64, "n_athletes_qp_nonoptimal": pl.Int64,
    "n_athletes_qp_bound_unknown": pl.Int64, "n_athletes_qp_constraint_bound": pl.Int64,
    "n_values_nudged": pl.Int64, "n_athletes_nudged": pl.Int64,
    "n_curve_ties": pl.Int64, "n_curve_upward_violations": pl.Int64,
    "max_curve_upward_violation_wkg": pl.Float64,
}


def stratum_ids(md: pl.DataFrame, stratum: str) -> list[str] | None:
    """The athlete_ids of a sex stratum; None for pooled (every row)."""
    if stratum == "pooled":
        return None
    g = "male" if stratum == "male" else "female"
    return md.filter(pl.col("sex") == g)["athlete_id"].to_list()


def in_stratum(frame, ids: list[str] | None):
    """The frame's rows of the stratum's athletes, in the frame's row order."""
    return frame if ids is None else frame.filter(pl.col("athlete_id").is_in(ids))


def _stratum_describe(df: pl.DataFrame, value_col: str) -> dict[str, float | None]:
    """Eight-statistic summary (summary_statistics: nulls dropped and counted out, any
    NaN / inf RAISES), as float (None where undefined, e.g. sd of one value)."""
    stats = summary_statistics(df, value_col)
    return {k: (None if stats[k] is None else float(stats[k])) for k in STATISTICS}


def descr_rides_per_ay(per_ride_metrics: pl.DataFrame, md: pl.DataFrame) -> pl.DataFrame:
    ay_rides = (per_ride_metrics.group_by(["athlete_id", "year"])
                                .agg(rides_per_ay = pl.len())
                                .sort(["athlete_id", "year"]))
    rows = []
    for stratum in STRATA:
        sub = in_stratum(ay_rides, stratum_ids(md, stratum))
        stats = _stratum_describe(sub, "rides_per_ay")
        for stat_name, val in stats.items():
            rows.append({"stratum": stratum, "metric": "rides_per_ay",
                          "statistic": stat_name, "value": val})
    return pl.DataFrame(rows, schema=_DESCR_SCHEMA)


def descr_ride_power(per_ride_metrics: pl.DataFrame, md: pl.DataFrame) -> pl.DataFrame:
    """Pooled / male / female mean, sd and quartiles of ride-level mean power, for the
    active-window and live-only means, gap-inclusive and gap-exclusive, plus the gap second
    counts."""
    metrics = list(DESCR_RIDE_POWER_METRICS)
    rows = []
    for stratum in STRATA:
        sub = in_stratum(per_ride_metrics, stratum_ids(md, stratum))
        for m in metrics:
            stats = _stratum_describe(sub, m)
            for stat_name, val in stats.items():
                rows.append({"stratum": stratum, "metric": m,
                              "statistic": stat_name, "value": val})
    out = pl.DataFrame(rows, schema=_DESCR_SCHEMA)
    if out.height != len(STRATA) * len(metrics) * len(STATISTICS):
        raise SystemExit(f"\n[step_15b] descr_ride_power has {out.height} rows\n")
    return out


def disclosure_counts(curve_df: pl.DataFrame, md: pl.DataFrame) -> pl.DataFrame:
    """modelled_curve_disclosure: per stratum, over the stratum's athletes in
    per_athlete_modelled_curve, the counts behind step 15a's receipt: athletes by QP solver
    status (optimal, non-optimal, bound unknown = a null monotone_constraint_bound, which is
    an optimal_inaccurate solve) and constraint-bound; nudged values and the athletes with
    one; curve ties, and the upward violations before the tie-break with the largest one
    (0.0 when none). An upward violation is a rise above step 15a's CURVE_RISE_TOL_WKG;
    step 15a halts on any, so a completed run carries 0 and 0.0 in those two columns, and a
    rise at or below the tolerance is counted as a tie.

    The per-athlete columns repeat on every curve row; RAISE on a null in any of them
    except monotone_constraint_bound (whose null is the declared optimal_inaccurate marker),
    and unless each athlete carries one value of each. RAISE on an empty stratum, unless
    optimal + non-optimal = n_athletes in every stratum, and unless pooled counts equal
    male + female."""
    per_ath_cols = ["score_status", "monotone_constraint_bound", "n_curve_ties",
                    "n_curve_upward_violations", "max_curve_upward_violation_wkg"]
    non_null = [c for c in per_ath_cols if c != "monotone_constraint_bound"]
    nulls = {c: int(curve_df[c].null_count()) for c in non_null if curve_df[c].null_count()}
    if nulls:
        raise SystemExit(f"\n[step_15b] HALT: null value(s) in per_athlete_modelled_curve "
                         f"{nulls}; a null would drop out of the disclosure counts\n")
    per = (curve_df.sort(["athlete_id", "anchor_idx"])
           .group_by("athlete_id", maintain_order=True)
           .agg(*[pl.col(c).n_unique().alias(f"_{c}") for c in per_ath_cols],
                *[pl.col(c).first() for c in per_ath_cols],
                (pl.col("source") == CURVE_SOURCE_NUDGED).sum().cast(pl.Int64)
                .alias("nudged")))
    split = per.filter(pl.any_horizontal([pl.col(f"_{c}") != 1 for c in per_ath_cols]))
    if split.height:
        raise SystemExit(
            f"\n[step_15b] HALT: {split.height} athlete(s) carry more than one QP status, "
            f"bound or tie / violation value across their curve rows; e.g. "
            f"{split['athlete_id'].head(3).to_list()}\n")
    per = per.join(md, on="athlete_id", how="left")
    rows = []
    for stratum in STRATA:
        sub = per if stratum == "pooled" else per.filter(pl.col("sex") == stratum)
        if not sub.height:
            raise SystemExit(f"\n[step_15b] HALT: stratum {stratum} has no athletes in "
                             f"per_athlete_modelled_curve\n")
        bound = sub["monotone_constraint_bound"]
        up = sub["max_curve_upward_violation_wkg"].cast(pl.Float64)
        rows.append({
            "stratum": stratum,
            "n_athletes": sub.height,
            "n_athletes_qp_optimal": int((sub["score_status"] == "optimal").sum()),
            "n_athletes_qp_nonoptimal": int((sub["score_status"] != "optimal").sum()),
            "n_athletes_qp_bound_unknown": int(bound.is_null().sum()),
            "n_athletes_qp_constraint_bound": int(bound.fill_null(False).sum()),
            "n_values_nudged": int(sub["nudged"].sum()),
            "n_athletes_nudged": int((sub["nudged"] > 0).sum()),
            "n_curve_ties": int(sub["n_curve_ties"].sum()),
            "n_curve_upward_violations": int(sub["n_curve_upward_violations"].sum()),
            "max_curve_upward_violation_wkg": float(up.max()),
        })
    out = pl.DataFrame(rows, schema=DISCLOSURE_SCHEMA)
    counts = [c for c, t in DISCLOSURE_SCHEMA.items() if t == pl.Int64]
    by = {r["stratum"]: r for r in out.to_dicts()}
    split_qp = [s for s, r in by.items()
                if r["n_athletes_qp_optimal"] + r["n_athletes_qp_nonoptimal"] != r["n_athletes"]]
    if split_qp:
        raise SystemExit(f"\n[step_15b] HALT: modelled_curve_disclosure optimal + non-optimal "
                         f"!= n_athletes in {split_qp}\n")
    bad = [c for c in counts if by["pooled"][c] != by["male"][c] + by["female"][c]]
    if bad:
        raise SystemExit(f"\n[step_15b] HALT: modelled_curve_disclosure pooled != male + "
                         f"female for {bad}\n")
    return out


def receipt(per_ride_metrics: pl.DataFrame) -> str:
    """Receipt text: the cohort's ride, second and gap-second totals."""
    return "\n".join([
        "# step_15b receipt",
        "",
        f"- Rides: {per_ride_metrics.height}; active-window seconds: "
        f"{int(per_ride_metrics['active_window_n_samples_s'].sum())}; zero-filled gap "
        f"seconds: {int(per_ride_metrics['gap_n_samples_s'].sum())}.",
        "",
    ])


def transform(inputs: dict) -> dict:
    metadata = require_unique_athlete_ids(
        inputs["athlete_meta"].collect()).select(["athlete_id", "sex"])
    md = metadata.unique(maintain_order=True)
    cohort = inputs["cohort_ays"].collect()
    per_ride_metrics = inputs["per_ride_metrics"].collect()
    curve_df = inputs["per_athlete_modelled_curve"].collect()
    try:
        check_sex_known(per_ride_metrics.select("athlete_id"), cohort, metadata)
    except ValueError as exc:
        raise SystemExit(f"\n[step_15b] HALT: {exc}\n") from exc
    return {"descr_rides_per_ay": descr_rides_per_ay(per_ride_metrics, md),
            "descr_ride_power": descr_ride_power(per_ride_metrics, md),
            "modelled_curve_disclosure": disclosure_counts(curve_df, md),
            "_receipt": receipt(per_ride_metrics)}
