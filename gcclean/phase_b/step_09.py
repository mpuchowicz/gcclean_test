"""
Step 09 -- OmPD parametric fits, one per athlete.

Fits the omni-domain power-duration model (Puchowicz, Baker & Clarke 2020, Eq. 6) to each
athlete mean W/kg curve on the 28 data-region anchors (1 s to T_JOIN_S), the same grid as
FPCA. One fit per athlete: OmPD
parameters describe individual physiology, so no cohort-mean fit is produced. Population
aggregates of the parameters live in step 10.

Output per_athlete_ompd_params, one row per athlete:
    athlete_id, mean_season_body_mass_kg, n_seasons,
    Pmax_wkg, Pmax_w, Wprime_jkg, Wprime_j, CP_wkg, CP_w, A_wkg, A_w,
    rmse, mape_pct, n_points, fit_status,
    Pmax_at_limit, Wprime_at_limit, CP_at_limit, A_at_limit,
    Pmax_minus_CP_se, Wprime_se, CP_se, A_se,
    Pmax_minus_CP_rel_se, Wprime_rel_se, CP_rel_se, A_rel_se,
    jac_cond, jac_min_rel_sensitivity, jac_rank_free, n_free_params,
    non_identifiable, non_identifiable_reasons,
    Pmax_above_mean_1s, Pmax_excess_over_mean_1s_wkg,
    n_fit_anchors_with_gap, max_gap_share_fit

The absolute columns are derived: each W/kg (J/kg) parameter times
mean_season_body_mass_kg, the mean across seasons of the season median body mass (phase A
per_athlete_mean_body_mass). No OmPD model is fit to a watts curve. *_at_limit flags a fit
variable within its at-limit band of its lower bound (kept, not excluded). *_se / *_rel_se
come from curve_fit's covariance; Pmax_minus_CP_* are on the fit variable Pmax - CP.
non_identifiable is True when no fit variable is free, on a non-finite covariance, a
rank-deficient or ill-conditioned free Jacobian, an insensitive free variable, or a +/-1 SE
band reaching zero; non_identifiable_reasons names the legs. Pmax_above_mean_1s compares
the fitted Pmax with the athlete mean curve's 1 s value (a structural disclosure: Pmax is
the t -> 0 asymptote, so it is True for most good fits; the size is
Pmax_excess_over_mean_1s_wkg). Every marker is null on a failed fit. n_fit_anchors_with_gap
and max_gap_share_fit describe zero-filled gap seconds in the fitted anchors' best windows
and are set for failed fits too.

Inputs (READS): per_athlete_28anchor, mean_body_mass, cohort_ays (phase A), athlete_meta
(the deposit's athletes table; sex).

# Failure modes this code guards against (each would otherwise give a plausible-looking wrong value):
# - Absolute columns derived from a mass that is not the deposited one.
#   Handling: deposit_invariants.check_ompd_watts RAISES unless mass, n_seasons and each
#   absolute column match per_athlete_mean_body_mass.
# - Fitted set, markers or mean fitted curve inconsistent with the inputs.
#   Handling: deposit_invariants.check_ompd_fits RAISES (fitted set == 28-anchor set,
#   markers non-null on ok fits, mean-of-fitted-curves gap <= STEP22_MAX_REL_GAP_TOL,
#   Pmax_above_mean_1s recomputed).
# - Fit set not equal to the cohort, or partial anchor sets.
#   Handling: check_fit_inputs HALTs before any fit.
# - Missing or duplicated per-athlete weight.
#   Handling: add_watt_columns RAISES on a duplicate athlete_id and HALTs on a missing one.
# - Duplicate athlete_id in the athletes table, or a null / unknown sex.
#   Handling: require_unique_athlete_ids and the sex HALT, before the frame is returned.
"""
from __future__ import annotations

import numpy as np
import polars as pl

from gcclean.phase_b.config import DATA_REGION_ANCHORS_S, N_DATA_REGION_ANCHORS
from gcclean.phase_b.athlete_meta import require_unique_athlete_ids
from gcclean.phase_b.deposit_invariants import (
    DepositInvariantError,
    check_ompd_fits,
    check_ompd_watts,
)
from gcclean.phase_b.ompd import OMPD_PARAM_NAMES, fit_ompd

READS = {
    "per_athlete_28anchor": ["athlete_id", "duration_s", "mmp_wkg", "n_gap_s_best_window",
                             "n_seasons"],
    "mean_body_mass": ["athlete_id", "n_seasons", "mean_body_mass_kg"],
    "cohort_ays": ["athlete_id", "year"],
    "athlete_meta": ["athlete_id", "sex", "yob"],
}
OUTPUTS = {"per_athlete_ompd_params": "outputs/per_athlete_ompd_params.parquet"}

# Step 06's per-(athlete, anchor) gap count: the recording-gap seconds inside the best
# window at each of the 28 anchors this step fits.
GAP_COL = "n_gap_s_best_window"
# Fit-variable SE column names: the OmPDFit attribute for "Pmax" is the fit variable
# Pmax - CP, deposited under that name.
SE_NAME: dict[str, str] = {p: ("Pmax_minus_CP" if p == "Pmax" else p)
                           for p in OMPD_PARAM_NAMES}

FIT_SCHEMA: dict[str, pl.DataType] = {
    "athlete_id": pl.String,
    "Pmax_wkg":   pl.Float64,
    "Wprime_jkg": pl.Float64,
    "CP_wkg":     pl.Float64,
    "A_wkg":      pl.Float64,
    "rmse":       pl.Float64,
    "mape_pct":   pl.Float64,
    "n_points":   pl.Int64,
    "fit_status": pl.String,
    **{f"{p}_at_limit": pl.Boolean for p in OMPD_PARAM_NAMES},
    **{f"{SE_NAME[p]}_se": pl.Float64 for p in OMPD_PARAM_NAMES},
    **{f"{SE_NAME[p]}_rel_se": pl.Float64 for p in OMPD_PARAM_NAMES},
    "jac_cond":          pl.Float64,
    "jac_min_rel_sensitivity": pl.Float64,
    "jac_rank_free":     pl.Int64,
    "n_free_params":     pl.Int64,
    "non_identifiable":  pl.Boolean,
    "non_identifiable_reasons": pl.String,
    "Pmax_above_mean_1s": pl.Boolean,
    "Pmax_excess_over_mean_1s_wkg":   pl.Float64,
    "n_fit_anchors_with_gap": pl.Int64,
    "max_gap_share_fit":      pl.Float64,
}
# Input-describing gap summary: set for every athlete, failed fits included.
INPUT_GAP_COLS: tuple[str, ...] = ("n_fit_anchors_with_gap", "max_gap_share_fit")
# Fit diagnostic / marker columns, in deposit order: NULL on a failed fit.
MARKER_COLS: tuple[str, ...] = tuple(c for c in FIT_SCHEMA if c not in (
    "athlete_id", "Pmax_wkg", "Wprime_jkg", "CP_wkg", "A_wkg",
    "rmse", "mape_pct", "n_points", "fit_status", *INPUT_GAP_COLS))


def gap_summary(durations_s: np.ndarray, gaps: np.ndarray) -> tuple[int, float]:
    """(n_fit_anchors_with_gap, max_gap_share_fit) over one athlete's fitted
    anchors. Share = gap seconds / window length."""
    d = np.asarray(durations_s, dtype=float)
    g = np.asarray(gaps, dtype=float)
    if g.size == 0 or g.shape != d.shape or not np.all(np.isfinite(g)) or np.any(g < 0):
        raise ValueError("gap counts must be finite, non-negative and one per anchor, "
                         "over at least one anchor")
    return int((g > 0).sum()), float(np.max(g / d))


def _fit_to_row(fit, key: dict, mmp_1s_wkg: float,
                gap: tuple[int, float]) -> dict:
    """One deposit row. Markers are None (null) on a failed fit; the gap summary
    describes the input and is always set."""
    row = dict(key)
    row["Pmax_wkg"]   = fit.Pmax
    row["Wprime_jkg"] = fit.Wprime
    row["CP_wkg"]     = fit.CP
    row["A_wkg"]      = fit.A
    row["rmse"]       = fit.rmse
    row["mape_pct"]   = fit.mape_pct
    row["n_points"]   = fit.n_points
    row["fit_status"] = fit.fit_status
    ok = fit.fit_status == "ok"
    for par in OMPD_PARAM_NAMES:
        row[f"{par}_at_limit"] = getattr(fit, f"{par}_at_limit")
    for par in OMPD_PARAM_NAMES:
        name = SE_NAME[par]
        row[f"{name}_se"] = getattr(fit, f"{name}_se") if ok else None
    for par in OMPD_PARAM_NAMES:
        name = SE_NAME[par]
        row[f"{name}_rel_se"] = getattr(fit, f"{name}_rel_se") if ok else None
    row["jac_cond"]         = fit.jac_cond if ok else None
    row["jac_min_rel_sensitivity"] = (
        fit.jac_min_rel_sensitivity
        if ok and np.isfinite(fit.jac_min_rel_sensitivity) else None)
    row["jac_rank_free"]    = fit.jac_rank_free
    row["n_free_params"]    = fit.n_free_params
    row["non_identifiable"] = fit.non_identifiable
    row["non_identifiable_reasons"] = fit.non_identifiable_reasons
    row["n_fit_anchors_with_gap"], row["max_gap_share_fit"] = gap
    # Fitted Pmax vs the athlete mean curve's 1 s value (first anchor, the mean of the
    # seasons' 1 s maxima; not an observed effort).
    if ok:
        row["Pmax_excess_over_mean_1s_wkg"]   = float(fit.Pmax - mmp_1s_wkg)
        row["Pmax_above_mean_1s"] = bool(fit.Pmax > mmp_1s_wkg)
    else:
        row["Pmax_excess_over_mean_1s_wkg"]   = None
        row["Pmax_above_mean_1s"] = None
    return row


def check_fit_inputs(per_ath: pl.DataFrame, cohort: pl.DataFrame) -> None:
    """HALTs before any fit runs (raise SystemExit).

    - The athlete set of the data-region curves must EQUAL the characterization
      cohort's athlete set (anti-join both ways; membership, not count).
    - Every athlete must carry exactly the N_DATA_REGION_ANCHORS data-region
      anchors, i.e. its durations are DATA_REGION_ANCHORS_S, each exactly once.
    - Every row carries a non-null, non-negative gap count.
    """
    cohort_ath = cohort.select(pl.col("athlete_id").cast(pl.String)).unique()
    curve_ath = per_ath.select(pl.col("athlete_id").cast(pl.String)).unique()
    not_in_cohort = curve_ath.join(cohort_ath, on="athlete_id", how="anti")
    not_fitted = cohort_ath.join(curve_ath, on="athlete_id", how="anti")
    if not_in_cohort.height or not_fitted.height:
        raise SystemExit(
            f"\n[step_09] HALT: fitted athlete set != characterization cohort: "
            f"{not_in_cohort.height} curve athlete(s) not in the cohort (e.g. "
            f"{not_in_cohort['athlete_id'].head(3).to_list()}), {not_fitted.height} "
            f"cohort athlete(s) with no curve (e.g. "
            f"{not_fitted['athlete_id'].head(3).to_list()}).\n")
    if GAP_COL not in per_ath.columns:
        raise SystemExit(f"\n[step_09] HALT: the 28-anchor deposit has no {GAP_COL} "
                         f"column (step 06 deposits it).\n")
    if per_ath[GAP_COL].null_count() or (per_ath[GAP_COL] < 0).any():
        raise SystemExit(f"\n[step_09] HALT: null or negative {GAP_COL} value(s) at a "
                         f"data-region anchor.\n")
    expected = list(DATA_REGION_ANCHORS_S)
    if len(expected) != N_DATA_REGION_ANCHORS:
        raise SystemExit(f"\n[step_09] HALT: config DATA_REGION_ANCHORS_S has "
                         f"{len(expected)} anchors, N_DATA_REGION_ANCHORS="
                         f"{N_DATA_REGION_ANCHORS}.\n")
    grids = (per_ath.group_by("athlete_id")
             .agg(pl.col("duration_s").cast(pl.Int64).sort().alias("d")))
    bad = [(aid, len(d)) for aid, d in grids.iter_rows() if list(d) != expected]
    if bad:
        ex = [{"athlete_id": a, "n": n} for a, n in bad[:3]]
        raise SystemExit(
            f"\n[step_09] HALT: {len(bad)} athlete(s) do not carry exactly the "
            f"{N_DATA_REGION_ANCHORS} data-region anchors {expected[0]}-"
            f"{expected[-1]} s, each once (e.g. {ex}); the fit would silently run "
            f"on a different grid.\n")


def fit_per_athlete(curves: pl.DataFrame, cohort: pl.DataFrame) -> pl.DataFrame:
    per_ath = (curves.with_columns(pl.col("duration_s").cast(pl.Int64))
               .sort(["athlete_id", "duration_s"]))
    check_fit_inputs(per_ath, cohort)
    t_first = int(DATA_REGION_ANCHORS_S[0])   # 1 s: the anchor Pmax is compared with
    rows = []
    for aid, sub in per_ath.partition_by("athlete_id", as_dict=True,
                                         maintain_order=True).items():
        aid = aid[0] if isinstance(aid, tuple) else aid
        d = sub["duration_s"].to_numpy().astype(float)
        p = sub["mmp_wkg"].to_numpy().astype(float)
        fit = fit_ompd(d, p)
        mmp_1s = float(p[d == t_first][0])
        gap = gap_summary(d, sub[GAP_COL].to_numpy())
        rows.append(_fit_to_row(fit, {"athlete_id": str(aid)}, mmp_1s, gap))
    return pl.DataFrame(rows, schema=FIT_SCHEMA).sort("athlete_id")


def add_watt_columns(per_athlete_fits: pl.DataFrame,
                     body_mass: pl.DataFrame) -> pl.DataFrame:
    """Join each athlete's weight and add W (and J for W') companion columns by
    multiplying the per-kg parameters by mean_season_body_mass_kg (phase A
    per_athlete_mean_body_mass): derived quantities, not fits to watts. Every
    fit-present athlete must join to a non-null weight; a missing one HALTs."""
    weights = body_mass.select(
        ["athlete_id", pl.col("mean_body_mass_kg").alias("mean_season_body_mass_kg"),
         pl.col("n_seasons").cast(pl.Int64)])

    n_dupes = weights.height - weights["athlete_id"].n_unique()
    if n_dupes > 0:
        dupe_ids = (
            weights.group_by("athlete_id")
            .agg(pl.len().alias("n"))
            .filter(pl.col("n") > 1)
            .sort("n", descending=True)
        )
        example_ids = dupe_ids["athlete_id"].to_list()[:5]
        raise ValueError(
            f"weights (per_athlete_mean_body_mass) carries {n_dupes} duplicate athlete_id "
            f"row(s) across {dupe_ids.height} distinct athlete_id(s) -- the "
            f"weight join below is by athlete_id, so a duplicate would silently "
            f"fan out into a double-count in per_athlete_ompd_params. Example "
            f"duplicated athlete_id(s): {example_ids}"
        )

    joined = per_athlete_fits.join(weights, on="athlete_id", how="left")
    missing = joined.filter(pl.col("mean_season_body_mass_kg").is_null()
                            | pl.col("n_seasons").is_null())
    if missing.height:
        bad = missing.select("athlete_id").unique()
        raise SystemExit(
            f"\n[step_09] HALT: {bad.height} fit-present athlete(s) have no weight. "
            f"Every fit-present athlete has a body mass locked at build (Cut 0 removes "
            f"body-mass-less AYs; step 03 asserts zero null weight cohort-wide), so a "
            f"missing one signals a broken body-mass lock (corrupt deliverable). Writing "
            f"null absolute-unit OmPD params (Pmax_w/Wprime_j/CP_w/A_w) into "
            f"per_athlete_ompd_params is refused. "
            f"e.g. {bad.head(5).to_dicts()}\n")

    return joined.with_columns([
        (pl.col("Pmax_wkg")   * pl.col("mean_season_body_mass_kg")).alias("Pmax_w"),
        (pl.col("Wprime_jkg") * pl.col("mean_season_body_mass_kg")).alias("Wprime_j"),
        (pl.col("CP_wkg")     * pl.col("mean_season_body_mass_kg")).alias("CP_w"),
        (pl.col("A_wkg")      * pl.col("mean_season_body_mass_kg")).alias("A_w"),
    ]).select([
        "athlete_id", "mean_season_body_mass_kg", "n_seasons",
        "Pmax_wkg",   "Pmax_w",
        "Wprime_jkg", "Wprime_j",
        "CP_wkg",     "CP_w",
        "A_wkg",      "A_w",
        "rmse", "mape_pct", "n_points", "fit_status",
        *MARKER_COLS, *INPUT_GAP_COLS,
    ]).sort("athlete_id")


def transform(inputs: dict) -> dict:
    curves = inputs["per_athlete_28anchor"].collect()
    body_mass = inputs["mean_body_mass"].collect()
    ath_fits = fit_per_athlete(curves, inputs["cohort_ays"].collect())
    ath_fits = add_watt_columns(ath_fits, body_mass)
    try:
        check_ompd_fits(curves, ath_fits)
        check_ompd_watts(ath_fits, body_mass)
    except DepositInvariantError as exc:
        raise SystemExit(f"\n[step_09] HALT: {exc}\n") from exc

    # A null or unknown sex would land in "pooled" while dropping from both sex strata.
    metadata = require_unique_athlete_ids(
        inputs["athlete_meta"].collect()).select(["athlete_id", "sex"])
    joined = ath_fits.join(metadata, on="athlete_id", how="left")
    bad_sex = joined.filter(
        pl.col("sex").is_null() | ~pl.col("sex").is_in(["male", "female"]))
    n_bad_sex = bad_sex["athlete_id"].n_unique()
    if n_bad_sex:
        raise SystemExit(
            f"\n[step_09] HALT: {n_bad_sex} athlete(s) have no usable sex in "
            f"athlete_meta (null or not in {{male, female}} after the left join) "
            f"-- the per-stratum fit-status summary would silently misreport pooled "
            f"vs male/female counts.\n")
    return {"per_athlete_ompd_params": ath_fits}
