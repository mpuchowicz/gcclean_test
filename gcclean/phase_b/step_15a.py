"""
Step 15a -- Per-athlete FPCA-modelled power-duration curve and per-ride power metrics.

FPCA-modelled curve per athlete (W/kg at the 28 anchors): the monotone-projected FPCA
reconstruction at K = K_FPC_MODEL (= 3) of the athlete mean 28-anchor vector, on step 07's
basis and in its quadrature metric, through the shared QP kernel
method2_fpca.solve_monotone_projection. Then a tiny deterministic strict-decrease nudge so
no two anchors are equal: step 15c maps every power to one sustainable duration through
this curve, which needs it strictly decreasing. Source "fpca_monotone", or
"fpca_monotone_nudged" for a nudged value.

The deliverable is the HMM active window (each ride cropped to [active_start, active_end]
and time_s rebased to 0). Within it is_live == 1 marks live pedalling and is_gap == 1 marks
zero-filled recording-gap seconds (power 0). Ride-power means come in two families,
active-window (whole delivered window) and live-only (is_live == 1), each gap-inclusive (the
zero-inclusive default, matching MMP) and gap-exclusive (*_nongap_*), with the gap second
counts beside them.

DECOMPOSES_BY athlete_id: an athlete's curve and rides depend only on that athlete's
partition, 28-anchor curve, cohort years and step 07 scores. The FPCA basis has no
athlete_id and passes whole to every batch. The partitions are read per batch through
run/partition_loader.py, each partition's bytes checked against the manifest's
part_sha256. finish runs the cross-athlete checks before any deposit is written: the
per-ride AY set against the cohort both ways, and a known male / female sex for every ride
and cohort athlete.

Inputs (READS): partitions (the deliverable's per-second tree), cohort_ays and
per_athlete_28anchor and grid (phase A), fpca_basis and fpc_scores (step 07),
athlete_meta (the deposit's athletes table; sex).

Outputs:
    per_athlete_modelled_curve  per (athlete, anchor_idx): duration_s, curve_wkg, source,
                                the athlete's QP score_status and monotone_constraint_bound
                                (null for an optimal_inaccurate solve), n_curve_ties,
                                n_curve_upward_violations, max_curve_upward_violation_wkg
                                (before the tie-break), recon_rmse_wkg,
                                recon_max_abs_err_wkg
    per_ride_metrics            per (athlete, year, ride_idx): active-window and live-only
                                power sums, means and gap counts

# Failure modes this code guards against (each would otherwise give a plausible-looking wrong value):
# - Monotone-QP formulation drift from step 07.
#   Handling: the QP is the shared kernel method2_fpca.solve_monotone_projection, the one
#   step 07 scores with.
# - Step 15a's K = 3 solve disagreeing with step 07's deposited solve of the same curve. Handling: check_score_agreement RAISES unless each athlete's K = 3 scores
#   equal step 07's within SCORE_AGREEMENT_ABS_TOL; check_scores_agree_with_step_07 HALTs
#   unless each athlete's score_status and monotone_constraint_bound equal step 07's K = 3
#   row, both ways, within the batch.
# - Monotone-QP reconstruction on a non-optimal or projected solve.
#   Handling: score_status and monotone_constraint_bound on every curve row; the bound is
#   null exactly for optimal_inaccurate, and a mismatch HALTs.
# - log10 of a non-finite or non-positive MMP.
#   Handling: HALT naming the athlete before the reconstruction.
# - The tie-break flattening a real upward violation as if it were a tie.
#   Handling: classify_curve_sequence separates ties from rises above CURVE_RISE_TOL_WKG;
#   any upward violation HALTs, so the nudge only breaks ties. Tie counts are deposited.
# - An athlete curve on other durations than the canonical grid, unseen in a one-athlete
#   batch. Handling: check_grid_match RAISES unless the athlete's 28 durations
#   equal mmp_grid_canonical's.
# - The FPCA-modelled curve read as faithful to the athlete's curve.
#   Handling: recon_rmse_wkg and recon_max_abs_err_wkg deposited per athlete; no
#   threshold applies.
# - Zero-filled gap seconds diluting the ride means.
#   Handling: per_ride_metrics carries gap counts and gap-exclusive means beside the
#   gap-inclusive ones; a gap second with non-zero power HALTs.
# - Null / NaN / inf power seconds poisoning means and sums.
#   Handling: ride_metrics HALTs on any of them in power_w or power_wkg.
# - A cohort athlete with no per-second data dropped.
#   Handling: HALT; run/partition_loader.keys refuses a cohort athlete without a manifest
#   partition.
# - A cohort AY with no rides missing from the per-ride deposit.
#   Handling: finish HALTs unless the per-ride AY set equals the cohort both ways.
# - A ride or cohort athlete with no known sex reaching step 15b's split.
#   Handling: finish HALTs before any write (check_sex_known).
# - The tie-break nudge with no frequency disclosure.
#   Handling: finish writes the nudged value and athlete counts, the tie count and the QP
#   disclosure (constraint-bound and non-optimal athletes) to the receipt.
"""
from __future__ import annotations

import numpy as np
import polars as pl

from gcclean.phase_b.config import CURVE_MIN_SEP_WKG, K_FPC_MODEL, N_DATA_REGION_ANCHORS
from gcclean.phase_b.athlete_meta import check_sex_known, require_unique_athlete_ids
from gcclean.phase_b.method2_fpca import quadrature_weights, solve_monotone_projection
from gcclean.phase_b.ride_curves import (
    CURVE_SOURCE,
    CURVE_SOURCE_NUDGED,
    athlete_curve,
    check_ride_ay_coverage,
)

READS = {
    "partitions": ["athlete_id", "year", "ride_idx", "power_w", "power_wkg", "is_live",
                   "is_gap"],
    "cohort_ays": ["athlete_id", "year"],
    "per_athlete_28anchor": ["athlete_id", "duration_s", "mmp_wkg"],
    "grid": ["anchor_idx", "duration_s"],
    "fpca_basis": ["component_idx", "anchor_idx", "duration_s", "value"],
    "fpc_scores": ["athlete_id", "component_idx", "score", "score_status",
                   "monotone_constraint_bound", "solved_at_k"],
    "athlete_meta": ["athlete_id", "sex"],
}
OUTPUTS = {
    "per_athlete_modelled_curve": "outputs/per_athlete_modelled_curve.parquet",
    "per_ride_metrics": "outputs/per_ride_metrics.parquet",
}
DECOMPOSES_BY = "athlete_id"

# Step 15a's K = 3 scores against step 07's deposited K = 3 scores of the same curve: the
# same QP kernel on the same basis, quadrature weights and CLARABEL tolerance. The measured
# difference is 0.0 for every athlete of the characterization cohort; 1e-9 in score units
# (log10 W/kg) leaves room for solver noise at QP_SOLVER_TOL = 1e-10.
SCORE_AGREEMENT_ABS_TOL = 1e-9

# A rise in the reconstruction above this is an upward violation, not a tie: QP_SOLVER_TOL
# (1e-10 in log10 W/kg) x ln(10) x about 40 W/kg is about 1e-8 W/kg.
CURVE_RISE_TOL_WKG = 1e-8

PARTITION_COLUMNS = ["year", "ride_idx", "power_w", "power_wkg", "is_live", "is_gap"]

CURVE_SCHEMA = {
    "athlete_id": pl.String, "anchor_idx": pl.Int64, "duration_s": pl.Int64,
    "curve_wkg": pl.Float64, "source": pl.String, "score_status": pl.String,
    "monotone_constraint_bound": pl.Boolean,
    "n_curve_ties": pl.Int64, "n_curve_upward_violations": pl.Int64,
    "max_curve_upward_violation_wkg": pl.Float64,
    "recon_rmse_wkg": pl.Float64, "recon_max_abs_err_wkg": pl.Float64,
}
# The per-ride deposit's schema, for a batch whose keys hold no cohort athlete.
METRICS_SCHEMA = {
    "athlete_id": pl.String, "year": pl.Int64, "ride_idx": pl.Int64,
    "active_window_n_samples_s": pl.get_index_type(), "active_window_sum_power_w": pl.Float64,
    "active_window_mean_power_w": pl.Float32, "active_window_mean_power_wkg": pl.Float32,
    "gap_n_samples_s": pl.Int64,
    "active_window_nongap_mean_power_w": pl.Float32,
    "active_window_nongap_mean_power_wkg": pl.Float32,
    "live_n_samples_s": pl.Int64, "live_sum_power_w": pl.Float64,
    "live_mean_power_w": pl.Float32, "live_mean_power_wkg": pl.Float32,
    "live_gap_n_samples_s": pl.Int64,
    "live_nongap_mean_power_w": pl.Float32, "live_nongap_mean_power_wkg": pl.Float32,
}


# ---------------------------------------------------------------------------
# Basis
# ---------------------------------------------------------------------------

def basis_arrays(basis: pl.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(durations, mean_curve_log10, fpc_funcs_log10) from step 07's fpca_basis.

    fpc_funcs_log10 has shape (K_FPC_MODEL, N_DATA_REGION_ANCHORS): step 07 persists
    N_COMPONENTS = 4 basis functions and this takes the first K_FPC_MODEL = 3 (the model).
    """
    durations = (basis.filter(pl.col("component_idx") == -1)
                       .sort("anchor_idx")["duration_s"].to_numpy().astype(int))
    if durations.shape[0] != N_DATA_REGION_ANCHORS:
        raise ValueError(f"expected {N_DATA_REGION_ANCHORS} anchors in basis, got "
                         f"{durations.shape[0]}")
    mean_curve = (basis.filter(pl.col("component_idx") == -1)
                        .sort("anchor_idx")["value"].to_numpy())
    fpc_funcs = [basis.filter(pl.col("component_idx") == k).sort("anchor_idx")["value"]
                 .to_numpy() for k in range(K_FPC_MODEL)]
    return durations, mean_curve, np.stack(fpc_funcs, axis=0)


# ---------------------------------------------------------------------------
# Monotone-projected FPCA at K = K_FPC_MODEL
# ---------------------------------------------------------------------------

def monotone_fpca_reconstruction(
    raw_wkg: np.ndarray,
    mean_curve_log10: np.ndarray,
    fpc_funcs_log10: np.ndarray,
    weights: np.ndarray,
) -> tuple[np.ndarray, str, bool, np.ndarray]:
    """FPCA-modelled 28-anchor vector in W/kg via monotone-projected FPCA at K = K_FPC_MODEL.

    Returns (recon_wkg, score_status, monotone_constraint_bound, scores). The QP is the shared
    kernel method2_fpca.solve_monotone_projection, the one step 07's scoring calls, so the
    FPCA-modelled curve and the FPC scores share objective, constraint, dual read and disclosure:
    score_status is the solver status and monotone_constraint_bound is True when the
    monotonicity constraint is active (a projection onto the constraint set, not the
    unconstrained fit). ``weights`` are the FPCA grid's quadrature weights, the metric the
    basis is orthonormal in."""
    Phi = fpc_funcs_log10.T                        # (n_anchors, K_FPC_MODEL)
    scores, status, constraint_bound = solve_monotone_projection(
        np.log10(raw_wkg), mean_curve_log10, Phi, weights)
    recon_wkg = 10.0 ** (mean_curve_log10 + Phi @ scores)
    return recon_wkg, status, constraint_bound, scores


# ---------------------------------------------------------------------------
# The FPCA-modelled curve
# ---------------------------------------------------------------------------

def enforce_strictly_decreasing(v: np.ndarray, eps: float) -> np.ndarray:
    """Return a copy of `v` made strictly decreasing by nudging each violator just below
    its predecessor: v[i] = min(v[i], v[i-1] - eps).

    The monotone-QP reconstruction is non-strictly decreasing, so where its constraint is
    active it can emit exactly equal adjacent anchors; a power there would map to a span of
    durations. This breaks the tie deterministically and touches only the tied anchors. eps
    (config.CURVE_MIN_SEP_WKG) is far below measurement resolution."""
    out = np.asarray(v, dtype=float).copy()
    for i in range(1, out.size):
        if out[i] >= out[i - 1] - eps:
            out[i] = out[i - 1] - eps
    return out


def classify_curve_sequence(v: np.ndarray, min_sep: float = CURVE_MIN_SEP_WKG,
                            rise_tol: float = CURVE_RISE_TOL_WKG) -> tuple[int, int, float]:
    """(n_ties, n_upward_violations, max_upward_violation_wkg) over adjacent pairs of the
    reconstruction before enforce_strictly_decreasing. A rise above ``rise_tol`` is an
    upward violation of the monotone constraint, which the tie-break would flatten; any
    other pair the tie-break would act on (a drop of less than ``min_sep``, or a rise within
    solver noise) is a tie. The size is 0.0 when there is no violation. Reports only: no
    value changes."""
    rise = np.diff(np.asarray(v, dtype=float))
    if not np.all(np.isfinite(rise)):
        raise ValueError("non-finite value in the reconstructed curve")
    upward = rise > rise_tol
    ties = (rise > -min_sep) & ~upward
    return int(ties.sum()), int(upward.sum()), float(rise[upward].max()) if upward.any() else 0.0


def reconstruction_error(recon: np.ndarray, curve: np.ndarray) -> tuple[float, float]:
    """(rmse, max absolute error) in W/kg between a reconstruction and the curve it stands
    for, with equal anchor weights. A measurement; no threshold applies."""
    err = np.asarray(recon, dtype=float) - np.asarray(curve, dtype=float)
    if err.size == 0 or not np.all(np.isfinite(err)):
        raise ValueError("empty or non-finite reconstruction error")
    return float(np.sqrt(np.mean(err ** 2))), float(np.max(np.abs(err)))


def check_grid_match(durs: np.ndarray, grid_durs: np.ndarray, aid: str) -> None:
    """RAISE unless this athlete's 28 anchor durations are the canonical grid's (phase A
    mmp_grid_canonical, in anchor order). Each batch holds one athlete, so this is the
    per-athlete form of the whole-cohort grid check."""
    d = np.asarray(durs).astype(int)
    g = np.asarray(grid_durs).astype(int)
    if d.shape != g.shape or not np.array_equal(d, g):
        raise ValueError(f"athlete {aid}: anchor durations {d.tolist()} != the canonical "
                         f"grid {g.tolist()}")


def check_score_agreement(scores_15a: np.ndarray, scores_07: np.ndarray | None, aid: str,
                          tol: float = SCORE_AGREEMENT_ABS_TOL) -> None:
    """RAISE unless this step's K = K_FPC_MODEL scores equal step 07's deposited K =
    K_FPC_MODEL scores of the same athlete (component order 0..K-1) within ``tol``. An
    athlete absent from step 07 (None) is left to check_scores_agree_with_step_07, which
    HALTs on it."""
    if scores_07 is None:
        return
    a = np.asarray(scores_15a, dtype=float)
    b = np.asarray(scores_07, dtype=float)
    if a.shape != b.shape or not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise ValueError(f"athlete {aid}: K={K_FPC_MODEL} scores {a.tolist()} and step 07's "
                         f"{b.tolist()} differ in shape or are not finite")
    d = float(np.max(np.abs(a - b))) if a.size else 0.0
    if d > tol:
        raise ValueError(f"athlete {aid}: K={K_FPC_MODEL} scores differ from step 07's "
                         f"deposited scores by {d:.3e} > SCORE_AGREEMENT_ABS_TOL={tol:g}; "
                         "the FPCA-modelled curve would not be step 07's model")


def step_07_scores(scores_ath: pl.DataFrame) -> dict[str, np.ndarray]:
    """{athlete_id: step 07's K = K_FPC_MODEL scores in component order}."""
    s07 = (scores_ath.filter((pl.col("component_idx") < K_FPC_MODEL)
                             & (pl.col("solved_at_k") == K_FPC_MODEL))
           .sort(["athlete_id", "component_idx"]))
    return {aid: g["score"].to_numpy()
            for (aid,), g in s07.group_by(["athlete_id"], maintain_order=True)}


def athlete_modelled_curve(aid: str, per_ath: pl.DataFrame, mean_curve: np.ndarray,
                           fpc_funcs: np.ndarray, qp_weights: np.ndarray,
                           scores_07: np.ndarray | None,
                           grid_durations: np.ndarray) -> list[dict]:
    """One athlete's 28 modelled-curve rows, in anchor (ascending duration) order."""
    durs, raw = athlete_curve(per_ath, aid)
    check_grid_match(durs, grid_durations, aid)
    # log10 below: a NaN or <= 0 cell would poison the reconstruction (NaN <= 0 is False,
    # so finiteness is checked too), the same guard step 07 applies to its FPCA input.
    if not np.all(np.isfinite(raw)) or np.any(raw <= 0):
        n_nan = int(np.sum(~np.isfinite(raw)))
        n_bad = int(np.sum(np.isfinite(raw) & (raw <= 0)))
        raise ValueError(
            f"athlete {aid} MMP has {n_nan} non-finite + {n_bad} non-positive cell(s) -- "
            f"log10 undefined and would silently poison this athlete's reconstruction")
    recon, score_status, mono_bound, scores = monotone_fpca_reconstruction(
        raw, mean_curve, fpc_funcs, qp_weights)
    check_score_agreement(scores, scores_07, aid)
    n_ties, n_up, max_up = classify_curve_sequence(recon)
    recon_rmse, recon_max = reconstruction_error(recon, raw)
    if n_up:
        # Step 07 HALTs on any post-QP rise of the same reconstruction; the tie-break would
        # flatten it and label it a tie.
        raise SystemExit(
            f"\n[step_15a] HALT: athlete {aid}: the K=3 reconstruction rises between "
            f"{n_up} adjacent anchor pair(s), by up to {max_up:.3e} W/kg (above "
            f"CURVE_RISE_TOL_WKG={CURVE_RISE_TOL_WKG:g}); the monotone QP contract is "
            f"broken\n")
    # The curve is decreasing in duration, so in anchor order it must strictly decrease.
    modelled = enforce_strictly_decreasing(recon, CURVE_MIN_SEP_WKG)
    nudged = modelled != recon
    # score_status / monotone_constraint_bound are athlete-level (one QP per athlete),
    # replicated per row so the marker survives at the deposit grain.
    return [{"athlete_id": aid, "anchor_idx": k, "duration_s": int(d),
             "curve_wkg": float(v),
             "source": CURVE_SOURCE_NUDGED if n else CURVE_SOURCE,
             "score_status": score_status,
             "monotone_constraint_bound": mono_bound,
             "n_curve_ties": n_ties,
             "n_curve_upward_violations": n_up,
             "max_curve_upward_violation_wkg": max_up,
             "recon_rmse_wkg": recon_rmse,
             "recon_max_abs_err_wkg": recon_max}
            for k, (d, v, n) in enumerate(zip(durs.tolist(), modelled.tolist(),
                                               nudged.tolist()))]


def check_bound_status(curve_df: pl.DataFrame) -> None:
    """HALT unless monotone_constraint_bound is null exactly for optimal_inaccurate."""
    incons = curve_df.filter(pl.col("monotone_constraint_bound").is_null()
                             != (pl.col("score_status") == "optimal_inaccurate"))
    if incons.height:
        raise SystemExit(f"\n[step_15a] HALT: monotone_constraint_bound null/status "
                         f"inconsistency, e.g. {incons.head(3).to_dicts()}\n")


def check_scores_agree_with_step_07(curve_df: pl.DataFrame,
                                    scores_ath: pl.DataFrame) -> None:
    """HALT unless every athlete's score_status and monotone_constraint_bound from this
    step's K = K_FPC_MODEL solve equal step 07's deposited K = K_FPC_MODEL solve of the
    same curve (fpc_scores_per_athlete, component_idx < K_FPC_MODEL), athlete for athlete
    and both ways. A null bound (optimal_inaccurate) must be null in both."""
    s07 = (scores_ath.filter((pl.col("component_idx") < K_FPC_MODEL)
                             & (pl.col("solved_at_k") == K_FPC_MODEL))
           .group_by("athlete_id")
           .agg(pl.col("score_status").first().alias("status_07"),
                pl.col("monotone_constraint_bound").first().alias("bound_07")))
    s15 = (curve_df.group_by("athlete_id")
           .agg(pl.col("score_status").first().alias("status_15"),
                pl.col("monotone_constraint_bound").first().alias("bound_15")))
    both = s15.join(s07, on="athlete_id", how="full", coalesce=True)
    bad = both.filter(pl.col("status_07").is_null() | pl.col("status_15").is_null()
                      | (pl.col("status_07") != pl.col("status_15"))
                      | ~pl.col("bound_07").eq_missing(pl.col("bound_15")))
    if bad.height:
        raise SystemExit(
            f"\n[step_15a] HALT: {bad.height} athlete(s) whose K={K_FPC_MODEL} QP status or "
            f"constraint-bound flag differs from step 07's deposited solve of the same "
            f"curve, or who are missing from one side; e.g. {bad.head(3).to_dicts()}\n")


# ---------------------------------------------------------------------------
# Per-athlete sample pass
# ---------------------------------------------------------------------------

def ride_metrics(df: pl.DataFrame, aid: str) -> pl.DataFrame:
    """Per-ride metrics for one athlete. df: the athlete's per-second rows (year, ride_idx,
    power_w, power_wkg, is_live, is_gap). HALTs on a null or non-finite power second and on
    a gap second with non-zero power or an is_live / is_gap value outside 0 / 1."""
    for col in ("is_live", "is_gap"):
        n_bad = df.filter(pl.col(col).is_null() | ~pl.col(col).is_in([0, 1])).height
        if n_bad:
            raise SystemExit(f"\n[step_15a] HALT: athlete {aid} has {n_bad} {col} value(s) "
                             f"outside 0 / 1.\n")
    for col in ("power_w", "power_wkg"):
        n_bad = int(df.select((pl.col(col).is_null()
                               | ~pl.col(col).is_finite()).sum()).item())
        if n_bad:
            raise SystemExit(
                f"\n[step_15a] HALT: athlete {aid} has {n_bad} null / non-finite "
                f"{col} second(s).\n")
    # The deliverable zero-fills recording gaps; a gap second with non-zero power breaks
    # that contract.
    n_gap_nonzero = df.filter(
        (pl.col("is_gap") == 1)
        & ((pl.col("power_w") != 0) | (pl.col("power_wkg") != 0))).height
    if n_gap_nonzero:
        raise SystemExit(
            f"\n[step_15a] HALT: athlete {aid} has {n_gap_nonzero} is_gap==1 second(s) "
            f"with non-zero power -- the deliverable promises zero-filled gaps.\n")
    # Both families: active_window_* over the whole delivered window, live_* over
    # is_live == 1 seconds only; each gap-inclusive with a gap-exclusive twin (*_nongap_*)
    # and the gap-second count beside it. is_gap == 1 and is_live == 1 co-occur in the
    # deliverable, so live means are diluted too.
    live = pl.col("is_live") == 1
    nongap = pl.col("is_gap") == 0
    return (df.group_by("year", "ride_idx").agg(
        active_window_n_samples_s    = pl.len(),
        active_window_sum_power_w     = pl.col("power_w").cast(pl.Float64).sum(),
        active_window_mean_power_w    = pl.col("power_w").mean(),
        active_window_mean_power_wkg  = pl.col("power_wkg").mean(),
        gap_n_samples_s               = pl.col("is_gap").cast(pl.Int64).sum(),
        active_window_nongap_mean_power_w   = pl.col("power_w").filter(nongap).mean(),
        active_window_nongap_mean_power_wkg = pl.col("power_wkg").filter(nongap).mean(),
        live_n_samples_s   = pl.col("is_live").sum(),
        live_sum_power_w    = pl.col("power_w").cast(pl.Float64).filter(live).sum(),
        live_mean_power_w   = pl.col("power_w").filter(live).mean(),
        live_mean_power_wkg = pl.col("power_wkg").filter(live).mean(),
        live_gap_n_samples_s = pl.col("is_gap").filter(live).cast(pl.Int64).sum(),
        live_nongap_mean_power_w   = pl.col("power_w").filter(live & nongap).mean(),
        live_nongap_mean_power_wkg = pl.col("power_wkg").filter(live & nongap).mean(),
    ).with_columns(athlete_id = pl.lit(aid))
       .select(list(METRICS_SCHEMA)))


# ---------------------------------------------------------------------------
# The rule
# ---------------------------------------------------------------------------

def transform(inputs: dict) -> dict:
    cohort = inputs["cohort_ays"].collect()
    per_ath_full = inputs["per_athlete_28anchor"].collect()
    durations, mean_curve, fpc_funcs = basis_arrays(inputs["fpca_basis"].collect())
    # The grid and metric step 07 fitted the basis under (log10 duration, trapezoid).
    qp_weights = quadrature_weights(np.log10(durations.astype(float)))
    fpc_scores = inputs["fpc_scores"].collect()
    scores_07 = step_07_scores(fpc_scores)
    grid_durations = inputs["grid"].collect().sort("anchor_idx")["duration_s"].to_numpy()
    if not np.array_equal(grid_durations.astype(int), durations):
        raise SystemExit("\n[step_15a] HALT: step 07's basis anchors differ from the "
                         "canonical grid\n")

    aids = sorted(cohort["athlete_id"].unique().to_list())
    rows: list[dict] = []
    for aid in aids:
        rows.extend(athlete_modelled_curve(aid, per_ath_full, mean_curve, fpc_funcs,
                                           qp_weights, scores_07.get(aid), grid_durations))
    curve_df = (pl.DataFrame(rows, schema=CURVE_SCHEMA).sort(["athlete_id", "anchor_idx"])
                if rows else pl.DataFrame(schema=CURVE_SCHEMA))
    check_bound_status(curve_df)
    check_scores_agree_with_step_07(curve_df, fpc_scores)

    metrics_parts: list[pl.DataFrame] = []
    for aid in aids:
        cohort_years = sorted(set(cohort.filter(pl.col("athlete_id") == aid)["year"].to_list()))
        df = (inputs["partitions"].filter(pl.col("athlete_id") == aid)
              .select(PARTITION_COLUMNS).collect()
              .filter(pl.col("year").is_in(cohort_years)))
        if df.height == 0:
            # The deliverable ships only survivors, so every cohort athlete has data; a
            # skip would shrink the tables while the n_*_in_stratum denominators claim
            # the full cohort.
            raise SystemExit(
                f"\n[step_15a] HALT: cohort athlete {aid} produced no ride data "
                f"(missing partition or empty after cohort-year filter) -- a "
                f"deliverable inconsistency, not a case to skip.\n")
        metrics_parts.append(ride_metrics(df, aid))
    per_ride_metrics = (pl.concat(metrics_parts, how="vertical")
                        .sort(["athlete_id", "year", "ride_idx"])
                        if metrics_parts else pl.DataFrame(schema=METRICS_SCHEMA))
    return {"per_athlete_modelled_curve": curve_df, "per_ride_metrics": per_ride_metrics}


def disclosure(curve_df: pl.DataFrame) -> str:
    """Receipt text: the tie-break and QP disclosures over all athletes."""
    ath = (curve_df.sort(["athlete_id", "anchor_idx"])
           .group_by("athlete_id", maintain_order=True)
           .agg(pl.col("monotone_constraint_bound").first().alias("bound"),
                pl.col("score_status").first().alias("status"),
                pl.col("n_curve_ties").first().alias("ties"),
                pl.col("n_curve_upward_violations").first().alias("up"),
                (pl.col("source") == CURVE_SOURCE_NUDGED).sum().alias("nudged")))
    n_ath = ath.height
    return "\n".join([
        "# step_15a receipt",
        "",
        f"- Athletes: {n_ath}; every athlete has {N_DATA_REGION_ANCHORS} modelled-curve values.",
        f"- Tie-break nudge (enforce_strictly_decreasing, CURVE_MIN_SEP_WKG="
        f"{CURVE_MIN_SEP_WKG}): {int(ath['nudged'].sum())} value(s) nudged across "
        f"{ath.filter(pl.col('nudged') > 0).height}/{n_ath} athletes.",
        f"- Curve before the tie-break: {int(ath['ties'].sum())} tie(s), "
        f"{int(ath['up'].sum())} upward violation(s) above {CURVE_RISE_TOL_WKG:g} W/kg.",
        f"- QP disclosure: {ath.filter(pl.col('bound').fill_null(False)).height}/{n_ath} "
        f"athletes constraint-bound, {ath.filter(pl.col('status') != 'optimal').height} "
        f"non-optimal solver status ({ath.filter(pl.col('bound').is_null()).height} with "
        "bound unknown = optimal_inaccurate).",
        "- K = 3 scores (within SCORE_AGREEMENT_ABS_TOL), QP status and constraint-bound "
        "flags agree with step 07 for every athlete; the rule HALTs otherwise.",
        "",
    ])


def finish(frames: dict, inputs: dict) -> dict:
    """The cross-athlete checks, all before any deposit is written: one curve of
    N_DATA_REGION_ANCHORS values per cohort athlete, the per-ride AY set against the cohort
    (both ways), and a male / female sex for every ride and cohort athlete (step 15b splits
    its tables on it)."""
    curve_df = frames["per_athlete_modelled_curve"].collect()
    if curve_df.height == 0:
        raise SystemExit("\n[step_15a] HALT: no athlete has a FPCA-modelled curve\n")
    per_ath_n = curve_df.group_by("athlete_id").agg(pl.len().alias("n"))
    if per_ath_n.filter(pl.col("n") != N_DATA_REGION_ANCHORS).height:
        raise SystemExit(f"\n[step_15a] HALT: an athlete's FPCA-modelled curve does not have "
                         f"{N_DATA_REGION_ANCHORS} values\n")
    cohort = inputs["cohort_ays"].collect()
    if set(per_ath_n["athlete_id"].to_list()) != set(cohort["athlete_id"].to_list()):
        raise SystemExit("\n[step_15a] HALT: modelled-curve athletes differ from the "
                         "cohort's\n")
    ride_ays = frames["per_ride_metrics"].select(["athlete_id", "year"]).unique().collect()
    try:
        check_ride_ay_coverage(ride_ays, cohort)
        metadata = require_unique_athlete_ids(
            inputs["athlete_meta"].collect()).select(["athlete_id", "sex"])
        check_sex_known(ride_ays.select("athlete_id"), cohort, metadata)
    except ValueError as exc:
        raise SystemExit(f"\n[step_15a] HALT: {exc}\n") from exc
    return {"per_athlete_modelled_curve": curve_df,
            "per_ride_metrics": frames["per_ride_metrics"],
            "_receipt": disclosure(curve_df)}
