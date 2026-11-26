"""deposit_invariants -- data invariants of the phase B deposits, checked by the producing
step immediately before it writes, so a violation halts the run.

These are properties of the data, not of any drawing. Steps 07, 09 and 15a call them
before writing; Table B non-negativity is enforced at step 08's write site.

Constants come from config.py (STEP22_MAX_REL_GAP_TOL, T_JOIN_S, N_DATA_REGION_ANCHORS,
K_FPC_MODEL).

Phase A has its own deposit_invariants module for its deposits.

Every check RAISES DepositInvariantError naming the invariant and the evidence; none has
a default-pass branch.

# Failure modes this code guards against (each would otherwise give a plausible-looking wrong value):
# - Data-integrity halts carried out of the pipeline with the figures.
#   Handling: each invariant is checked by the producing step on the frame it is about
#   to write, and a violation halts before the write.
# - Count-only population checks. Handling: athlete sets are compared by
#   membership both ways (anti-joins), not by count.
# - A recomputed cross-check silently skipped for an athlete with no 1 s MMP.
#   Handling: check_ompd_fits RAISES when any ok-fit athlete has no shortest-anchor MMP.
# - Non-finite gaps read as passing a "<= tolerance" test.
#   Handling: every tolerance comparison first requires finite values.
"""
from __future__ import annotations

import math

import numpy as np
import polars as pl

from gcclean.phase_b.config import (
    K_FPC_MODEL,
    N_DATA_REGION_ANCHORS,
    STEP22_MAX_REL_GAP_TOL,
    T_JOIN_S,
)
from gcclean.phase_b.ompd import OMPD_PARAM_NAMES, ompd_curve


class DepositInvariantError(RuntimeError):
    """A characterization deposit violates a declared data invariant."""


# Curve vs the mean of the athlete's per-AY values: the two are the same float64 mean, so
# round-off is ~1e-14 W/kg; 1e-9 leaves five decades of margin and is far below any
# physical difference.
ATHLETE_MEAN_ABS_TOL_WKG = 1e-9
# Step 06's best-window gap count: per AY the count of the supplying ride (Int64), per
# athlete the mean across seasons at each anchor (Float64).
GAP_COL = "n_gap_s_best_window"
GAP_DTYPE_PER_AY = pl.Int64
GAP_DTYPE_PER_ATHLETE = pl.Float64


def check_gap_counts(frame: pl.DataFrame, name: str, dtype: pl.DataType) -> None:
    """GAP_COL has the declared ``dtype`` and is non-null, finite and >= 0 on every row. An
    empty frame is refused. RAISES DepositInvariantError."""
    if GAP_COL not in frame.columns:
        raise DepositInvariantError(f"{name} lacks {GAP_COL}")
    if frame.schema[GAP_COL] != dtype:
        raise DepositInvariantError(
            f"{name}: {GAP_COL} is {frame.schema[GAP_COL]}, not the declared {dtype}")
    if frame.height == 0:
        raise DepositInvariantError(f"{name}: no row; a gap-count check over nothing "
                                    f"certifies nothing")
    gap = frame[GAP_COL].cast(pl.Float64)
    if gap.null_count() or not gap.is_finite().all() or (gap < 0).any():
        raise DepositInvariantError(f"{name}: a row has a null, non-finite or negative "
                                    f"{GAP_COL}")


def _ids(s: pl.Series) -> pl.DataFrame:
    return pl.DataFrame({"athlete_id": s.cast(pl.String)}).unique()


def _same_set(a: pl.Series, b: pl.Series, what: str, a_name: str, b_name: str) -> None:
    da, db = _ids(a), _ids(b)
    only_a = da.join(db, on="athlete_id", how="anti")
    only_b = db.join(da, on="athlete_id", how="anti")
    if only_a.height or only_b.height:
        raise DepositInvariantError(
            f"{what}: {only_a.height} athlete(s) in {a_name} not in {b_name} (e.g. "
            f"{only_a['athlete_id'].head(3).to_list()}), {only_b.height} in {b_name} not "
            f"in {a_name} (e.g. {only_b['athlete_id'].head(3).to_list()})")


# ---- stage 06: per_athlete_mmp_wkg_28anchor -------------------------------------------

def check_athlete_mean_curves(per_ath: pl.DataFrame, per_ay: pl.DataFrame,
                              tol: float = ATHLETE_MEAN_ABS_TOL_WKG) -> dict:
    """The athlete mean curves against the season curves they are averaged from:

    - exactly one row per (athlete_id, duration_s) in per_ath, and one row per
      (athlete_id, duration_s, year) in per_ay;
    - no null or non-finite mmp_wkg in per_ay, so no mean can silently skip a season;
    - in both tables, n_gap_s_best_window has its declared dtype (Int64 per AY, Float64
      per athlete) and is non-null, finite and >= 0 on every row (check_gap_counts);
    - the same (athlete_id, duration_s) set as per_ay, by membership both ways;
    - mmp_wkg is finite and within ``tol`` of the arithmetic mean of the athlete's per-AY
      values at that anchor;
    - the athlete's n_gap_s_best_window is within ``tol`` of the mean of the per-AY
      counts;
    - n_seasons equals the number of per-AY values averaged.

    The recomputation is a plain-Python accumulation (math.fsum per key), not the polars
    group_by step 06 uses, so a definitional error in step 06's expression is not shared.
    Monotonicity is not checked: discrete MMP is not monotone in duration (a ride
    10, 0, 10 W/kg gives MMP(2) = 5 < MMP(3) = 6.67), so a season curve, and a mean of
    season curves, can rise between anchors.
    Returns {n_athletes, max_abs_diff_wkg}. RAISES DepositInvariantError."""
    keys = ["athlete_id", "duration_s"]
    n_dup = per_ath.group_by(keys).len().filter(pl.col("len") > 1).height
    if n_dup:
        raise DepositInvariantError(f"per_athlete_mmp_wkg_28anchor has {n_dup} repeated "
                                    f"(athlete_id, duration_s) key(s)")
    if per_ay.select([*keys, "year"]).is_duplicated().any():
        raise DepositInvariantError("per_ay_mmp_wkg_28anchor has a repeated "
                                    "(athlete_id, duration_s, year) key")
    ay_v = per_ay["mmp_wkg"].cast(pl.Float64)
    if ay_v.null_count() or not ay_v.is_finite().all():
        raise DepositInvariantError("null or non-finite mmp_wkg in per_ay_mmp_wkg_28anchor; "
                                    "a mean over the remaining seasons would be partial")
    check_gap_counts(per_ay, "per_ay_mmp_wkg_28anchor", GAP_DTYPE_PER_AY)
    check_gap_counts(per_ath, "per_athlete_mmp_wkg_28anchor", GAP_DTYPE_PER_ATHLETE)
    acc: dict[tuple[str, int], tuple[list[float], list[float]]] = {}
    for a, d, v, g in zip(per_ay["athlete_id"].cast(pl.String).to_list(),
                          per_ay["duration_s"].cast(pl.Int64).to_list(),
                          ay_v.to_list(), per_ay[GAP_COL].cast(pl.Float64).to_list()):
        vals, gaps = acc.setdefault((a, d), ([], []))
        vals.append(v)
        gaps.append(g)
    got = {(a, int(d)): (v, g, n) for a, d, v, g, n in zip(
        per_ath["athlete_id"].cast(pl.String).to_list(),
        per_ath["duration_s"].cast(pl.Int64).to_list(),
        per_ath["mmp_wkg"].cast(pl.Float64).to_list(),
        per_ath[GAP_COL].cast(pl.Float64).to_list(),
        per_ath["n_seasons"].to_list())}
    only_ath = len(got.keys() - acc.keys())
    only_ay = len(acc.keys() - got.keys())
    if only_ath or only_ay:
        raise DepositInvariantError(
            f"athlete mean curves and per-AY curves differ in (athlete_id, duration_s): "
            f"{only_ath} only in per_athlete_mmp_wkg_28anchor, {only_ay} only in "
            f"per_ay_mmp_wkg_28anchor")
    max_diff = 0.0
    for key, (v, g, n) in got.items():
        vals, gaps = acc[key]
        if v is None or not math.isfinite(v):
            raise DepositInvariantError(f"non-finite or null mmp_wkg in the athlete mean "
                                        f"curves at {key}")
        diff = abs(v - math.fsum(vals) / len(vals))
        max_diff = max(max_diff, diff)
        if diff > tol:
            raise DepositInvariantError(
                f"athlete mean curve departs from the mean of the athlete's per-AY values by "
                f"{diff:.3e} W/kg at {key}, above ATHLETE_MEAN_ABS_TOL_WKG={tol:g}")
        if g is None or None in gaps:
            raise DepositInvariantError(
                f"{GAP_COL} at {key} is null in one table (athlete {g!r}, per-AY {gaps})")
        if abs(g - math.fsum(gaps) / len(gaps)) > tol:
            raise DepositInvariantError(
                f"{GAP_COL} {g!r} at {key} is not the mean of the per-AY counts {gaps}")
        if n is None or n != len(vals):
            raise DepositInvariantError(
                f"n_seasons {n!r} at {key} differs from the {len(vals)} per-AY value(s) "
                f"averaged")
    return {"n_athletes": len({a for a, _ in got}), "max_abs_diff_wkg": max_diff}


# ---- stage 06: per_athlete_mean_body_mass ---------------------------------------------

BODY_MASS_ABS_TOL_KG = 1e-9   # a float64 mean of a few masses; round-off ~1e-13 kg


def check_body_mass_table(mass: pl.DataFrame, curves: pl.DataFrame,
                          ay_meta: pl.DataFrame | None = None,
                          per_ay: pl.DataFrame | None = None,
                          tol: float = BODY_MASS_ABS_TOL_KG) -> None:
    """per_athlete_mean_body_mass against the athlete mean curves: exactly one row per
    athlete of ``curves``, with the same n_seasons as that athlete's curve. Given
    ``ay_meta`` (athlete_id, year, median_body_mass_kg) and ``per_ay`` (the season
    curves), also recompute each athlete's mass as the plain mean of the season masses of
    the athlete's per-AY seasons and require mean_body_mass_kg within ``tol``.
    RAISES DepositInvariantError."""
    want = curves.select(["athlete_id", "n_seasons"]).unique()
    if mass["athlete_id"].n_unique() != mass.height or want.height != curves["athlete_id"].n_unique():
        raise DepositInvariantError("body-mass table or curve table is not one row or one "
                                    "n_seasons per athlete")
    if (mass.select(["athlete_id", "n_seasons"]).join(want, on=["athlete_id", "n_seasons"],
                                                      how="anti").height
            or want.join(mass, on=["athlete_id", "n_seasons"], how="anti").height):
        raise DepositInvariantError("body-mass table and athlete mean curves disagree on the "
                                    "athlete set or n_seasons")
    if ay_meta is None or per_ay is None:
        return
    seasons = per_ay.select([pl.col("athlete_id").cast(pl.String), "year"]).unique()
    meta = {(a, int(y)): m for a, y, m in zip(
        ay_meta["athlete_id"].cast(pl.String).to_list(), ay_meta["year"].to_list(),
        ay_meta["median_body_mass_kg"].cast(pl.Float64).to_list())}
    per: dict[str, list[float]] = {}
    for a, y in seasons.iter_rows():
        m = meta.get((a, int(y)))
        if m is None or not math.isfinite(m) or m <= 0:
            raise DepositInvariantError(f"season ({a}, {y}) has no usable ay_meta "
                                        f"median_body_mass_kg")
        per.setdefault(a, []).append(m)
    for a, n, m in zip(mass["athlete_id"].cast(pl.String).to_list(),
                       mass["n_seasons"].to_list(),
                       mass["mean_body_mass_kg"].cast(pl.Float64).to_list()):
        ms = per.get(a)
        if not ms or n != len(ms) or m is None or abs(m - math.fsum(ms) / len(ms)) > tol:
            raise DepositInvariantError(
                f"mean_body_mass_kg {m!r} (n_seasons {n!r}) for athlete {a} is not the mean "
                f"of its season masses {ms}")


# ---- stage 09: absolute-unit columns of per_athlete_ompd_params -----------------------

OMPD_WATT_COLS = (("Pmax_w", "Pmax_wkg"), ("Wprime_j", "Wprime_jkg"),
                  ("CP_w", "CP_wkg"), ("A_w", "A_wkg"))
WATT_REL_TOL = 1e-12   # the product is recomputed in the same float64 operation


def check_ompd_watts(fits: pl.DataFrame, mass: pl.DataFrame,
                     rel_tol: float = WATT_REL_TOL) -> None:
    """per_athlete_ompd_params' mass and absolute-unit columns against
    per_athlete_mean_body_mass: mean_season_body_mass_kg equals mean_body_mass_kg and
    n_seasons matches, athlete for athlete, and each absolute column equals its W/kg
    (J/kg) parameter x mean_season_body_mass_kg (null exactly where the parameter is
    null). RAISES DepositInvariantError."""
    m = {a: (kg, n) for a, kg, n in zip(mass["athlete_id"].cast(pl.String).to_list(),
                                        mass["mean_body_mass_kg"].cast(pl.Float64).to_list(),
                                        mass["n_seasons"].to_list())}
    for row in fits.iter_rows(named=True):
        a = str(row["athlete_id"])
        if a not in m:
            raise DepositInvariantError(f"fitted athlete {a} has no body-mass row")
        kg, n = m[a]
        if row["mean_season_body_mass_kg"] != kg or row["n_seasons"] != n:
            raise DepositInvariantError(
                f"athlete {a}: mean_season_body_mass_kg {row['mean_season_body_mass_kg']!r} / "
                f"n_seasons {row['n_seasons']!r} differ from per_athlete_mean_body_mass "
                f"({kg!r}, {n!r})")
        for w_col, p_col in OMPD_WATT_COLS:
            w, p = row[w_col], row[p_col]
            if (w is None) != (p is None):
                raise DepositInvariantError(f"athlete {a}: {w_col} null-ness differs from "
                                            f"{p_col}")
            if p is not None and abs(w - p * kg) > rel_tol * max(1.0, abs(p * kg)):
                raise DepositInvariantError(
                    f"athlete {a}: {w_col}={w!r} != {p_col} x mean_season_body_mass_kg = "
                    f"{p * kg!r}")


# ---- stage 15a: the per-ride AY set -----------------------------------------------------


# ---- stage 09: per_athlete_ompd_params ------------------------------------------------

OMPD_LIMIT_COLS = tuple(f"{p}_at_limit" for p in OMPD_PARAM_NAMES)
OMPD_MARKER_COLS = (*OMPD_LIMIT_COLS, "non_identifiable", "Pmax_above_mean_1s")


def check_ompd_fits(ath_mmp: pl.DataFrame, fits: pl.DataFrame) -> dict:
    """Data invariants of per_athlete_ompd_params against per_athlete_mmp_wkg_28anchor:

    1. the 28-anchor table has exactly N_DATA_REGION_ANCHORS anchors, all <= T_JOIN_S (the
       grid the OmPD model is fit to);
    2. the fitted athlete set (any fit_status) equals the 28-anchor athlete set, by
       membership both ways (step 09 fits every cohort athlete);
    3. the marker columns exist and are non-null on every ok fit;
    4. the pointwise mean of the ok fits' own fitted curves departs from the mean MMP of
       the same athletes by at most STEP22_MAX_REL_GAP_TOL (relative) at every
       data-region anchor, with finite gaps;
    5. Pmax_above_mean_1s equals the recomputation Pmax_wkg > MMP at the shortest anchor,
       athlete for athlete.

    Returns {n_ok, n_failed, max_gap_wkg, max_rel_gap, t_gap_s, n_pmax_above}. RAISES
    DepositInvariantError."""
    mmp = ath_mmp.filter(pl.col("duration_s") <= int(T_JOIN_S))
    anchors = np.sort(mmp["duration_s"].unique().to_numpy().astype(float))
    if anchors.size != N_DATA_REGION_ANCHORS or float(anchors.max()) > int(T_JOIN_S):
        raise DepositInvariantError(
            f"per_athlete_mmp_wkg_28anchor has {anchors.size} anchors up to "
            f"{float(anchors.max()) if anchors.size else float('nan'):.0f} s, expected "
            f"exactly {N_DATA_REGION_ANCHORS} anchors <= {int(T_JOIN_S)} s")
    _same_set(mmp["athlete_id"], fits["athlete_id"],
              "fitted athlete set != 28-anchor athlete set", "per_athlete_mmp_wkg_28anchor",
              "per_athlete_ompd_params")
    ok = fits.filter(pl.col("fit_status") == "ok")
    if ok.height == 0:
        raise DepositInvariantError("per_athlete_ompd_params has no fit_status == 'ok' fit")
    missing = [c for c in OMPD_MARKER_COLS if c not in ok.columns]
    if missing:
        raise DepositInvariantError(f"per_athlete_ompd_params lacks marker column(s) "
                                    f"{missing}")
    nulls = {c: ok[c].null_count() for c in OMPD_MARKER_COLS if ok[c].null_count()}
    if nulls:
        raise DepositInvariantError(f"null marker(s) on ok fits: {nulls}")
    ok_mmp = mmp.filter(pl.col("athlete_id").cast(pl.String).is_in(
        ok["athlete_id"].cast(pl.String).to_list()))
    pop = (ok_mmp.group_by("duration_s").agg(pl.col("mmp_wkg").mean().alias("m"))
           .sort("duration_s"))
    t = pop["duration_s"].to_numpy().astype(float)
    p_data = pop["m"].to_numpy().astype(float)
    acc = np.zeros_like(t)
    for pmax, wp, cp, a in ok.select(["Pmax_wkg", "Wprime_jkg", "CP_wkg", "A_wkg"]).iter_rows():
        acc += ompd_curve(t, pmax, wp, cp, a)
    p_fit = acc / ok.height
    gap = np.abs(p_fit - p_data)
    rel = gap / np.abs(p_data)
    if not (np.isfinite(gap).all() and np.isfinite(rel).all()):
        raise DepositInvariantError("non-finite gap between the mean of the fitted OmPD "
                                    "curves and the mean MMP")
    i = int(np.argmax(rel))
    if rel[i] > STEP22_MAX_REL_GAP_TOL:
        raise DepositInvariantError(
            f"mean of fitted OmPD curves departs from the mean MMP by {100 * rel[i]:.1f}% "
            f"({gap[i]:.3f} W/kg) at {t[i]:.0f} s, above STEP22_MAX_REL_GAP_TOL="
            f"{STEP22_MAX_REL_GAP_TOL:.0%}")
    t_min = mmp["duration_s"].min()
    obs = (mmp.filter(pl.col("duration_s") == t_min)
           .select([pl.col("athlete_id").cast(pl.String), pl.col("mmp_wkg").alias("mmp_1s")]))
    joined = ok.select([pl.col("athlete_id").cast(pl.String), "Pmax_wkg",
                        "Pmax_above_mean_1s"]).join(obs, on="athlete_id", how="left")
    if joined["mmp_1s"].null_count():
        raise DepositInvariantError(
            f"{joined['mmp_1s'].null_count()} ok-fit athlete(s) have no MMP at the shortest "
            f"anchor ({t_min} s); Pmax_above_mean_1s cannot be cross-checked")
    recomputed = set(joined.filter(pl.col("Pmax_wkg") > pl.col("mmp_1s"))["athlete_id"])
    flagged = set(joined.filter(pl.col("Pmax_above_mean_1s"))["athlete_id"])
    if recomputed != flagged:
        raise DepositInvariantError(
            f"Pmax_above_mean_1s ({len(flagged)}) disagrees with the recomputation "
            f"Pmax_wkg > MMP at {t_min} s ({len(recomputed)}); "
            f"{len(flagged ^ recomputed)} athlete(s) differ")
    return {"n_ok": ok.height, "n_failed": fits.height - ok.height,
            "max_gap_wkg": float(gap.max()), "max_rel_gap": float(rel[i]),
            "t_gap_s": float(t[i]), "n_pmax_above": len(flagged)}


# ---- stage 19a: cohort_flow_table -----------------------------------------------------

def check_cohort_flow_terminus(flow: pl.DataFrame, stage_order: list[str],
                               delivered_ays: int) -> None:
    """cohort_flow_table carries every canonical stage (stage_order, step 19a's
    STAGE_LABELS order), and its terminal row's n_ays equals the delivered AY count
    (unique (athlete_id, year) in the athlete_years table). RAISES DepositInvariantError."""
    rows = {r["stage"]: r for r in flow.iter_rows(named=True)}
    missing = [s for s in stage_order if s not in rows]
    if missing:
        raise DepositInvariantError(f"cohort_flow_table is missing canonical stage(s) "
                                    f"{missing}")
    terminal = rows[stage_order[-1]]["n_ays"]
    if terminal != delivered_ays:
        raise DepositInvariantError(
            f"cohort_flow_table terminus {terminal:,} AYs != delivered cohort "
            f"{delivered_ays:,} AYs (ay_meta)")


# ---- stage 08: Table B ----------------------------------------------------------------


# ---- stage 07: fpc_scores_per_athlete -------------------------------------------------

def check_athlete_scores(scores_ath: pl.DataFrame, ath_mmp: pl.DataFrame) -> dict:
    """Data invariants of fpc_scores_per_athlete:

    - score_status and monotone_constraint_bound columns exist;
    - the scored athlete set equals the 28-anchor athlete set (membership both ways);
    - every scored athlete has a non-null, finite score for every component_idx in
      range(K_FPC_MODEL) (the model the reconstruction uses);
    - each athlete carries ONE score_status and ONE monotone_constraint_bound across its
      model-component rows (one K=K_FPC_MODEL solve), and bound is null exactly when
      score_status == optimal_inaccurate.

    Returns {n_athletes, n_bound, n_nonoptimal}. RAISES DepositInvariantError."""
    for col in ("score_status", "monotone_constraint_bound"):
        if col not in scores_ath.columns:
            raise DepositInvariantError(f"fpc_scores_per_athlete lacks {col!r}")
    _same_set(scores_ath["athlete_id"], ath_mmp["athlete_id"],
              "scored athlete set != 28-anchor athlete set", "fpc_scores_per_athlete",
              "per_athlete_mmp_wkg_28anchor")
    model = scores_ath.filter(pl.col("component_idx") < K_FPC_MODEL)
    have = model.filter(pl.col("score").is_not_null() & pl.col("score").is_finite())
    per = have.group_by("athlete_id").agg(pl.col("component_idx").n_unique().alias("k"))
    n_ath = scores_ath["athlete_id"].n_unique()
    short = per.filter(pl.col("k") != K_FPC_MODEL)
    if short.height or per.height != n_ath:
        raise DepositInvariantError(
            f"{n_ath - per.height + short.height} athlete(s) lack a finite score for some "
            f"component_idx < K_FPC_MODEL={K_FPC_MODEL} (e.g. "
            f"{short['athlete_id'].head(3).to_list()})")
    per_ath = model.group_by("athlete_id").agg(
        pl.col("score_status").n_unique().alias("n_status"),
        pl.col("monotone_constraint_bound").n_unique().alias("n_bound_vals"),
        pl.col("score_status").first().alias("status"),
        pl.col("monotone_constraint_bound").first().alias("bound"))
    bad = per_ath.filter((pl.col("n_status") != 1) | (pl.col("n_bound_vals") != 1))
    if bad.height:
        raise DepositInvariantError(
            f"{bad.height} athlete(s) carry differing score_status / "
            f"monotone_constraint_bound across model components (e.g. "
            f"{bad['athlete_id'].head(3).to_list()})")
    incons = per_ath.filter(pl.col("bound").is_null()
                            != (pl.col("status") == "optimal_inaccurate"))
    if incons.height:
        raise DepositInvariantError(
            f"{incons.height} athlete(s) with a null bound but status != optimal_inaccurate "
            f"(or the reverse), e.g. {incons['athlete_id'].head(3).to_list()}")
    return {"n_athletes": per_ath.height,
            "n_bound": per_ath.filter(pl.col("bound").fill_null(False)).height,
            "n_nonoptimal": per_ath.filter(pl.col("status") != "optimal").height}
