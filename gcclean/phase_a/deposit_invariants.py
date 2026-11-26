"""deposit_invariants -- data invariants of the phase A deposits, checked by the producing step
immediately before it writes, so a violation halts the run (steps 06 and 19a).

Every check RAISES DepositInvariantError naming the invariant and the evidence; none has a
default-pass branch. Athlete sets are compared by membership both ways (anti-joins), not by
count, and every tolerance comparison first requires finite values.
"""
from __future__ import annotations

import math

import polars as pl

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


# ---- step 19a: cohort_flow_table ------------------------------------------------------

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


