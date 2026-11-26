"""
Step 15c -- Athlete-relative cumulative curves of pedalling time and work, from the hardest
intensity to the easiest, in two joined segments:

  1. duration segment: a second at or above the athlete's FPCA-modelled 2 h (T_JOIN_S) power
     maps to the duration the athlete could sustain at that power, through the athlete's
     own FPCA-modelled curve (step 15a, the 28 anchors from 1 s to T_JOIN_S), with straight
     lines on log-log between neighbouring anchors;
  2. fraction segment: a second below the athlete's 2 h power P_2h is placed by its
     fraction of it, p / P_2h, from 1 down to 0. No duration is extrapolated beyond the
     data.

One ordering key joins the segments: key = log10 duration (0 at 1 s to log10 T_JOIN_S at
2 h) in segment 1, and log10 T_JOIN_S + (1 - p / P_2h) in segment 2, so the key rises
continuously from the hardest second to the easiest. A second above the athlete's 1 s
value has no sustainable duration (open top): it counts from the start of every
cumulative curve and its share is deposited on its own. Pedalling time is the non-gap
seconds with power_wkg > 0; coasting (non-gap, power_wkg <= 0) and recording-gap seconds
are excluded, and their totals are deposited per athlete and for the cohort.

For each athlete-year (AY) in the cohort: the cumulative share of the AY's pedalling time
(seconds) and work (joules, power_w summed) up to each grid point. The grid is the uniform
CUMULATIVE_GRID_STEP_LOG10 log10-duration grid from 1 s to T_JOIN_S merged with the 28
anchors (values at the anchors are exact), then fraction-of-2-h-power points at steps of
CUMULATIVE_FRACTION_STEP from 1 down to 0. Per athlete: the mean of the athlete's season
curves (each season counts once, as the athlete's power-duration curve
is the mean across seasons). Across athletes (finish): equal-weight mean, p25, p50 and p75 at
each grid point.

DECOMPOSES_BY athlete_id: an athlete's curves depend only on that athlete's partition,
cohort years and FPCA-modelled curve; the grid passes whole to every batch. The cohort summary in
finish reads every athlete's rows.

Inputs (READS): partitions (the deliverable's per-second tree), cohort_ays and grid (phase
A), per_athlete_modelled_curve (step 15a), per_athlete_28anchor (phase A: the measured
1 s and 2 h MMP, for disclosure).

Outputs:
    cumulative_duration_per_athlete  per (athlete, grid_idx): segment, duration_s (segment
                                     1, else null), fraction_of_modelled_2h_power (segment 2, else
                                     null), cum_share_pedalling_time, cum_share_work (season means)
    cumulative_duration_athletes     per athlete: n_seasons, open_top_share_pedalling_time,
                                     open_top_share_work (season means); pedalling_s,
                                     coasting_s, gap_s (cohort years); the modelled and
                                     measured 1 s and 2 h power; monotone_constraint_bound,
                                     n_curve_ties (from step 15a)
    cumulative_duration_cohort       per grid_idx: segment, duration_s,
                                     fraction_of_modelled_2h_power, anchor_idx (null off the
                                     anchors), n_athletes, mean / p25 / p50 / p75 of
                                     cum_share_pedalling_time and cum_share_work; the
                                     COHORT_DISCLOSURE values, constant on every row

# Failure modes this code guards against (each would otherwise give a plausible-looking wrong value):
# - A curve that does not decrease strictly mapping a power to two durations or none. Handling: athlete_curve_values HALTs unless the athlete's 28 values are
#   positive, finite and strictly decreasing at the grid's anchors.
# - Values read against the wrong anchors. Handling: HALT unless the athlete has
#   anchor_idx 0..27 at the grid's durations.
# - A below-2-h second given an extrapolated duration. Handling: none is made:
#   segment 2 is indexed by fraction of the athlete's 2 h power, and every grid row says
#   which segment it is in.
# - Open-top seconds silently dropped or given a duration. Handling: they map to
#   -inf, count from the first grid point, and their share is deposited separately.
# - Null / NaN / inf power poisoning the shares. Handling: HALT.
# - A positive W/kg second with non-positive watts: its work would be negative
#   or zero while its time counts. Handling: HALT.
# - An AY with no counted second: its share is undefined. Handling: HALT.
# - A cohort AY missing, or an extra AY. Handling: HALT unless the AYs seen per
#   athlete equal the cohort's; finish HALTs unless the athletes and their season counts
#   equal the cohort's.
# - Cumulative shares that do not end at 1 or decrease. Handling: HALT.
# - The FPCA-modelled 2 h power read as the measured one. Handling: the
#   segment is named fraction_of_modelled_2h_power, and both the modelled and the
#   measured 1 s and 2 h values are deposited per athlete, with their cohort median
#   relative difference.
# - Coasting and gap seconds dropped from the denominator unreported.
#   Handling: their second totals are deposited per athlete and for the cohort.
"""
from __future__ import annotations

import numpy as np
import polars as pl

from gcclean.phase_b.config import (
    CUMULATIVE_FRACTION_STEP,
    CUMULATIVE_GRID_STEP_LOG10,
    CUMULATIVE_SHARE_END_TOL,
    N_DATA_REGION_ANCHORS,
    T_JOIN_S,
)

READS = {
    "partitions": ["athlete_id", "year", "power_w", "power_wkg", "is_gap"],
    "cohort_ays": ["athlete_id", "year"],
    "grid": ["anchor_idx", "duration_s"],
    "per_athlete_modelled_curve": ["athlete_id", "anchor_idx", "duration_s", "curve_wkg",
                                   "monotone_constraint_bound", "n_curve_ties"],
    "per_athlete_28anchor": ["athlete_id", "duration_s", "mmp_wkg"],
}
OUTPUTS = {
    "cumulative_duration_per_athlete": "outputs/cumulative_duration_per_athlete.parquet",
    "cumulative_duration_athletes": "outputs/cumulative_duration_athletes.parquet",
    "cumulative_duration_cohort": "outputs/cumulative_duration_cohort.parquet",
}
DECOMPOSES_BY = "athlete_id"

PARTITION_COLUMNS = ["year", "power_w", "power_wkg", "is_gap"]
SEGMENT_DURATION = "duration"
SEGMENT_FRACTION = "fraction_of_modelled_2h_power"
LOG_JOIN = float(np.log10(T_JOIN_S))

PER_ATHLETE_SCHEMA = {
    "athlete_id": pl.String, "grid_idx": pl.Int64, "segment": pl.String,
    "duration_s": pl.Float64, "fraction_of_modelled_2h_power": pl.Float64,
    "cum_share_pedalling_time": pl.Float64, "cum_share_work": pl.Float64,
}
ATHLETES_SCHEMA = {
    "athlete_id": pl.String, "n_seasons": pl.Int64,
    "open_top_share_pedalling_time": pl.Float64, "open_top_share_work": pl.Float64,
    "pedalling_s": pl.Int64, "coasting_s": pl.Int64, "gap_s": pl.Int64,
    "modelled_2h_power_wkg": pl.Float64, "measured_2h_power_wkg": pl.Float64,
    "modelled_1s_power_wkg": pl.Float64, "measured_1s_power_wkg": pl.Float64,
    "monotone_constraint_bound": pl.Boolean, "n_curve_ties": pl.Int64,
}
# The cohort table's constant disclosure columns, from cumulative_duration_athletes.
COHORT_DISCLOSURE = ("total_pedalling_s", "total_coasting_s", "total_gap_s",
                     "n_athletes_constraint_bound", "n_athletes_with_curve_ties",
                     "median_rel_diff_modelled_vs_measured_2h_power")
COHORT_SCHEMA = {
    "grid_idx": pl.Int64, "segment": pl.String, "duration_s": pl.Float64,
    "fraction_of_modelled_2h_power": pl.Float64, "anchor_idx": pl.Int64,
    "n_athletes": pl.Int64,
    **{f"{s}_{c}": pl.Float64 for c in ("cum_share_pedalling_time", "cum_share_work")
       for s in ("mean", "p25", "p50", "p75")},
    **{k: pl.Int64 for k in COHORT_DISCLOSURE[:5]},
    COHORT_DISCLOSURE[5]: pl.Float64,
}


# ---------------------------------------------------------------------------
# Grid and curve
# ---------------------------------------------------------------------------

def anchor_durations(grid: pl.DataFrame) -> np.ndarray:
    """The 28 anchor durations, ascending. HALTs unless there are N_DATA_REGION_ANCHORS
    strictly increasing positive durations, anchor_idx 0..N-1, the first 1 s and the last
    T_JOIN_S."""
    g = grid.sort("anchor_idx")
    if g["anchor_idx"].to_list() != list(range(N_DATA_REGION_ANCHORS)):
        raise SystemExit(f"\n[step_15c] HALT: grid anchor_idx is not "
                         f"0..{N_DATA_REGION_ANCHORS - 1}\n")
    d = g["duration_s"].to_numpy().astype(float)
    if not (np.all(d > 0) and np.all(np.diff(d) > 0) and d[0] == 1.0 and d[-1] == T_JOIN_S):
        raise SystemExit("\n[step_15c] HALT: grid durations are not strictly increasing "
                         "from 1 s to T_JOIN_S\n")
    return d


def cumulative_grid(anchors_s: np.ndarray, step_log10: float = CUMULATIVE_GRID_STEP_LOG10,
                    step_fraction: float = CUMULATIVE_FRACTION_STEP
                    ) -> tuple[np.ndarray, pl.DataFrame]:
    """(keys, labels). keys: the ordering-key grid, ascending: segment 1 is the uniform
    log10-duration grid from 0 to log10 T_JOIN_S merged with every anchor; segment 2 is
    log10 T_JOIN_S + (1 - f) for f = 1 - k * step_fraction down to 0. labels: per key,
    segment, duration_s (exact at the anchors; null in segment 2) and fraction_of_modelled_2h_power
    (null in segment 1)."""
    n = int(np.floor(LOG_JOIN / step_log10 + 1e-9))
    seg1 = np.unique(np.concatenate([np.arange(n + 1) * step_log10, np.log10(anchors_s)]))
    m = int(round(1.0 / step_fraction))
    if not np.isclose(m * step_fraction, 1.0):
        raise SystemExit("\n[step_15c] HALT: CUMULATIVE_FRACTION_STEP does not divide 1\n")
    fractions = 1.0 - np.arange(1, m + 1) * step_fraction        # below 1, down to 0
    fractions[-1] = 0.0
    keys = np.concatenate([seg1, LOG_JOIN + (1.0 - fractions)])
    durations = 10.0 ** seg1
    durations[np.searchsorted(seg1, np.log10(anchors_s))] = anchors_s
    labels = pl.DataFrame({
        "segment": [SEGMENT_DURATION] * seg1.size + [SEGMENT_FRACTION] * fractions.size,
        "duration_s": list(durations) + [None] * fractions.size,
        "fraction_of_modelled_2h_power": [None] * seg1.size + list(fractions),
    }, schema={"segment": pl.String, "duration_s": pl.Float64,
               "fraction_of_modelled_2h_power": pl.Float64})
    if not np.all(np.diff(keys) > 0):
        raise SystemExit("\n[step_15c] HALT: the cumulative grid is not strictly "
                         "increasing\n")
    return keys, labels


def athlete_curve_values(curve: pl.DataFrame, anchors_s: np.ndarray, aid: str
                         ) -> np.ndarray:
    """The athlete's FPCA-modelled curve at the anchors, in anchor order. HALTs unless it has
    anchor_idx 0..N-1 at the grid's durations and is positive, finite and strictly
    decreasing."""
    c = curve.sort("anchor_idx")
    if (c["anchor_idx"].to_list() != list(range(anchors_s.size))
            or not np.array_equal(c["duration_s"].to_numpy().astype(float), anchors_s)):
        raise SystemExit(f"\n[step_15c] HALT: athlete {aid}'s FPCA-modelled curve is not on the "
                         f"grid's {anchors_s.size} anchors\n")
    w = c["curve_wkg"].to_numpy().astype(float)
    if not (np.all(np.isfinite(w)) and np.all(w > 0) and np.all(np.diff(w) < 0)):
        raise SystemExit(f"\n[step_15c] HALT: athlete {aid}'s FPCA-modelled curve is not "
                         f"positive, finite and strictly decreasing\n")
    return w


def ordering_key(p: np.ndarray, w: np.ndarray, anchors_s: np.ndarray) -> np.ndarray:
    """The ordering key of each power p > 0 (W/kg): log10 sustainable duration (log-log
    straight lines between the anchors) for p at or above the 2 h value w[-1];
    log10 T_JOIN_S + (1 - p / w[-1]) below it; -inf above the 1 s value (open top)."""
    p_2h = w[-1]
    out = np.full(p.shape, -np.inf)
    m = (p <= w[0]) & (p >= p_2h)
    out[m] = np.interp(np.log10(p[m]), np.log10(w[::-1]), np.log10(anchors_s)[::-1])
    m = (p < p_2h) & (p > 0)
    out[m] = LOG_JOIN + (1.0 - p[m] / p_2h)
    return out


def season_cumulative(key: np.ndarray, weight: np.ndarray, grid: np.ndarray
                      ) -> tuple[np.ndarray, float]:
    """(cumulative share of `weight` with key <= each grid value, open-top share). HALTs on
    a non-positive total, a key beyond the grid, or a share that does not end at 1."""
    total = float(weight.sum())
    if not total > 0:
        raise SystemExit("\n[step_15c] HALT: a season with no counted time or work\n")
    idx = np.searchsorted(grid, key, side="left")          # -inf (open top) -> 0
    if idx.size and int(idx.max()) >= grid.size:
        raise SystemExit("\n[step_15c] HALT: an ordering key lies beyond the grid\n")
    h = np.bincount(idx, weights=weight, minlength=grid.size)
    cum = np.cumsum(h) / total
    if abs(cum[-1] - 1.0) > CUMULATIVE_SHARE_END_TOL:
        raise SystemExit(f"\n[step_15c] HALT: a season's cumulative share ends at "
                         f"{cum[-1]!r}, not 1\n")
    open_top = float(weight[np.isneginf(key)].sum()) / total
    return cum, open_top


def athlete_curves(df: pl.DataFrame, w: np.ndarray, anchors_s: np.ndarray,
                   grid: np.ndarray, cohort_years: list[int], aid: str
                   ) -> tuple[np.ndarray, np.ndarray, float, float, int, tuple[int, int, int]]:
    """Season-mean cumulative pedalling-time and work shares on `grid`, the season-mean
    open-top shares, the season count, and the athlete's (pedalling, coasting, gap) second
    totals, from the athlete's per-second rows `df` (PARTITION_COLUMNS, cohort years only).
    Pedalling = non-gap with power_wkg > 0; coasting = non-gap with power_wkg <= 0."""
    for col in ("power_w", "power_wkg"):
        bad = df.filter(pl.col(col).is_null() | ~pl.col(col).cast(pl.Float64).is_finite())
        if bad.height:
            raise SystemExit(f"\n[step_15c] HALT: athlete {aid} has {bad.height} null or "
                             f"non-finite {col} second(s)\n")
    if df.filter(pl.col("is_gap").is_null() | ~pl.col("is_gap").is_in([0, 1])).height:
        raise SystemExit(f"\n[step_15c] HALT: athlete {aid} has an is_gap value outside "
                         f"0 / 1\n")
    counted = df.filter((pl.col("is_gap") == 0) & (pl.col("power_wkg") > 0))
    n_gap = int((df["is_gap"] == 1).sum())
    n_coast = df.height - n_gap - counted.height
    if counted.filter(pl.col("power_w") <= 0).height:
        raise SystemExit(f"\n[step_15c] HALT: athlete {aid} has a second with power_wkg > 0 "
                         f"and power_w <= 0\n")
    years = sorted(counted["year"].unique().to_list())
    if years != cohort_years:
        raise SystemExit(f"\n[step_15c] HALT: athlete {aid}: seasons with counted seconds "
                         f"{years} differ from the cohort's {cohort_years}\n")
    ft, fw, ot, ow = [], [], [], []
    for yr in years:
        g = counted.filter(pl.col("year") == yr)
        p = g["power_wkg"].to_numpy().astype(np.float64)
        key = ordering_key(p, w, anchors_s)
        c_t, o_t = season_cumulative(key, np.ones_like(p), grid)
        c_w, o_w = season_cumulative(key, g["power_w"].to_numpy().astype(np.float64), grid)
        ft.append(c_t)
        fw.append(c_w)
        ot.append(o_t)
        ow.append(o_w)
    return (np.mean(ft, axis=0), np.mean(fw, axis=0), float(np.mean(ot)),
            float(np.mean(ow)), len(years), (counted.height, n_coast, n_gap))


# ---------------------------------------------------------------------------
# The rule
# ---------------------------------------------------------------------------

def transform(inputs: dict) -> dict:
    cohort = inputs["cohort_ays"].collect()
    anchors_s = anchor_durations(inputs["grid"].collect())
    grid, labels = cumulative_grid(anchors_s)
    curves = inputs["per_athlete_modelled_curve"].collect()
    measured = inputs["per_athlete_28anchor"].collect()
    aids = sorted(cohort["athlete_id"].unique().to_list())
    curve_aids = set(curves["athlete_id"].unique().to_list())
    if curve_aids != set(aids):
        raise SystemExit(f"\n[step_15c] HALT: modelled-curve athletes differ from the "
                         f"batch's cohort athletes ({len(curve_aids ^ set(aids))} differ)\n")
    per_ath, ath_rows = [], []
    for aid in aids:
        c_ath = curves.filter(pl.col("athlete_id") == aid)
        w = athlete_curve_values(c_ath, anchors_s, aid)
        m_ath = measured.filter(pl.col("athlete_id") == aid)
        m_at = {int(d): float(v) for d, v in zip(m_ath["duration_s"], m_ath["mmp_wkg"])}
        if int(anchors_s[0]) not in m_at or int(T_JOIN_S) not in m_at:
            raise SystemExit(f"\n[step_15c] HALT: athlete {aid} has no measured 1 s or "
                             f"{int(T_JOIN_S)} s MMP\n")
        cohort_years = sorted(cohort.filter(pl.col("athlete_id") == aid)["year"].to_list())
        df = (inputs["partitions"].filter(pl.col("athlete_id") == aid)
              .select(PARTITION_COLUMNS).collect()
              .filter(pl.col("year").is_in(cohort_years)))
        ct, cw, ot, ow, n, (n_ped, n_coast, n_gap) = athlete_curves(
            df, w, anchors_s, grid, cohort_years, aid)
        per_ath.append(pl.concat([
            pl.DataFrame({"athlete_id": [aid] * grid.size,
                          "grid_idx": np.arange(grid.size, dtype=np.int64)}),
            labels,
            pl.DataFrame({"cum_share_pedalling_time": ct, "cum_share_work": cw}),
        ], how="horizontal").select(list(PER_ATHLETE_SCHEMA)).cast(PER_ATHLETE_SCHEMA))
        ath_rows.append({"athlete_id": aid, "n_seasons": n,
                         "open_top_share_pedalling_time": ot, "open_top_share_work": ow,
                         "pedalling_s": n_ped, "coasting_s": n_coast, "gap_s": n_gap,
                         "modelled_2h_power_wkg": float(w[-1]),
                         "measured_2h_power_wkg": m_at[int(T_JOIN_S)],
                         "modelled_1s_power_wkg": float(w[0]),
                         "measured_1s_power_wkg": m_at[int(anchors_s[0])],
                         "monotone_constraint_bound": c_ath["monotone_constraint_bound"][0],
                         "n_curve_ties": int(c_ath["n_curve_ties"][0])})
    # The cohort table needs every athlete: finish builds it. A batch returns it empty.
    empty_cohort = pl.DataFrame(schema=COHORT_SCHEMA)
    if not aids:
        return {"cumulative_duration_per_athlete": pl.DataFrame(schema=PER_ATHLETE_SCHEMA),
                "cumulative_duration_athletes": pl.DataFrame(schema=ATHLETES_SCHEMA),
                "cumulative_duration_cohort": empty_cohort}
    return {"cumulative_duration_per_athlete": pl.concat(per_ath).sort(["athlete_id",
                                                                        "grid_idx"]),
            "cumulative_duration_athletes": pl.DataFrame(ath_rows, schema=ATHLETES_SCHEMA)
                                              .sort("athlete_id"),
            "cumulative_duration_cohort": empty_cohort}


def cohort_disclosure(athletes: pl.DataFrame) -> dict:
    """The cohort table's constant disclosure values: second totals by kind, athletes with a
    constraint-bound or tied FPCA-modelled curve, and the median relative difference of the
    modelled from the measured 2 h power."""
    rel = ((athletes["modelled_2h_power_wkg"] - athletes["measured_2h_power_wkg"])
           / athletes["measured_2h_power_wkg"])
    return {
        "total_pedalling_s": int(athletes["pedalling_s"].sum()),
        "total_coasting_s": int(athletes["coasting_s"].sum()),
        "total_gap_s": int(athletes["gap_s"].sum()),
        "n_athletes_constraint_bound": int(athletes["monotone_constraint_bound"]
                                           .fill_null(False).sum()),
        "n_athletes_with_curve_ties": int((athletes["n_curve_ties"] > 0).sum()),
        "median_rel_diff_modelled_vs_measured_2h_power": float(rel.median()),
    }


def cohort_summary(per_ath: pl.DataFrame, anchors_s: np.ndarray) -> pl.DataFrame:
    """Equal-weight mean and p25 / p50 / p75 over athletes at each grid point, from rows
    sorted (athlete_id, grid_idx). HALTs unless every athlete has the same grid, the grid
    carries every anchor exactly, and every curve is non-decreasing and ends at 1."""
    first = per_ath.filter(pl.col("athlete_id") == per_ath["athlete_id"][0]).sort("grid_idx")
    n_grid = first.height
    n_ath = per_ath["athlete_id"].n_unique()
    if per_ath.height != n_ath * n_grid:
        raise SystemExit("\n[step_15c] HALT: athletes do not share one cumulative grid\n")
    out = first.select(["grid_idx", "segment", "duration_s", "fraction_of_modelled_2h_power"])
    stats = {}
    for col in ("cum_share_pedalling_time", "cum_share_work"):
        m = per_ath[col].to_numpy().reshape(n_ath, n_grid)
        if np.any(np.diff(m, axis=1) < -CUMULATIVE_SHARE_END_TOL) or np.any(
                np.abs(m[:, -1] - 1.0) > CUMULATIVE_SHARE_END_TOL):
            raise SystemExit(f"\n[step_15c] HALT: a {col} curve decreases or does not end "
                             f"at 1\n")
        stats[f"mean_{col}"] = m.mean(axis=0)
        for q in (25, 50, 75):
            stats[f"p{q}_{col}"] = np.percentile(m, q, axis=0)
    anchor_of = {float(a): i for i, a in enumerate(anchors_s)}
    anchor_idx = [anchor_of.get(d) if d is not None else None
                  for d in out["duration_s"].to_list()]
    if sum(a is not None for a in anchor_idx) != anchors_s.size:
        raise SystemExit("\n[step_15c] HALT: the cumulative grid does not carry every anchor "
                         "duration exactly\n")
    return out.with_columns(
        pl.Series("anchor_idx", anchor_idx, dtype=pl.Int64),
        pl.lit(n_ath, dtype=pl.Int64).alias("n_athletes"),
        *[pl.Series(k, v) for k, v in stats.items()])


def finish(frames: dict, inputs: dict) -> dict:
    per_ath = frames["cumulative_duration_per_athlete"].collect().sort(["athlete_id",
                                                                        "grid_idx"])
    athletes = frames["cumulative_duration_athletes"].collect().sort("athlete_id")
    cohort = inputs["cohort_ays"].collect()
    expected = cohort.group_by("athlete_id").agg(pl.len().alias("n")).sort("athlete_id")
    got = athletes.select(["athlete_id", pl.col("n_seasons").alias("n")])
    if not got.equals(expected.with_columns(pl.col("n").cast(pl.Int64))):
        raise SystemExit("\n[step_15c] HALT: the athletes and season counts differ from the "
                         "cohort's\n")
    anchors_s = anchor_durations(inputs["grid"].collect())
    disclosed = cohort_disclosure(athletes)
    summary = (cohort_summary(per_ath, anchors_s)
               .with_columns(*[pl.lit(v).alias(k) for k, v in disclosed.items()])
               .select(list(COHORT_SCHEMA)).cast(COHORT_SCHEMA))
    at_2h = summary.filter(pl.col("anchor_idx") == anchors_s.size - 1).row(0, named=True)
    total = (disclosed["total_pedalling_s"] + disclosed["total_coasting_s"]
             + disclosed["total_gap_s"])
    return {
        "cumulative_duration_per_athlete": per_ath,
        "cumulative_duration_athletes": athletes,
        "cumulative_duration_cohort": summary,
        "_receipt": "\n".join([
            "# step_15c receipt", "",
            f"- Athletes: {athletes.height}; seasons: {int(athletes['n_seasons'].sum())}; "
            f"grid points: {summary.height} (duration segment: uniform "
            f"{CUMULATIVE_GRID_STEP_LOG10} log10 s plus the {anchors_s.size} anchors; "
            f"fraction segment: steps of {CUMULATIVE_FRACTION_STEP}).",
            f"- Seconds: pedalling {disclosed['total_pedalling_s']} "
            f"({disclosed['total_pedalling_s'] / total:.1%}), coasting "
            f"{disclosed['total_coasting_s']} ({disclosed['total_coasting_s'] / total:.1%}), "
            f"recording gap {disclosed['total_gap_s']} ({disclosed['total_gap_s'] / total:.1%}).",
            f"- Mean open-top share: pedalling time "
            f"{athletes['open_top_share_pedalling_time'].mean():.3g}, "
            f"work {athletes['open_top_share_work'].mean():.3g}.",
            f"- Mean share at or above the FPCA-modelled 2 h power: pedalling time "
            f"{at_2h['mean_cum_share_pedalling_time']:.3g}, work "
            f"{at_2h['mean_cum_share_work']:.3g}.",
            f"- FPCA-modelled curves: {disclosed['n_athletes_constraint_bound']} "
            f"constraint-bound, {disclosed['n_athletes_with_curve_ties']} with ties; median "
            f"(modelled - measured) / measured at 2 h: "
            f"{disclosed['median_rel_diff_modelled_vs_measured_2h_power']:+.2%}.",
            ""]),
    }
