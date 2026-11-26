"""
Step 08 -- Reference-norm percentile tables and FPC-score descriptives.

Stratified pooled / male / female, one value per athlete:

  (A) reference_fpc_score_percentiles: per (stratum, FPC component < K_FPC_MODEL) the
      11-point percentiles of the per-athlete FPC scores (step 07).
  (B) reference_wkg_pointwise_percentiles: per (stratum, anchor) the percentiles of the
      athlete mean W/kg (phase A step 06) at the 28 measured anchors.
  (Tab 2) per_athlete_fpc_score_descriptives: count / mean / sd / min / p25 / p50 / p75 /
      max per (stratum, component); K_FPC_MODEL x 3 strata x 8 statistics = 72 rows.

Estimator: numpy quantile(method="linear") (Excel PERCENTILE.INC). Percentiles
[1, 2.5, 5, 10, 25, 50, 75, 90, 95, 97.5, 99]. Each cell carries n_athletes_total and
n_athletes_used; a cell below PERCENTILE_MIN_N_USED used athletes is null, and a percentile
p is null unless n_used * min(p, 1 - p) >= PERCENTILE_MIN_TAIL_COUNT. value_status says why
a value is null (ok / below_min_n / beyond_tail_support / no_data).

Table A and Tab 2 also carry n_bound_pinned (used scores whose monotone constraint was
active) and n_nonoptimal (used scores from a non-optimal solve). Table B carries
n_athletes_gap_in_window and median_gap_share_if_gap (zero-filled gap seconds inside the
best windows behind the cell). Every row of A, B and Tab 2 carries n_athletes_one_season
and median_n_seasons: each reference value pools athlete mean curves averaged over 1 to N
seasons.

Inputs (READS): fpc_scores (step 07), per_athlete_28anchor and grid (phase A),
athlete_meta (the deposit's athletes table; sex).

# Failure modes this code guards against (each would otherwise give a plausible-looking wrong value):
# - Gap-diluted best windows aggregated as plain measurements.
#   Handling: Table B carries the gap disclosure; a missing n_gap_s_best_window, or a
#   null, non-finite or negative one, RAISES (require_gap_column).
# - Norms pooling 1 to N seasons with no disclosure.
#   Handling: attach_season_composition on A, B and Tab 2; RAISES on a missing or null
#   n_seasons.
# - Model component list drifting from K_FPC_MODEL.
#   Handling: FPC_COMPONENTS is derived from K_FPC_MODEL; check_model_components RAISES
#   unless the scored set is exactly range(K_FPC_MODEL).
# - Null monotone_constraint_bound coerced to False.
#   Handling: qp_disclosure_counts RAISES unless null iff optimal_inaccurate.
# - Percentile from a too-small cell or beyond the tail support.
#   Handling: percentile_table's min_n and tail rules; value_status per cell.
# - Grid / 28-anchor deposit disagreement written as all-null cells.
#   Handling: build_wkg_pointwise_percentiles RAISES.
# - Duplicate athlete_id in the athletes table fanning out the sex join.
#   Handling: require_unique_athlete_ids RAISES before any join.
# - Athlete missing from the athletes table silently dropped from every stratum.
#   Handling: HALT on any scored or curve athlete absent from the athletes table; pooled
#   n_athletes_total == male + female asserted for Tables A and B.
# - Negative Table B value.
#   Handling: HALT before the frames are returned.
"""
from __future__ import annotations

import numpy as np
import polars as pl

from gcclean.phase_b.config import K_FPC_MODEL, PERCENTILE_MIN_N_USED, STRATA
from gcclean.phase_b.athlete_meta import require_unique_athlete_ids
from gcclean.phase_b.percentile_table import (
    PERCENTILES,
    attach_season_composition,
    percentile_table,
    stratum_mask,
)
from gcclean.phase_b.summary_statistics import STATISTICS, summary_statistics

READS = {
    "fpc_scores": ["athlete_id", "component_idx", "score", "score_status",
                   "monotone_constraint_bound", "solved_at_k", "n_seasons"],
    "per_athlete_28anchor": ["athlete_id", "duration_s", "mmp_wkg", "n_gap_s_best_window",
                             "n_seasons"],
    "grid": ["anchor_idx", "duration_s", "mmp_wkg_ref"],
    "athlete_meta": ["athlete_id", "sex", "yob"],
}
OUTPUTS = {
    "reference_fpc_score_percentiles": "outputs/reference_fpc_score_percentiles.parquet",
    "per_athlete_fpc_score_descriptives": "outputs/per_athlete_fpc_score_descriptives.parquet",
    "reference_wkg_pointwise_percentiles": "outputs/reference_wkg_pointwise_percentiles.parquet",
}

# Component idx -> manuscript-facing label, derived from K_FPC_MODEL. FPC4 is fit by
# step 07 for diagnostic figures and does not enter the reference tables.
FPC_COMPONENTS: tuple[tuple[int, str], ...] = tuple(
    (c, f"FPC{c + 1}") for c in range(K_FPC_MODEL))


def check_model_components(scores: pl.DataFrame,
                           k_model: int = K_FPC_MODEL) -> None:
    """RAISE unless the scored component_idx set is exactly range(k_model) and
    FPC_COMPONENTS matches it."""
    got = sorted(int(c) for c in scores["component_idx"].unique().to_list())
    if got != list(range(k_model)) or [c for c, _ in FPC_COMPONENTS] != got:
        raise ValueError(
            f"[step_08] model components {got} != range(K_FPC_MODEL={k_model}) / "
            f"FPC_COMPONENTS {[c for c, _ in FPC_COMPONENTS]}")


# Step 06's per-(athlete, anchor) best-window gap count.
GAP_COL = "n_gap_s_best_window"


def require_gap_column(per_ath: pl.DataFrame) -> None:
    """RAISE unless per_ath carries GAP_COL, non-null, finite and non-negative on every row.
    A null is a missing count: the Table B gap disclosure must never silently default
    to 0."""
    if GAP_COL not in per_ath.columns:
        raise ValueError(
            f"[step_08] HALT: per-athlete MMP has no {GAP_COL} column; step 06 "
            f"deposits it and Table B carries it per cell.")
    gap = per_ath[GAP_COL].cast(pl.Float64)
    if gap.null_count() or not gap.is_finite().all() or (gap < 0).any():
        raise ValueError(f"[step_08] HALT: null, non-finite or negative {GAP_COL} value(s)")


def gap_disclosure(gaps: np.ndarray, duration_s: float,
                   used: np.ndarray) -> tuple[int, float | None]:
    """(n_with_gap, median gap share among them) over the used athletes at one
    anchor. Share = gap seconds / window length duration_s. RAISES on a null, non-finite
    or negative gap count: the rows here are measured anchors, so a null is a missing
    count and is never read as "no gap"."""
    g_all = np.asarray([np.nan if x is None else x for x in gaps], dtype=float)
    if g_all.shape != np.shape(used) or not np.all(np.isfinite(g_all)) or np.any(g_all < 0):
        raise ValueError(f"[step_08] HALT: null, non-finite or negative {GAP_COL} at "
                         f"{duration_s} s; a measured anchor's gap count is never defaulted")
    g = g_all[used]
    has = g > 0
    n = int(has.sum())
    return n, (float(np.median(g[has] / float(duration_s))) if n else None)


def qp_disclosure_counts(comp: pl.DataFrame, finite: np.ndarray) -> tuple[int, int]:
    """(n_bound_pinned, n_nonoptimal) over the finite (used) scores in comp.

    monotone_constraint_bound is null exactly for optimal_inaccurate solves; RAISE
    otherwise, so a null is never coerced to False. n_bound_pinned counts bound ==
    True; null-bound rows are non-optimal and counted in n_nonoptimal."""
    bound = comp["monotone_constraint_bound"].to_list()
    status = comp["score_status"].to_list()
    for b, st in zip(bound, status):
        if (b is None) != (st == "optimal_inaccurate"):
            raise ValueError(
                f"[step_08] monotone_constraint_bound={b!r} with score_status={st!r}: "
                f"expected null iff optimal_inaccurate")
    is_bound = np.array([b is True for b in bound], dtype=bool)
    nonopt = np.array([st != "optimal" for st in status], dtype=bool)
    return int((finite & is_bound).sum()), int((finite & nonopt).sum())


def build_fpc_score_percentiles(
    scores: pl.DataFrame, metadata: pl.DataFrame,
) -> pl.DataFrame:
    """Long table: (stratum, component_idx, percentile, score, <cell counts>)."""
    rows = []
    for stratum in STRATA:
        athletes = stratum_mask(metadata, stratum)
        sub = (scores.join(athletes, on="athlete_id", how="inner")
               .sort(["athlete_id", "component_idx"]))
        n_total = sub["athlete_id"].n_unique()
        for c in sorted(sub["component_idx"].unique().to_list()):
            comp = sub.filter(pl.col("component_idx") == c)
            comp_scores = comp["score"].to_numpy()
            finite = np.isfinite(comp_scores)
            n_used = int(finite.sum())
            n_bound_pinned, n_nonoptimal = qp_disclosure_counts(comp, finite)
            pct_values, pct_status = percentile_table(
                comp_scores, min_n=PERCENTILE_MIN_N_USED, return_status=True)
            for p, val, vst in zip(PERCENTILES, pct_values, pct_status):
                rows.append({
                    "stratum":           stratum,
                    "component_idx":     int(c),
                    "percentile":        float(p),
                    "score":             float(val) if np.isfinite(val) else None,
                    "value_status":      str(vst),
                    "n_athletes_total":  int(n_total),
                    "n_athletes_used":   n_used,
                    "n_bound_pinned":    n_bound_pinned,
                    "n_nonoptimal":      n_nonoptimal,
                })
    return pl.DataFrame(rows, schema={
        "stratum":          pl.String,
        "component_idx":    pl.Int64,
        "percentile":       pl.Float64,
        "score":            pl.Float64,
        "value_status":     pl.String,
        "n_athletes_total": pl.Int64,
        "n_athletes_used":  pl.Int64,
        "n_bound_pinned":   pl.Int64,
        "n_nonoptimal":     pl.Int64,
    })


def build_fpc_score_descriptives(
    scores: pl.DataFrame, metadata: pl.DataFrame,
) -> pl.DataFrame:
    """Long table: (stratum, component, component_idx, statistic, value, <cell counts>).
    Eight summary statistics per (stratum x component)."""
    rows = []
    for stratum in STRATA:
        athletes = stratum_mask(metadata, stratum)
        sub = (scores.join(athletes, on="athlete_id", how="inner")
               .sort(["athlete_id", "component_idx"]))
        n_total = sub["athlete_id"].n_unique()
        for component_idx, component_name in FPC_COMPONENTS:
            comp_sub = sub.filter(pl.col("component_idx") == component_idx)
            if comp_sub.height == 0 and stratum == "pooled":
                raise ValueError(
                    f"[step_08] no scores for model component {component_name}")
            finite = np.isfinite(comp_sub["score"].to_numpy())
            n_used = int(finite.sum())
            n_bound_pinned, n_nonoptimal = qp_disclosure_counts(comp_sub, finite)
            stats = summary_statistics(comp_sub, "score")
            for stat in STATISTICS:
                rows.append({
                    "stratum":          stratum,
                    "component":        component_name,
                    "component_idx":    int(component_idx),
                    "statistic":        stat,
                    "value":            float(stats[stat])
                                         if stats[stat] is not None else None,
                    "n_athletes_total": int(n_total),
                    "n_athletes_used":  n_used,
                    "n_bound_pinned":   n_bound_pinned,
                    "n_nonoptimal":     n_nonoptimal,
                })
    return pl.DataFrame(rows, schema={
        "stratum":          pl.String,
        "component":        pl.String,
        "component_idx":    pl.Int64,
        "statistic":        pl.String,
        "value":            pl.Float64,
        "n_athletes_total": pl.Int64,
        "n_athletes_used":  pl.Int64,
        "n_bound_pinned":   pl.Int64,
        "n_nonoptimal":     pl.Int64,
    })


def build_wkg_pointwise_percentiles(
    per_ath: pl.DataFrame, metadata: pl.DataFrame,
    anchor_index: pl.DataFrame,
) -> pl.DataFrame:
    """Long table: (stratum, anchor_idx, duration_s, percentile, mmp_wkg, <counts>).

    anchor_index has columns (anchor_idx, duration_s) so the output keeps the canonical
    anchor order. RAISES ValueError if the anchor duration sets of anchor_index and
    per_ath differ, or if any anchor has no per-athlete rows.
    """
    grid_d = set(int(d) for d in anchor_index["duration_s"].to_list())
    data_d = set(int(d) for d in per_ath["duration_s"].unique().to_list())
    if grid_d != data_d:
        raise ValueError(
            f"Table B anchor mismatch: grid-only durations "
            f"{sorted(grid_d - data_d)}, deposit-only durations "
            f"{sorted(data_d - grid_d)} -- the canonical grid and the per-athlete "
            f"28-anchor deposit disagree; refusing to write all-null cells.")
    if anchor_index["duration_s"].is_duplicated().any():
        raise ValueError("Table B anchor_index has duplicated durations")
    require_gap_column(per_ath)
    rows = []
    for stratum in STRATA:
        athletes = stratum_mask(metadata, stratum)
        sub = (per_ath.join(athletes, on="athlete_id", how="inner")
               .sort(["athlete_id", "duration_s"]))
        n_total = sub["athlete_id"].n_unique()
        for d in anchor_index["duration_s"].to_list():
            anchor_id = int(
                anchor_index.filter(pl.col("duration_s") == d)["anchor_idx"][0]
            )
            at_d = sub.filter(pl.col("duration_s") == d)
            vals = at_d["mmp_wkg"].to_numpy()
            if vals.size == 0 and stratum == "pooled":
                raise ValueError(
                    f"Table B anchor duration_s={d} has no per-athlete rows")
            used = np.isfinite(vals)
            n_used = int(used.sum())
            n_gap, med_gap = gap_disclosure(at_d[GAP_COL].to_numpy(), d, used)
            pct_values, pct_status = percentile_table(
                vals, min_n=PERCENTILE_MIN_N_USED, return_status=True)
            for p, val, vst in zip(PERCENTILES, pct_values, pct_status):
                rows.append({
                    "stratum":          stratum,
                    "anchor_idx":       anchor_id,
                    "duration_s":       int(d),
                    "percentile":       float(p),
                    "mmp_wkg":          float(val) if np.isfinite(val) else None,
                    "value_status":     str(vst),
                    "n_athletes_total": int(n_total),
                    "n_athletes_used":  n_used,
                    "n_athletes_gap_in_window": n_gap,
                    "median_gap_share_if_gap":  med_gap,
                })
    return pl.DataFrame(rows, schema={
        "stratum":          pl.String,
        "anchor_idx":       pl.Int64,
        "duration_s":       pl.Int64,
        "percentile":       pl.Float64,
        "mmp_wkg":          pl.Float64,
        "value_status":     pl.String,
        "n_athletes_total": pl.Int64,
        "n_athletes_used":  pl.Int64,
        "n_athletes_gap_in_window": pl.Int64,
        "median_gap_share_if_gap":  pl.Float64,
    })


def _check_partition(table: pl.DataFrame, label: str, mask) -> None:
    """HALT unless the table's pooled n_athletes_total == male + female."""
    n_total: dict[str, int] = {}
    for stratum in STRATA:
        n_total[stratum] = int(
            table.filter((pl.col("stratum") == stratum) & mask)["n_athletes_total"].max())
    if {"pooled", "male", "female"} <= set(n_total):
        if n_total["pooled"] != n_total["male"] + n_total["female"]:
            raise SystemExit(
                f"\n[step_08] HALT: {label} pooled n_athletes_total="
                f"{n_total['pooled']} != male ({n_total['male']}) + female "
                f"({n_total['female']}) -- the strata have silently diverged "
                f"from a partition of the same cohort.\n")


def transform(inputs: dict) -> dict:
    metadata = require_unique_athlete_ids(
        inputs["athlete_meta"].collect()).select(["athlete_id", "sex"])

    # Table A: the model components only (component_idx < K_FPC_MODEL).
    fpc_scores = inputs["fpc_scores"].collect().filter(pl.col("component_idx") < K_FPC_MODEL)
    check_model_components(fpc_scores)

    # Every stratum, pooled included, is an inner join on the athletes table: an athlete
    # missing there would drop from every cell with no other signal.
    missing_meta_fpc = fpc_scores.join(metadata, on="athlete_id", how="anti")
    if missing_meta_fpc.height:
        bad = missing_meta_fpc.select("athlete_id").unique()
        raise SystemExit(
            f"\n[step_08] HALT: {bad.height} athlete(s) with FPC scores have no "
            f"athlete_meta row -- every stratum (including 'pooled') is built "
            f"by joining against athlete_meta, so a coverage gap here silently "
            f"drops the athlete from every published percentile/descriptive, "
            f"not just the sex strata. e.g. {bad.head(5)['athlete_id'].to_list()}\n")

    score_seasons = fpc_scores.select(["athlete_id", "n_seasons"]).unique()
    table_a = attach_season_composition(
        build_fpc_score_percentiles(fpc_scores, metadata), score_seasons, metadata)
    descriptives = attach_season_composition(
        build_fpc_score_descriptives(fpc_scores, metadata), score_seasons, metadata)

    # Table B: the 28 measured anchors.
    per_ath = inputs["per_athlete_28anchor"].collect()
    grid = inputs["grid"].collect().sort("anchor_idx").select(["anchor_idx", "duration_s"])
    missing_meta_ath = per_ath.select(["athlete_id"]).unique().join(
        metadata, on="athlete_id", how="anti")
    if missing_meta_ath.height:
        bad = missing_meta_ath.select("athlete_id").unique()
        raise SystemExit(
            f"\n[step_08] HALT: {bad.height} athlete(s) with per-athlete MMP "
            f"have no athlete_meta row -- Table B's 'pooled' stratum is built "
            f"by joining against athlete_meta, so a coverage gap here silently "
            f"drops the athlete from every published pointwise percentile. "
            f"e.g. {bad.head(5)['athlete_id'].to_list()}\n")

    table_b = attach_season_composition(
        build_wkg_pointwise_percentiles(per_ath, metadata, grid),
        per_ath.select(["athlete_id", "n_seasons"]).unique(), metadata)
    # Percentiles of means of measured maxima are strictly positive by construction.
    bad_b = table_b.filter(pl.col("mmp_wkg").is_not_null() & (pl.col("mmp_wkg") < 0))
    if bad_b.height:
        raise SystemExit(
            f"\n[step_08] HALT: {bad_b.height} negative reference percentile "
            f"value(s) in Table B (min={bad_b['mmp_wkg'].min():.4f} W/kg) -- "
            f"Table B percentiles must be >= 0; a negative is an upstream bug, "
            f"not a value to clamp.\n")

    _check_partition(table_a, "Table A", pl.col("component_idx") == 0)
    _check_partition(table_b, "Table B", pl.lit(True))
    return {
        "reference_fpc_score_percentiles": table_a,
        "per_athlete_fpc_score_descriptives": descriptives,
        "reference_wkg_pointwise_percentiles": table_b,
    }
