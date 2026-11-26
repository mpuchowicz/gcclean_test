"""
Step 10 -- OmPD parameter reference percentiles (Table C) and descriptives (Tab 2).

Two aggregations of step 09's per_athlete_ompd_params, stratified pooled / male / female:

  reference_ompd_param_percentiles: the 11-point percentile set per (stratum, parameter,
      unit); numpy quantile(method="linear"). 4 parameters x 2 units x 3 strata x 11 = 264
      rows.
  per_athlete_ompd_param_descriptives: count / mean / sd / min / p25 / p50 / p75 / max per
      (stratum, parameter, unit). 4 x 2 x 3 x 8 = 192 rows.

Parameters Pmax, W', CP, A, each in two units: per_kg (the fit-native W/kg or J/kg) and
absolute (derived: the W/kg parameter times the mean body mass across seasons; not a fit
to watts). Only fit_status == "ok" rows contribute values; the stratum size is counted
before that filter and failed fits are disclosed per cell.

Each cell carries n_athletes_total, n_fit_failed, n_athletes_used, n_bound_pinned (own
parameter at its limit), n_any_at_limit (any parameter at its limit; a pinned sibling
distorts the others), n_non_identifiable, n_pmax_above_mean_1s (Pmax cells only; a
structural disclosure, since Pmax is the t -> 0 asymptote), n_gap_in_fit,
median_gap_share_if_gap, n_athletes_one_season and median_n_seasons (over the ok fits).
Per-fit goodness of
fit is the continuous mape_pct / rmse in per_athlete_ompd_params, not a threshold count.
Cells below PERCENTILE_MIN_N_USED used athletes are null.

Inputs (READS): ompd_params (step 09), athlete_meta (the deposit's athletes table; sex).

# Failure modes this code guards against (each would otherwise give a plausible-looking wrong value):
# - Bound-pinned or coupled-pin fits pooled as clean.
#   Handling: n_bound_pinned, n_any_at_limit and n_non_identifiable per cell.
# - A missing disclosure column defaulting a count to 0.
#   Handling: _require_fit_columns RAISES.
# - A null marker read as False.
#   Handling: _ok_flag RAISES on any null marker among ok rows.
# - Stratum size counted after the fit_status filter.
#   Handling: n_athletes_total before the filter, n_fit_failed per cell.
# - Null weight downcounting the absolute cells.
#   Handling: HALT on any null mean_season_body_mass_kg.
# - Norms pooling 1 to N seasons with no disclosure.
#   Handling: attach_season_composition; RAISES on a missing or null n_seasons.
# - Precise percentile from a thin cell.
#   Handling: percentile_table blanks cells below PERCENTILE_MIN_N_USED.
# - Duplicate or missing rows in the athletes table.
#   Handling: require_unique_athlete_ids RAISES; HALT on any fit athlete absent from
#   athlete_meta; pooled n_athletes_total == male + female asserted.
"""
from __future__ import annotations

import numpy as np
import polars as pl

from gcclean.phase_b.config import PERCENTILE_MIN_N_USED, STRATA
from gcclean.phase_b.athlete_meta import require_unique_athlete_ids
from gcclean.phase_b.percentile_table import (
    PERCENTILES,
    attach_season_composition,
    percentile_table,
    stratum_mask,
)
from gcclean.phase_b.summary_statistics import STATISTICS, summary_statistics

READS = {
    "ompd_params": [
        "athlete_id", "mean_season_body_mass_kg", "n_seasons",
        "Pmax_wkg", "Pmax_w", "Wprime_jkg", "Wprime_j", "CP_wkg", "CP_w", "A_wkg", "A_w",
        "rmse", "mape_pct", "n_points", "fit_status",
        "Pmax_at_limit", "Wprime_at_limit", "CP_at_limit", "A_at_limit",
        "Pmax_minus_CP_se", "Wprime_se", "CP_se", "A_se",
        "Pmax_minus_CP_rel_se", "Wprime_rel_se", "CP_rel_se", "A_rel_se",
        "jac_cond", "jac_min_rel_sensitivity", "jac_rank_free", "n_free_params",
        "non_identifiable", "non_identifiable_reasons",
        "Pmax_above_mean_1s", "Pmax_excess_over_mean_1s_wkg",
        "n_fit_anchors_with_gap", "max_gap_share_fit"],
    "athlete_meta": ["athlete_id", "sex", "yob"],
}
OUTPUTS = {
    "reference_ompd_param_percentiles": "outputs/reference_ompd_param_percentiles.parquet",
    "per_athlete_ompd_param_descriptives":
        "outputs/per_athlete_ompd_param_descriptives.parquet",
}

# (parameter, per-kg column, absolute-unit column), canonical reporting order.
PARAMETER_COLUMNS: tuple[tuple[str, str, str], ...] = (
    ("Pmax",   "Pmax_wkg",   "Pmax_w"),
    ("Wprime", "Wprime_jkg", "Wprime_j"),
    ("CP",     "CP_wkg",     "CP_w"),
    ("A",      "A_wkg",      "A_w"),
)

LIMIT_COLS: tuple[str, ...] = tuple(f"{par}_at_limit" for par, _, _ in PARAMETER_COLUMNS)
# Columns read from step 09 beyond the parameter values; a missing one RAISES rather
# than silently defaulting a disclosure count to 0.
REQUIRED_FIT_COLS: tuple[str, ...] = (
    "athlete_id", "fit_status", "mean_season_body_mass_kg", *LIMIT_COLS, "non_identifiable",
    "Pmax_above_mean_1s", "n_fit_anchors_with_gap", "max_gap_share_fit")

CELL_COUNT_SCHEMA: dict[str, pl.DataType] = {
    "n_athletes_total":   pl.Int64,
    "n_fit_failed":       pl.Int64,
    "n_athletes_used":    pl.Int64,
    "n_bound_pinned":     pl.Int64,
    "n_any_at_limit":     pl.Int64,
    "n_non_identifiable": pl.Int64,
    "n_pmax_above_mean_1s": pl.Int64,
    "n_gap_in_fit":       pl.Int64,
    "median_gap_share_if_gap": pl.Float64,
}


def _require_fit_columns(fits: pl.DataFrame) -> None:
    missing = [c for c in REQUIRED_FIT_COLS if c not in fits.columns]
    if missing:
        raise ValueError(
            f"[step_10] per_athlete_ompd_params lacks column(s) {missing}; step 09 "
            f"deposits them. Per-cell disclosure counts must not silently default.")


def _ok_flag(sub: pl.DataFrame, expr) -> np.ndarray:
    """A step 09 marker over fit_status=='ok' rows as a numpy bool array. Step 09
    writes null markers only for failed fits; a null on an ok row RAISES."""
    s = sub.select(expr).to_series()
    if s.null_count():
        raise ValueError(f"[step_10] {s.null_count()} null value(s) in marker "
                         f"{s.name!r} on fit_status=='ok' rows; counts must not "
                         f"silently read null as False")
    return s.to_numpy().astype(bool)


def iter_cells(fits: pl.DataFrame, metadata: pl.DataFrame):
    """Yield (stratum, parameter, unit, col, sub_ok, values, counts) per cell.
    `fits` is ALL of step 09's per-athlete rows (any fit_status)."""
    _require_fit_columns(fits)
    for stratum in STRATA:
        athletes = stratum_mask(metadata, stratum)
        sub_all = fits.join(athletes, on="athlete_id", how="inner").sort("athlete_id")
        n_total = sub_all["athlete_id"].n_unique()
        sub = sub_all.filter(pl.col("fit_status") == "ok")
        n_failed = n_total - sub["athlete_id"].n_unique()
        any_lim = _ok_flag(sub, pl.any_horizontal(list(LIMIT_COLS)).alias("any_at_limit"))
        non_id = _ok_flag(sub, pl.col("non_identifiable"))
        pmax_ext = _ok_flag(sub, pl.col("Pmax_above_mean_1s"))
        gap_any = _ok_flag(sub, (pl.col("n_fit_anchors_with_gap") > 0).alias("gap_any"))
        gap_share = sub["max_gap_share_fit"].to_numpy().astype(float)
        for parameter, perkg_col, abs_col in PARAMETER_COLUMNS:
            own = _ok_flag(sub, pl.col(f"{parameter}_at_limit"))
            for unit, col in (("per_kg", perkg_col), ("absolute", abs_col)):
                vals = sub[col].to_numpy().astype(float)
                finite = np.isfinite(vals)
                gapped = finite & gap_any
                yield stratum, parameter, unit, col, sub, vals, {
                    "n_athletes_total":   int(n_total),
                    "n_fit_failed":       int(n_failed),
                    "n_athletes_used":    int(finite.sum()),
                    "n_bound_pinned":     int((finite & own).sum()),
                    "n_any_at_limit":     int((finite & any_lim).sum()),
                    "n_non_identifiable": int((finite & non_id).sum()),
                    "n_pmax_above_mean_1s": (int((finite & pmax_ext).sum())
                                            if parameter == "Pmax" else None),
                    "n_gap_in_fit":       int(gapped.sum()),
                    "median_gap_share_if_gap": (float(np.median(gap_share[gapped]))
                                                if gapped.any() else None),
                }


def build_ompd_param_percentiles(
    fits: pl.DataFrame, metadata: pl.DataFrame,
) -> pl.DataFrame:
    """Long table: (stratum, parameter, unit, percentile, value, <cell counts>)."""
    rows = []
    for stratum, parameter, unit, _col, _sub, vals, counts in iter_cells(fits, metadata):
        pct_values, pct_status = percentile_table(
            vals, min_n=PERCENTILE_MIN_N_USED, return_status=True)
        for p, val, vst in zip(PERCENTILES, pct_values, pct_status):
            rows.append({
                "stratum":      stratum,
                "parameter":    parameter,
                "unit":         unit,
                "percentile":   float(p),
                "value":        float(val) if np.isfinite(val) else None,
                "value_status": str(vst),
                **counts,
            })
    return pl.DataFrame(rows, schema={
        "stratum":      pl.String,
        "parameter":    pl.String,
        "unit":         pl.String,
        "percentile":   pl.Float64,
        "value":        pl.Float64,
        "value_status": pl.String,
        **CELL_COUNT_SCHEMA,
    })


def build_ompd_param_descriptives(
    fits: pl.DataFrame, metadata: pl.DataFrame,
) -> pl.DataFrame:
    """Long table: (stratum, parameter, unit, statistic, value, <cell counts>)."""
    rows = []
    for stratum, parameter, unit, col, sub, _vals, counts in iter_cells(fits, metadata):
        stats = summary_statistics(sub, col)
        for stat in STATISTICS:
            rows.append({
                "stratum":   stratum,
                "parameter": parameter,
                "unit":      unit,
                "statistic": stat,
                "value":     float(stats[stat]) if stats[stat] is not None else None,
                **counts,
            })
    return pl.DataFrame(rows, schema={
        "stratum":   pl.String,
        "parameter": pl.String,
        "unit":      pl.String,
        "statistic": pl.String,
        "value":     pl.Float64,
        **CELL_COUNT_SCHEMA,
    })


def check_inputs(fits: pl.DataFrame, metadata: pl.DataFrame) -> None:
    """HALT checks run before either table is built (raise SystemExit)."""
    _require_fit_columns(fits)
    missing_w = fits.filter(pl.col("mean_season_body_mass_kg").is_null())
    if missing_w.height > 0:
        raise SystemExit(
            f"\n[step_10] HALT: {missing_w.height} athlete(s) in "
            f"per_athlete_ompd_params have null mean_season_body_mass_kg (step 09 HALTs on this; "
            f"the deposit is inconsistent). e.g. "
            f"{missing_w['athlete_id'].head(5).to_list()}\n")
    missing_meta = fits.join(metadata, on="athlete_id", how="anti")
    if missing_meta.height:
        bad = missing_meta.select("athlete_id").unique()
        raise SystemExit(
            f"\n[step_10] HALT: {bad.height} athlete(s) in per_athlete_ompd_params "
            f"have no athlete_meta row -- every stratum (including 'pooled') is "
            f"built by joining against athlete_meta, so a coverage gap here silently "
            f"drops the athlete from every published OmPD percentile/"
            f"descriptive. e.g. {bad.head(5)['athlete_id'].to_list()}\n")


def transform(inputs: dict) -> dict:
    metadata = require_unique_athlete_ids(
        inputs["athlete_meta"].collect()).select(["athlete_id", "sex"])
    fits = inputs["ompd_params"].collect()
    check_inputs(fits, metadata)

    # Season composition describes the athletes whose fits enter the values (ok fits).
    seasons = (fits.filter(pl.col("fit_status") == "ok")
               .select(["athlete_id", "n_seasons"]).unique())
    table = attach_season_composition(build_ompd_param_percentiles(fits, metadata),
                                      seasons, metadata)
    descriptives = attach_season_composition(build_ompd_param_descriptives(fits, metadata),
                                             seasons, metadata)

    n_by_stratum: dict[str, int] = {}
    for stratum in STRATA:
        n_by_stratum[stratum] = int(table.filter(
            (pl.col("stratum") == stratum)
            & (pl.col("parameter") == "Pmax")
            & (pl.col("unit") == "per_kg"))["n_athletes_total"].max())
    if {"pooled", "male", "female"} <= set(n_by_stratum):
        if n_by_stratum["pooled"] != n_by_stratum["male"] + n_by_stratum["female"]:
            raise SystemExit(
                f"\n[step_10] HALT: pooled n_athletes_total="
                f"{n_by_stratum['pooled']} != male ({n_by_stratum['male']}) + "
                f"female ({n_by_stratum['female']}) -- the strata have "
                f"silently diverged from a partition of the same cohort.\n")
    return {
        "reference_ompd_param_percentiles": table,
        "per_athlete_ompd_param_descriptives": descriptives,
    }
