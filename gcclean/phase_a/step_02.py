"""Step 02: the delivered cohort (the AY set of the deposit's athlete_years table), the per-AY
clean MMP and the per-stratum population mean curve that feeds the canonical grid."""
from __future__ import annotations

import polars as pl

from gcclean.phase_a.athlete_meta import require_unique_athlete_ids
from gcclean.phase_a.config import STRATA


def load_cohort_ays(ay_meta: pl.DataFrame) -> pl.DataFrame:
    """Return (athlete_id, year) for the delivered cohort: the deposit's own
    athlete_years table is the surviving AY set. Sorted, so the deposit's row order does
    not depend on the hash order of unique()."""
    if not isinstance(ay_meta, pl.DataFrame):
        raise TypeError("load_cohort_ays takes the ay_meta DataFrame, not a path")
    return ay_meta.select(["athlete_id", "year"]).unique().sort(["athlete_id", "year"])


def aggregate_clean(
    clean_mmp: pl.DataFrame,
    sex_meta: pl.DataFrame,
    strata: tuple[str, ...] = STRATA,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Return (per_ay_clean, pop_mean_clean).

    per_ay is the per-(athlete_id, year, duration_s) max of mmp_wkg, sorted. pop_mean
    is the per-stratum mean over AYs per duration; per_ay_w is sorted before that
    group_by so the float accumulation order is fixed and pop_mean is byte-identical
    between runs.
    """
    per_ay = (
        clean_mmp.group_by(["athlete_id", "year", "duration_s"])
        .agg(pl.col("mmp_wkg").max().alias("mmp_wkg"))
        .sort(["athlete_id", "year", "duration_s"])
    )
    per_ay_w = (
        per_ay.join(sex_meta.select(["athlete_id", "sex"]),
                     on="athlete_id", how="left")
              .sort(["duration_s", "athlete_id", "year"])
    )
    # A null or 'unknown' sex would land in "pooled" and drop from both sex strata.
    bad_sex = per_ay_w.filter(
        pl.col("sex").is_null() | ~pl.col("sex").is_in(["male", "female"]))
    n_bad_sex = bad_sex["athlete_id"].n_unique()
    if n_bad_sex:
        raise SystemExit(
            f"\n[step_02] HALT: {n_bad_sex} athlete(s) have no usable sex in "
            f"athlete_meta (null or not in {{male, female}} after the left join) -- "
            f"they would silently enter the pooled population-mean curve while "
            f"silently dropping from both the male and female strata.\n")
    rows = []
    for stratum in strata:
        if stratum == "pooled":
            sub = per_ay_w
        elif stratum == "male":
            sub = per_ay_w.filter(pl.col("sex") == "male")
        elif stratum == "female":
            sub = per_ay_w.filter(pl.col("sex") == "female")
        else:
            raise ValueError(f"unknown stratum: {stratum}")
        agg = (
            sub.group_by("duration_s")
            .agg(
                pl.col("mmp_wkg").mean().alias("mmp_wkg_mean"),
                pl.struct(["athlete_id", "year"]).n_unique().alias("n_ays"),
            )
            .with_columns(pl.lit(stratum).alias("stratum"))
            .select(["stratum", "duration_s", "mmp_wkg_mean", "n_ays"])
        )
        rows.append(agg)
    pop_mean = pl.concat(rows).sort(["stratum", "duration_s"])
    return per_ay, pop_mean


def run(per_ay_native: pl.DataFrame, ay_meta: pl.DataFrame,
        athlete_meta: pl.DataFrame) -> dict[str, pl.DataFrame]:
    cohort = load_cohort_ays(ay_meta)

    # The cohort comes from the athlete_years table, the MMP from the deposit's per-second
    # tree; both directions are checked, so neither side can silently drop an AY.
    mmp_ays = per_ay_native.select(["athlete_id", "year"]).unique()
    orphan = mmp_ays.join(cohort, on=["athlete_id", "year"], how="anti")
    if orphan.height:
        raise SystemExit(
            f"\n[step_02] HALT: {orphan.height} per-ride AY(s) absent from the delivered "
            f"cohort (ay_meta); e.g. {orphan.head(3).to_dicts()}\n")
    missing = cohort.join(mmp_ays, on=["athlete_id", "year"], how="anti")
    if missing.height:
        raise SystemExit(
            f"\n[step_02] HALT: {missing.height} cohort AY(s) in ay_meta produced no "
            f"per-ride MMP; e.g. {missing.head(3).to_dicts()}\n")

    sex_meta = require_unique_athlete_ids(athlete_meta)
    per_ay, pop_mean = aggregate_clean(per_ay_native, sex_meta)
    return {
        "characterization_cohort_ays": cohort,
        "per_ay_mmp_wkg_clean": per_ay,
        "pop_mean_mmp_wkg_clean": pop_mean,
    }
