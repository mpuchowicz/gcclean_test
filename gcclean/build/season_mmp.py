"""Season MMP: the athlete-year's best value at each screening duration over its live rides, in watts and, where the athlete-year's body mass is plausible, in W/kg."""

from __future__ import annotations

import polars as pl

from gcclean.build.config import MAX_WEIGHT_KG, MIN_WEIGHT_KG, SCREENING_DURATIONS_S


DEFAULT_MIN_BODY_MASS_KG = float(MIN_WEIGHT_KG)
DEFAULT_MAX_BODY_MASS_KG = float(MAX_WEIGHT_KG)


def recompute_season_mmp_9(
    ride_mmp_9: pl.DataFrame,
    excluded_rides: pl.DataFrame,
    surviving_ay: pl.DataFrame,
    body_mass: pl.DataFrame,
    *,
    min_body_mass_kg: float = DEFAULT_MIN_BODY_MASS_KG,
    max_body_mass_kg: float = DEFAULT_MAX_BODY_MASS_KG,
) -> pl.DataFrame:
    if min_body_mass_kg <= 0 or max_body_mass_kg <= min_body_mass_kg:
        raise ValueError(
            f"Body-mass envelope must satisfy 0 < min < max, got [{min_body_mass_kg}, {max_body_mass_kg}]"
        )
    n = len(SCREENING_DURATIONS_S)
    excluded_keys = excluded_rides.select(["athlete_id", "year", "ride_idx"]).unique()
    rides = ride_mmp_9.join(surviving_ay, on=["athlete_id", "year"], how="inner").join(
        excluded_keys, on=["athlete_id", "year", "ride_idx"], how="anti"
    )
    bad_len = rides.filter((pl.col("mmp_9_w").list.len() != n).fill_null(True))
    if bad_len.height:
        raise ValueError(
            f"recompute_season_mmp_9: {bad_len.height} ride(s) have mmp_9_w length != {n} (or a null list) -- a short/null MMP vector silently drops durations from the season max. e.g. {bad_len.select(['athlete_id', 'year', 'ride_idx']).head(3).to_dicts()}"
        )
    ride_expanded = rides.with_columns(
        [pl.col("mmp_9_w").list.get(k).alias(f"_pos_{k}") for k in range(n)]
    )
    season = ride_expanded.group_by(["athlete_id", "year"]).agg(
        [pl.col(f"_pos_{k}").max().alias(f"_season_pos_{k}") for k in range(n)]
    )
    season = season.with_columns(
        pl.concat_list([pl.col(f"_season_pos_{k}") for k in range(n)]).alias("mmp_9_w")
    ).select(["athlete_id", "year", "mmp_9_w"])
    body_mass_norm = _ensure_kg_column(body_mass)
    season = season.join(body_mass_norm, on=["athlete_id", "year"], how="left")
    bm = pl.col("median_body_mass_kg")
    season = season.with_columns(
        pl.when(bm.is_null())
        .then(pl.lit("missing"))
        .when(bm < min_body_mass_kg)
        .then(pl.lit("implausible_low"))
        .when(bm > max_body_mass_kg)
        .then(pl.lit("implausible_high"))
        .otherwise(pl.lit("plausible"))
        .alias("body_mass_status")
    )
    plausible = pl.col("body_mass_status") == "plausible"
    season = season.with_columns(
        pl.concat_list(
            [
                pl.when(plausible)
                .then(pl.col("mmp_9_w").list.get(k) / bm)
                .otherwise(pl.lit(None, dtype=pl.Float64))
                for k in range(n)
            ]
        ).alias("mmp_9_wkg")
    )
    return season.select(
        ["athlete_id", "year", "median_body_mass_kg", "mmp_9_w", "mmp_9_wkg", "body_mass_status"]
    )


def _ensure_kg_column(body_mass: pl.DataFrame) -> pl.DataFrame:
    if "median_body_mass_kg" in body_mass.columns:
        return body_mass
    if "median_body_mass" in body_mass.columns:
        return body_mass.rename({"median_body_mass": "median_body_mass_kg"})
    raise ValueError(
        "body_mass frame must contain median_body_mass_kg (or legacy median_body_mass)"
    )


