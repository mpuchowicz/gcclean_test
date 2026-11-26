"""Cut 0, body mass: an athlete-year is cut when the median of its rides' recorded body mass is missing, zero, or outside MIN_WEIGHT_KG to MAX_WEIGHT_KG. The median is taken over the athlete-year's rides still in the data at Cut 0, after the non-cycling and duplicate removals (operator 2026-11-16, S6), and is frozen there for every later screen and the shipped W/kg; the unrounded median (median_weight_raw_kg) is the body mass every later step and the deposit use, and the rounded median_weight_kg is a record only."""

from __future__ import annotations

import polars as pl

from gcclean.build.config import MAX_WEIGHT_KG, MIN_WEIGHT_KG


_MANIFEST_SCHEMA = {
    "athlete_id": pl.Utf8,
    "year": pl.Int64,
    "cut_number": pl.Utf8,
    "cut_name": pl.Utf8,
    "reason": pl.Utf8,
    "details": pl.Utf8,
}


def compute_median_weights(metrics: pl.DataFrame, surviving_ay: pl.DataFrame) -> pl.DataFrame:
    agg = metrics.group_by(["athlete_id", "year"]).agg(
        pl.col("athlete_weight_kg").median().alias("median_weight_raw_kg")
    )
    return (
        surviving_ay.select(["athlete_id", "year"])
        .join(agg, on=["athlete_id", "year"], how="left")
        .with_columns(
            pl.col("median_weight_raw_kg").round(0).cast(pl.Int64).alias("median_weight_kg")
        )
    )


def _classify(raw: float | None) -> tuple[str | None, str | None]:
    if raw is None:
        return ("missing_weight", "median_weight=None")
    if raw != raw:
        return ("missing_weight", "median_weight=NaN")
    if raw == 0:
        return ("zero_weight", f"median_weight={raw:.1f}")
    if raw < MIN_WEIGHT_KG or raw > MAX_WEIGHT_KG:
        return (
            "out_of_range",
            f"median_weight={raw:.1f}kg (range {MIN_WEIGHT_KG}-{MAX_WEIGHT_KG}kg)",
        )
    return (None, None)


def build_manifest(median_weights: pl.DataFrame) -> pl.DataFrame:
    rows = []
    for r in median_weights.iter_rows(named=True):
        reason, details = _classify(r["median_weight_raw_kg"])
        if reason is None:
            continue
        rows.append(
            {
                "athlete_id": r["athlete_id"],
                "year": r["year"],
                "cut_number": "0",
                "cut_name": "body_mass",
                "reason": reason,
                "details": details,
            }
        )
    return pl.DataFrame(rows, schema=_MANIFEST_SCHEMA)


def build_durable_artifact(
    median_weights: pl.DataFrame, surviving_keys: pl.DataFrame
) -> pl.DataFrame:
    return median_weights.join(
        surviving_keys.select(["athlete_id", "year"]), on=["athlete_id", "year"], how="inner"
    ).select(["athlete_id", "year", "median_weight_raw_kg", "median_weight_kg"])


def load_body_mass(out) -> pl.DataFrame:
    """The frozen Cut 0 body mass, (athlete_id, year, median_body_mass_kg): the one reader every
    later screen and the deposit use."""
    from gcclean.common import halt

    m = pl.read_parquet(out / "ay_median_weights.parquet").select(
        ["athlete_id", "year", pl.col("median_weight_raw_kg").alias("median_body_mass_kg")]
    )
    if m.select(["athlete_id", "year"]).is_duplicated().any():
        halt("ay_median_weights holds an athlete-year twice")
    return m
