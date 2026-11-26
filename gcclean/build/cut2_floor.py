"""Cut 2, performance floor: an athlete-year is cut when, at some screening duration, its season
MMP is below the lower fence (median - MAD_K * MAD of its sex) on both watts and W/kg. Fences
come from the M and F athlete-years; any other athlete-year is tested against the female fence."""

from __future__ import annotations

import polars as pl
from gcclean.build.config import MAD_K, SCREENING_DURATIONS_S


def _explode_positions(season: pl.DataFrame) -> pl.DataFrame:
    n = len(SCREENING_DURATIONS_S)
    return season.with_columns(
        [pl.col("mmp_9_w").list.get(k).alias(f"_w_{k}") for k in range(n)]
        + [pl.col("mmp_9_wkg").list.get(k).alias(f"_wkg_{k}") for k in range(n)]
    )


def compute_floor_values(season_with_gender: pl.DataFrame) -> pl.DataFrame:
    exploded = _explode_positions(season_with_gender)
    rows = []
    for gender in ["M", "F"]:
        g = exploded.filter(pl.col("gender") == gender)
        for k, D in enumerate(SCREENING_DURATIONS_S):
            for axis_tag, col in [("w", f"_w_{k}"), ("wkg", f"_wkg_{k}")]:
                vals = g.get_column(col).drop_nulls()
                if len(vals) == 0:
                    rows.append(
                        {
                            "gender": gender,
                            "duration_s": D,
                            "axis": axis_tag,
                            "median": None,
                            "mad": None,
                            "fence": None,
                            "n": 0,
                        }
                    )
                    continue
                med = float(vals.median())
                mad = float((vals - med).abs().median())
                rows.append(
                    {
                        "gender": gender,
                        "duration_s": D,
                        "axis": axis_tag,
                        "median": med,
                        "mad": mad,
                        "fence": med - MAD_K * mad,
                        "n": len(vals),
                    }
                )
    return pl.DataFrame(
        rows,
        schema={
            "gender": pl.Utf8,
            "duration_s": pl.Int64,
            "axis": pl.Utf8,
            "median": pl.Float64,
            "mad": pl.Float64,
            "fence": pl.Float64,
            "n": pl.Int64,
        },
    )


def apply_fences(season_with_gender: pl.DataFrame, floor_df: pl.DataFrame) -> pl.DataFrame:
    exploded = _explode_positions(season_with_gender)
    lu = {
        (r["gender"], r["duration_s"], r["axis"]): r["fence"]
        for r in floor_df.iter_rows(named=True)
    }
    exploded = exploded.with_columns(
        pl.when(pl.col("gender").is_in(["M", "F"]))
        .then(pl.col("gender"))
        .otherwise(pl.lit("F"))
        .alias("_test_gender")
    )
    fail_cols = []
    for k, D in enumerate(SCREENING_DURATIONS_S):
        fw_M = lu.get(("M", D, "w"))
        fwkg_M = lu.get(("M", D, "wkg"))
        fw_F = lu.get(("F", D, "w"))
        fwkg_F = lu.get(("F", D, "wkg"))
        fence_w = pl.when(pl.col("_test_gender") == "M").then(pl.lit(fw_M)).otherwise(pl.lit(fw_F))
        fence_wkg = (
            pl.when(pl.col("_test_gender") == "M").then(pl.lit(fwkg_M)).otherwise(pl.lit(fwkg_F))
        )
        pass_w = (pl.col(f"_w_{k}") >= fence_w).fill_null(False)
        pass_wkg = (pl.col(f"_wkg_{k}") >= fence_wkg).fill_null(False)
        passes = pass_w | pass_wkg
        fail_cols.append(pl.when(passes).then(None).otherwise(pl.lit(f"{D}s")).alias(f"_fail_{D}"))
    exploded = exploded.with_columns(fail_cols)
    exploded = exploded.with_columns(
        pl.concat_list([pl.col(f"_fail_{D}") for D in SCREENING_DURATIONS_S])
        .list.drop_nulls()
        .alias("fail_reasons")
    )
    return exploded.select(["athlete_id", "year", "gender", "fail_reasons"])


def build_manifest(flagged: pl.DataFrame) -> pl.DataFrame:
    rows = []
    for row in flagged.iter_rows(named=True):
        reasons_str = ",".join(row["fail_reasons"])
        rows.append(
            {
                "athlete_id": row["athlete_id"],
                "year": row["year"],
                "cut_number": "2",
                "cut_name": "floor",
                "reason": "below_mad_floor",
                "details": f"failed_at={reasons_str}",
            }
        )
    return pl.DataFrame(
        rows,
        schema={
            "athlete_id": pl.Utf8,
            "year": pl.Int64,
            "cut_number": pl.Utf8,
            "cut_name": pl.Utf8,
            "reason": pl.Utf8,
            "details": pl.Utf8,
        },
    )


# An empty sex stratum gives a null fence, and a null fence fails every athlete-year of that
# sex at that duration, so an incomplete fence table stops the build.
def check_fence_completeness(floor_df: pl.DataFrame) -> list[str]:
    n_expected = 2 * len(SCREENING_DURATIONS_S) * 2
    violations = []
    if floor_df.height != n_expected:
        violations.append(f"fence table has {floor_df.height} rows, expected {n_expected}")
    bad = floor_df.filter(pl.col("fence").is_null() | pl.col("fence").is_nan() | (pl.col("n") == 0))
    if bad.height > 0:
        violations.append(
            f"{bad.height} empty/null fence row(s) -- an empty gender stratum "
            f"would silently mass-cut that gender at that duration: {bad.to_dicts()}"
        )
    return violations
