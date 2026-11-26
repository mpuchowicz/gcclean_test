"""Cut 3, volatility: an athlete-year is cut when no single ride moves its season MMP by
LOO_VOLATILITY_THRESHOLD_PCT or more at any screening duration. A duration where only one ride
has data gives no influence (null) and cannot cut."""

from __future__ import annotations

import polars as pl
from gcclean.build.config import LOO_VOLATILITY_THRESHOLD_PCT


def build_manifest(flagged: pl.DataFrame) -> pl.DataFrame:
    rows = []
    for row in flagged.iter_rows(named=True):
        rows.append(
            {
                "athlete_id": row["athlete_id"],
                "year": row["year"],
                "cut_number": "3",
                "cut_name": "volatility",
                "reason": "low_volatility",
                "details": f"max_influence={row['max_influence']:.3f}%<{LOO_VOLATILITY_THRESHOLD_PCT}%",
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


def flag_low_volatility(influence: pl.DataFrame) -> pl.DataFrame:
    return influence.filter(
        pl.col("max_influence").is_not_null()
        & (pl.col("max_influence") < LOO_VOLATILITY_THRESHOLD_PCT)
    )
