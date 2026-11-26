"""summary_statistics -- the eight-statistic summary shared by the descriptive tables.

Step 03 (cohort descriptives) reports count / mean / sd / min / p25 / p50 / p75 / max per
cell through this function. Phase B carries the same function for its steps 08 and 10, so
every descriptive table uses one estimator.

# Failure modes this code guards against (each would otherwise give a plausible-looking wrong value):
# - Non-finite values summarised as if absent.
#   Handling: nulls are dropped and counted out of `count`; any NaN or +-inf in a float
#   column RAISES ValueError, because polars' drop_nulls keeps NaN and it would poison
#   mean and sd.
"""
from __future__ import annotations

import polars as pl

STATISTICS = ("count", "mean", "sd", "min", "p25", "p50", "p75", "max")


def summary_statistics(df: pl.DataFrame, value_col: str) -> dict:
    """Return count, mean, sd, min, p25, p50, p75, max for value_col.

    Nulls are dropped (count reports the number of non-null values). NaN and
    +-inf are NOT silently ignored: polars' drop_nulls keeps NaN, which would
    poison mean / sd, so any non-finite value in a float column RAISES
    ValueError.
    """
    sub = df.select(pl.col(value_col)).drop_nulls()
    if sub.schema[value_col].is_float():
        n_bad = int(sub.select((~pl.col(value_col).is_finite()).sum()).item())
        if n_bad:
            raise ValueError(
                f"summary_statistics: {n_bad} non-finite (NaN/inf) value(s) in "
                f"{value_col!r}; refusing to summarise them as if absent")
    n = sub.height
    if n == 0:
        return {s: None for s in STATISTICS}
    row = sub.select(
        pl.len().alias("count"),
        pl.col(value_col).mean().alias("mean"),
        pl.col(value_col).std().alias("sd"),
        pl.col(value_col).min().alias("min"),
        pl.col(value_col).quantile(0.25, interpolation="linear").alias("p25"),
        pl.col(value_col).quantile(0.50, interpolation="linear").alias("p50"),
        pl.col(value_col).quantile(0.75, interpolation="linear").alias("p75"),
        pl.col(value_col).max().alias("max"),
    ).row(0, named=True)
    return {s: row[s] for s in STATISTICS}
