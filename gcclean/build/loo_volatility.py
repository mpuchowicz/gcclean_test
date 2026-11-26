"""Leave-one-out influence of each ride on the season MMP, per athlete-year and screening duration:
100 * (season max - season max without the ride) / season max."""

from __future__ import annotations

import polars as pl
from gcclean.build.config import SCREENING_DURATIONS_S


def _influence_at_position(m1, cnt_m1, m2, n_non_null):
    if m1 is None or n_non_null == 0:
        return (None, False)
    if cnt_m1 >= 2:
        return (0.0, False)
    if n_non_null == 1:
        return (None, True)
    if m2 is None:
        return (None, False)
    return (100.0 * (m1 - m2) / m1, False)


def compute_loo_influence(ride_mmp_9: pl.DataFrame) -> pl.DataFrame:
    n = len(SCREENING_DURATIONS_S)
    expanded = ride_mmp_9.with_columns(
        [pl.col("mmp_9_w").list.get(k).alias(f"_p_{k}") for k in range(n)]
    )
    agg_exprs = [pl.len().alias("n_rides")]
    for k in range(n):
        col = pl.col(f"_p_{k}")
        agg_exprs.append(col.max().alias(f"_m1_{k}"))
        agg_exprs.append((col == col.max()).sum().alias(f"_cnt_{k}"))
        agg_exprs.append(col.filter(col < col.max()).max().alias(f"_m2_{k}"))
        agg_exprs.append(col.is_not_null().sum().alias(f"_nn_{k}"))
    agg = expanded.group_by(["athlete_id", "year"]).agg(agg_exprs)
    rows = []
    for row in agg.iter_rows(named=True):
        infs: list[float | None] = []
        n_single = 0
        for k in range(n):
            inf, hit = _influence_at_position(
                row[f"_m1_{k}"], row[f"_cnt_{k}"], row[f"_m2_{k}"], row[f"_nn_{k}"]
            )
            infs.append(inf)
            if hit:
                n_single += 1
        non_null = [x for x in infs if x is not None]
        max_inf = max(non_null) if non_null else None
        rows.append(
            {
                "athlete_id": row["athlete_id"],
                "year": row["year"],
                "n_rides": row["n_rides"],
                "influence_9": infs,
                "max_influence": max_inf,
                "n_single_ride_durations": n_single,
            }
        )
    return pl.DataFrame(
        rows,
        schema={
            "athlete_id": pl.Utf8,
            "year": pl.Int64,
            "n_rides": pl.Int64,
            "influence_9": pl.List(pl.Float64),
            "max_influence": pl.Float64,
            "n_single_ride_durations": pl.Int64,
        },
    )
