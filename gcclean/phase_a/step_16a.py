"""Step 16a: the cohort's GCOD-native MMP (W) before cleaning: each AY's max over its rides of
the MMP Golden Cheetah stored in the ride JSON, at every duration up to T_JOIN_S."""
from __future__ import annotations

from pathlib import Path

import polars as pl

from gcclean.phase_a.config import T_JOIN_S





ATHLETES_PER_CHUNK = 64


def before_gcod(gcod_mmp: pl.LazyFrame) -> pl.LazyFrame:
    return (
        gcod_mmp
        .filter(pl.col("power_mmp_w").list.len() > 0)
        .explode(["power_mmp_w", "power_mmp_durations_s"])
        .rename({"power_mmp_w": "mmp_w", "power_mmp_durations_s": "duration_s"})
        .filter(
            (pl.col("duration_s") > 0)
            & (pl.col("duration_s") <= T_JOIN_S)
            & pl.col("mmp_w").is_finite()
            & (pl.col("mmp_w") > 0)
        )
        .group_by(["athlete_id", "year", "duration_s"])
        .agg(pl.col("mmp_w").max())
        .with_columns(
            pl.col("athlete_id").cast(pl.String),
            pl.col("year").cast(pl.Int64),
            pl.col("mmp_w").cast(pl.Float64),
        )
        .sort(["athlete_id", "year", "duration_s"])
    )


def run(gcod_mmp_path: Path) -> pl.DataFrame:
    """Per chunk of athletes in sorted order (the result depends only on each athlete's rides)."""
    cols = ["athlete_id", "year", "power_mmp_w", "power_mmp_durations_s"]
    scan = pl.scan_parquet(gcod_mmp_path).select(cols)
    ids = sorted(scan.select(pl.col("athlete_id").unique()).collect()["athlete_id"].to_list())
    parts = []
    for i in range(0, len(ids), ATHLETES_PER_CHUNK):
        chunk = ids[i:i + ATHLETES_PER_CHUNK]
        parts.append(before_gcod(scan.filter(pl.col("athlete_id").is_in(chunk)))
                     .collect(engine="streaming"))
    before = pl.concat(parts, how="vertical")
    if before.height == 0:
        raise SystemExit(
            "\n[step_16a] HALT: the 'before' frame is empty -- no ride carried a usable "
            "GCOD MMP value at any duration <= 7200 s.\n")
    return before
