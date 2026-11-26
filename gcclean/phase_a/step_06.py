"""Step 06: per-AY and per-athlete MMP (W/kg) at the 28 canonical anchors, with the gap seconds
of the ride supplying each season best, and each athlete's mean body mass across seasons. The
athlete mean curves are the FPCA input of the monotone FPCA validation and phase B."""
from __future__ import annotations

import polars as pl

from gcclean.phase_a.config import N_DATA_REGION_ANCHORS
from gcclean.phase_a.deposit_invariants import (
    GAP_DTYPE_PER_ATHLETE,
    GAP_DTYPE_PER_AY,
    DepositInvariantError,
    check_athlete_mean_curves,
    check_body_mass_table,
    check_gap_counts,
)
from gcclean.phase_a.partition_mmp import compute_partition_mmp


GAP_COL = "n_gap_s_best_window"




def season_best_with_gaps(per_ride: pl.DataFrame) -> pl.DataFrame:
    """Per (athlete_id, year, duration_s): the max mmp_wkg over the AY's rides and the
    n_gap_s_best_window of the ride supplying it (exact ties -> lowest ride_idx)."""
    return (
        per_ride.sort(["athlete_id", "year", "duration_s", "mmp_wkg", "ride_idx"],
                      descending=[False, False, False, True, False])
        .group_by(["athlete_id", "year", "duration_s"], maintain_order=True)
        .agg(pl.col("mmp_wkg").first(), pl.col(GAP_COL).first())
    )


def athlete_mean_curves(per_ay: pl.DataFrame) -> pl.DataFrame:
    """One curve per athlete: at each anchor the arithmetic mean of mmp_wkg and of the gap
    count across the athlete's AYs, every season weighted equally, plus n_seasons. The
    polars mean skips nulls, so the caller checks the per-AY counts (check_gap_counts)
    before calling this. The sort fixes the float accumulation order.
    Output: athlete_id, duration_s, mmp_wkg, n_gap_s_best_window (Float64), n_seasons."""
    return (per_ay.sort(["athlete_id", "duration_s", "year"])
            .group_by(["athlete_id", "duration_s"], maintain_order=True)
            .agg(pl.col("mmp_wkg").cast(pl.Float64).mean(),
                 pl.col(GAP_COL).cast(pl.Float64).mean(),
                 pl.len().cast(pl.Int64).alias("n_seasons"))
            .select(["athlete_id", "duration_s", "mmp_wkg", GAP_COL, "n_seasons"]))


def athlete_mean_body_mass(ay_meta: pl.DataFrame) -> pl.DataFrame:
    """One row per athlete: the arithmetic mean across seasons of the athlete_years
    table's median_body_mass_kg. RAISES on a null, non-finite or non-positive season mass or a
    duplicated (athlete_id, year). Output: athlete_id, n_seasons, mean_body_mass_kg."""
    seasons = ay_meta.select(["athlete_id", "year",
                              pl.col("median_body_mass_kg").cast(pl.Float64)])
    if seasons.select(["athlete_id", "year"]).is_duplicated().any():
        raise RuntimeError("[step_06] ay_meta repeats an (athlete_id, year)")
    mass = seasons["median_body_mass_kg"]
    if mass.null_count() or not mass.is_finite().all() or (mass <= 0).any():
        raise RuntimeError("[step_06] a season has a null, non-finite or non-positive "
                           "median_body_mass_kg in ay_meta")
    return (seasons.sort(["athlete_id", "year"])
            .group_by("athlete_id", maintain_order=True)
            .agg(pl.len().cast(pl.Int64).alias("n_seasons"),
                 pl.col("median_body_mass_kg").mean().alias("mean_body_mass_kg")))


def check_anchor_vectors(df: pl.DataFrame, keys: list[str], unit: str,
                         anchors: list[int]) -> None:
    """HALT unless every unit carries exactly the grid's anchors, once each."""
    per_unit = (df.sort([*keys, "duration_s"])
                .group_by(keys, maintain_order=True)
                .agg(pl.col("duration_s").cast(pl.Int64).alias("d")))
    want = [int(a) for a in anchors]
    bad = [r for r in per_unit.iter_rows(named=True) if list(r["d"]) != want]
    if bad:
        raise SystemExit(
            f"\n[step_06] HALT: {len(bad)} {unit}(s) do not carry exactly the "
            f"{len(anchors)} grid anchors. A ragged vector would silently corrupt the FPCA "
            f"basis (this is its input). e.g. {bad[:3]}\n")


PARTITION_COLUMNS = ["athlete_id", "year", "ride_idx", "time_s", "power_wkg", "is_gap"]


def athlete_season_best(df: pl.DataFrame, anchors) -> pl.DataFrame:
    """One athlete's per-AY season best at the anchors; the season best depends only on that
    athlete's rides."""
    return (season_best_with_gaps(compute_partition_mmp(df, anchors).rechunk())
            .with_columns(pl.col("mmp_wkg").cast(pl.Float64))
            .sort(["athlete_id", "year", "duration_s"]))


def run(parts, ay_meta: pl.DataFrame, grid: pl.DataFrame) -> dict[str, pl.DataFrame]:
    grid = grid.sort("anchor_idx")
    anchors = grid["duration_s"].to_numpy().astype(int)
    if anchors.size != N_DATA_REGION_ANCHORS:
        raise SystemExit(f"\n[step_06] HALT: the grid has {anchors.size} anchors, expected "
                         f"{N_DATA_REGION_ANCHORS}\n")

    per_ay = pl.concat(list(parts.map(athlete_season_best, PARTITION_COLUMNS, anchors)),
                       how="vertical")
    missing = ay_meta.select(["athlete_id", "year"]).unique().join(
        per_ay.select(["athlete_id", "year"]).unique(), on=["athlete_id", "year"],
        how="anti")
    if missing.height:
        raise SystemExit(f"\n[step_06] HALT: {missing.height} cohort AY(s) have no MMP rows; "
                         f"e.g. {missing.head(3).to_dicts()}\n")
    check_anchor_vectors(per_ay, ["athlete_id", "year"], "AY", anchors.tolist())
    # The per-AY counts are checked before the athlete mean, whose polars mean would skip a
    # null count; the athlete table is checked after it.
    try:
        check_gap_counts(per_ay, "per_ay_mmp_wkg_28anchor", GAP_DTYPE_PER_AY)
        per_athlete = athlete_mean_curves(per_ay)
        check_gap_counts(per_athlete, "per_athlete_mmp_wkg_28anchor", GAP_DTYPE_PER_ATHLETE)
    except DepositInvariantError as exc:
        raise SystemExit(f"\n[step_06] HALT: {exc}\n") from exc
    body_mass = athlete_mean_body_mass(
        ay_meta.join(per_ay.select(["athlete_id", "year"]).unique(),
                     on=["athlete_id", "year"], how="semi"))
    try:
        check_body_mass_table(body_mass, per_athlete, ay_meta, per_ay)
        check_athlete_mean_curves(per_athlete, per_ay)
    except DepositInvariantError as exc:
        raise SystemExit(f"\n[step_06] HALT: {exc}\n") from exc
    check_anchor_vectors(per_athlete, ["athlete_id"], "athlete", anchors.tolist())
    return {
        "per_ay_mmp_wkg_28anchor": per_ay,
        "per_athlete_mmp_wkg_28anchor": per_athlete,
        "per_athlete_mean_body_mass": body_mass,
    }
