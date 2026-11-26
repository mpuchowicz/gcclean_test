"""Step 01: per-ride and per-AY native MMP (W/kg) of the deposit, at the native GCOD durations
(the Puchowicz & Skiba 2025 replication grid), with the zero-filled gap seconds inside each best
window. The per-AY season best is the max over the AY's rides; the AY-pooled population mean
per stratum is a diagnostic (step 02's clean variant feeds the canonical grid)."""
from __future__ import annotations

import numpy as np
import polars as pl

from gcclean.phase_a.athlete_meta import require_unique_athlete_ids
from gcclean.phase_a.config import STRATA
from gcclean.phase_a.deposit_read import with_activity_id
from gcclean.phase_a.partition_mmp import compute_partition_mmp


POP_MEAN_SCHEMA = {"stratum": pl.String, "duration_s": pl.Int64,
                   "mmp_wkg_mean": pl.Float64, "n_ays": pl.Int64}


def check_mmp_finite_nonnegative(df: pl.DataFrame, name: str) -> None:
    """RAISE SystemExit unless every mmp-valued column of df is non-null, finite and
    >= 0."""
    for col in ("mmp_wkg", "mmp_wkg_mean"):
        if col not in df.columns:
            continue
        bad = df.filter(pl.col(col).is_null() | ~pl.col(col).is_finite()
                        | (pl.col(col) < 0))
        if bad.height:
            raise SystemExit(
                f"\n[step_01] HALT: {bad.height} row(s) of {name} have a null, "
                f"non-finite or negative {col} (stage 01 postcondition: finite and "
                f"non-negative). e.g. {bad.head(3).to_dicts()}\n")


def ride_conservation_problems(
    athlete_id: str,
    delivered_keys: pl.DataFrame,
    out_keys: pl.DataFrame,
    manifest_n_rides: int | None,
) -> list[str]:
    """Ride conservation for one athlete: the output ride set must EQUAL the delivered
    ride set, and the delivered ride count must equal the manifest n_rides. Returns the
    problems (empty = conserved)."""
    problems: list[str] = []
    d = delivered_keys.select(["year", "ride_idx"]).unique()
    o = out_keys.select(["year", "ride_idx"]).unique()
    missing = d.join(o, on=["year", "ride_idx"], how="anti")
    extra = o.join(d, on=["year", "ride_idx"], how="anti")
    if missing.height:
        problems.append(f"{athlete_id}: {missing.height} delivered ride(s) absent from "
                        f"per_ride_mmp, e.g. {missing.head(3).to_dicts()}")
    if extra.height:
        problems.append(f"{athlete_id}: {extra.height} per_ride_mmp ride(s) not in the "
                        f"partition, e.g. {extra.head(3).to_dicts()}")
    if manifest_n_rides is None:
        problems.append(f"{athlete_id}: partition has no manifest row")
    elif int(manifest_n_rides) != d.height:
        problems.append(f"{athlete_id}: partition carries {d.height} ride(s) but the "
                        f"manifest says n_rides={int(manifest_n_rides)}")
    return problems


def season_mmp_per_ay(per_ride: pl.DataFrame) -> pl.DataFrame:
    """Per-AY max MMP across an athlete's rides per duration."""
    return (
        per_ride.group_by(["athlete_id", "year", "duration_s"])
        .agg(pl.col("mmp_wkg").max().alias("mmp_wkg"))
        .sort(["athlete_id", "year", "duration_s"])
    )


def population_mean_curve(per_ay: pl.DataFrame, sex: pl.DataFrame) -> pl.DataFrame:
    """Population mean MMP (W/kg) per stratum, one row per (stratum, duration); the mean
    over AYs at each duration. per_ay is sorted on (duration_s, athlete_id, year) first
    so the float accumulation order is fixed. A null or non-{male, female} sex HALTs."""
    joined = per_ay.join(sex, on="athlete_id", how="left").sort(
        ["duration_s", "athlete_id", "year"]
    )
    bad_sex = joined.filter(
        pl.col("sex").is_null() | ~pl.col("sex").is_in(["male", "female"]))
    n_bad_sex = bad_sex["athlete_id"].n_unique()
    if n_bad_sex:
        raise SystemExit(
            f"\n[step_01] HALT: {n_bad_sex} athlete(s) have no usable sex in "
            f"athlete_meta (null or not in {{male, female}} after the left join) "
            f"-- they would silently enter the pooled population-mean curve while "
            f"silently dropping from both the male and female strata.\n")
    rows = []
    strata_filters = {
        "pooled": pl.lit(True),
        "male":   pl.col("sex") == "male",
        "female": pl.col("sex") == "female",
    }
    for stratum in STRATA:
        sub = joined.filter(strata_filters[stratum])
        means = (
            sub.group_by("duration_s")
            .agg(
                pl.col("mmp_wkg").mean().alias("mmp_wkg_mean"),
                pl.len().alias("n_ays"),
            )
            .sort("duration_s")
        )
        for row in means.iter_rows(named=True):
            rows.append({
                "stratum":      stratum,
                "duration_s":   int(row["duration_s"]),
                "mmp_wkg_mean": float(row["mmp_wkg_mean"]),
                "n_ays":        int(row["n_ays"]),
            })
    return pl.DataFrame(rows, schema=POP_MEAN_SCHEMA)


PARTITION_COLUMNS = ["athlete_id", "year", "ride_idx", "time_s", "power_wkg", "is_gap"]


def athlete_mmp(df: pl.DataFrame, durations: np.ndarray):
    """One athlete's partition -> (per-ride MMP, rides with no anchor, the delivered
    (year, ride_idx) keys). HALTs on a NaN / null power_wkg, which means a broken per-AY
    body-mass lock (corrupt deposit)."""
    bad = (df.filter(pl.col("power_wkg").is_null() | ~pl.col("power_wkg").is_finite())
           .select(["athlete_id", "year", "ride_idx"]).unique())
    if bad.height:
        raise SystemExit(
            f"\n[step_01] HALT: {bad.height} delivered ride(s) carry a NaN/null/inf "
            f"power_wkg; e.g. {bad.head(5).to_dicts()}\n")
    dropped: list[dict] = []
    out = compute_partition_mmp(df, durations, dropped=dropped)
    return out, dropped, df.select(["year", "ride_idx"]).unique()


def run(parts, durations: np.ndarray, manifest: pl.DataFrame, athlete_meta: pl.DataFrame,
        write_per_ride) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Per athlete in sorted order: the per-ride MMP (handed to write_per_ride with activity_id
    in place of ride_idx) and its season max. Returns (per_ay, pop_mean)."""
    if manifest["athlete_id"].n_unique() != manifest.height:
        raise SystemExit("\n[step_01] HALT: manifest has duplicate athlete_id rows\n")
    manifest_n = dict(zip(manifest["athlete_id"].to_list(), manifest["n_rides"].to_list()))
    per_ay_parts: list[pl.DataFrame] = []
    dropped_rides: list[dict] = []
    conservation: list[str] = []
    for aid, (out, dropped, delivered) in zip(
            parts.ids, parts.map(athlete_mmp, PARTITION_COLUMNS, durations), strict=True):
        dropped_rides.extend(dropped)
        conservation.extend(ride_conservation_problems(
            aid, delivered, out.select(["year", "ride_idx"]), manifest_n.get(aid)))
        check_mmp_finite_nonnegative(out, "per_ride_mmp")
        if out.filter(pl.col("n_gap_s_best_window").is_null()
                      | (pl.col("n_gap_s_best_window") < 0)).height:
            raise SystemExit("\n[step_01] HALT: a present MMP row has no best-window gap "
                             "count\n")
        per_ay_parts.append(season_mmp_per_ay(out))
        write_per_ride(with_activity_id(out, parts.ride_to_activity(aid)))
    if dropped_rides:
        raise SystemExit(
            f"\n[step_01] HALT: {len(dropped_rides)} delivered ride(s) have no anchor "
            f"duration <= their length and would vanish from per_ride_mmp. "
            f"e.g. {dropped_rides[:5]}\n")
    if conservation:
        raise SystemExit(
            f"\n[step_01] HALT: ride conservation broken in "
            f"{len(conservation)} check(s): {conservation[:5]}\n")
    per_ay = pl.concat(per_ay_parts, how="vertical")
    check_mmp_finite_nonnegative(per_ay, "per_ay_mmp")
    sex = require_unique_athlete_ids(athlete_meta).select(["athlete_id", "sex"])
    pop_mean = population_mean_curve(per_ay, sex)
    check_mmp_finite_nonnegative(pop_mean, "pop_mean_mmp")
    return per_ay, pop_mean
