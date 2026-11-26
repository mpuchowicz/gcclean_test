"""Duplicate rides, in four passes: the same ride uploaded by two athletes (matched on date, sport, duration and the first ten MMP points, then on the full curve), and the same ride stored twice by one athlete (same start time, then same full curve). In each cluster one copy is kept: across athletes, the athlete with more power rides; within an athlete, the earliest."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

import numpy as np
import polars as pl


FINGERPRINT_MMP_HEAD_N: int = 10
FINGERPRINT_WORKOUT_PRECISION_S: int = 1
DUPLICATE_FLAG: str = "duplicate_ride_nonprimary"
CURVE_FP_MIN_LEN: int = 30
CURVE_DUPLICATE_FLAG: str = "duplicate_ride_nonprimary_curve"
TIMESTAMP_DUPLICATE_FLAG: str = "duplicate_ride_nonprimary_timestamp"
CURVE_WITHIN_DUPLICATE_FLAG: str = "duplicate_ride_nonprimary_curve_within"
STEP_LABEL: str = "step_03b"


def curve_hash(power_mmp) -> str:
    arr = np.round(np.asarray(power_mmp, dtype=np.float64), 4)
    return hashlib.sha1(arr.tobytes()).hexdigest()


def fingerprint_ride(
    date_str: str, sport_type: str | None, workout_time: float | int, power_mmp_head: list[float]
) -> str:
    wt_int = int(
        round(float(workout_time) / FINGERPRINT_WORKOUT_PRECISION_S)
        * FINGERPRINT_WORKOUT_PRECISION_S
    )
    mmp_str = ",".join((f"{float(v):.4f}" for v in power_mmp_head[:FINGERPRINT_MMP_HEAD_N]))
    payload = f"{date_str}|{sport_type}|{wt_int}|{mmp_str}"
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()


# rides_df carries, per ride, a summary of its GoldenCheetah power curve instead of the curve
# (ride_cuts.curve_summaries): _n (length, null when there is no curve), _max, _min, _head (the
# first FINGERPRINT_MMP_HEAD_N values) and _ch (curve_hash of the full curve, set where the curve
# is eligible for curve fingerprints). Every test below reads those, so the same rides are tested
# the same way as on the full curve.
_HAS_CURVE = pl.col("_n").is_not_null() & (pl.col("_n") > 0)
_CURVE_FP_ELIGIBLE = (
    pl.col("_n").is_not_null()
    & (pl.col("_n") >= CURVE_FP_MIN_LEN)
    & (pl.col("_max") != pl.col("_min"))
)


def power_rides_per_athlete(rides_df: pl.DataFrame) -> dict[str, int]:
    counts = (
        rides_df.filter(_HAS_CURVE)
        .group_by("athlete_id")
        .agg(pl.len().alias("n_power_rides"))
    )
    return dict(zip(counts["athlete_id"].to_list(), counts["n_power_rides"].to_list()))


@dataclass(frozen=True)
class DedupResult:
    excluded_rides: pl.DataFrame
    manifest: pl.DataFrame
    fingerprints_total: int
    duplicated_fingerprints: int
    rides_dropped: int
    primaries_kept_n_gcods: int
    nonprimary_n_gcods_with_any_drop: int
    curve_clusters: int = 0
    curve_rides_dropped: int = 0
    curve_nonprimary_n_gcods: int = 0
    timestamp_clusters: int = 0
    timestamp_rides_dropped: int = 0
    timestamp_n_gcods: int = 0
    curve_within_clusters: int = 0
    curve_within_rides_dropped: int = 0
    curve_within_n_gcods: int = 0


_EXCLUDED_RIDES_SCHEMA = {
    "athlete_id": pl.Utf8,
    "year": pl.Int64,
    "ride_idx": pl.Int64,
    "flag": pl.Utf8,
    "excluded_at": pl.Utf8,
    "details": pl.Utf8,
}
_MANIFEST_SCHEMA = {
    "athlete_id": pl.Utf8,
    "ride_idx": pl.Int64,
    "year": pl.Int64,
    "fingerprint": pl.Utf8,
    "primary_athlete_id": pl.Utf8,
    "primary_n_power_rides": pl.Int64,
}


def _compute_fingerprints(rides_df: pl.DataFrame) -> pl.DataFrame:
    has_data = (
        _HAS_CURVE
        & pl.col("date").is_not_null()
        & pl.col("sport_type").is_not_null()
        & pl.col("workout_time_s").is_not_null()
    )
    eligible = rides_df.filter(has_data)
    rows = eligible.iter_rows(named=True)
    fps: list[dict] = []
    for r in rows:
        fp = fingerprint_ride(
            r["date"], r["sport_type"], r["workout_time_s"], list(r["_head"])
        )
        fps.append(
            {
                "athlete_id": r["athlete_id"],
                "year": r["year"],
                "ride_idx": r["ride_idx"],
                "fingerprint": fp,
            }
        )
    return pl.DataFrame(
        fps,
        schema={
            "athlete_id": pl.Utf8,
            "year": pl.Int64,
            "ride_idx": pl.Int64,
            "fingerprint": pl.Utf8,
        },
    )


def choose_primary(cluster_athlete_ids: list[str], power_counts: dict[str, int]) -> tuple[str, int]:
    best: tuple[int, str] | None = None
    for aid in sorted(set(cluster_athlete_ids)):
        n = int(power_counts.get(aid, 0))
        key = (-n, aid)
        if best is None or key < best:
            best = key
    return (best[1], -best[0])


def apply_dedup(
    rides_df: pl.DataFrame, excluded_rides_df: pl.DataFrame | None = None
) -> DedupResult:
    if excluded_rides_df is None:
        excluded_rides_df = pl.DataFrame(schema=_EXCLUDED_RIDES_SCHEMA)
    else:
        pass
    fps = _compute_fingerprints(rides_df)
    n_fingerprints_total = int(fps["fingerprint"].n_unique()) if fps.height else 0
    cluster_size = (
        fps.group_by("fingerprint").agg(
            pl.col("athlete_id").n_unique().alias("n_athletes_in_cluster")
        )
        if fps.height
        else pl.DataFrame(schema={"fingerprint": pl.Utf8, "n_athletes_in_cluster": pl.Int64})
    )
    duplicated_fps = cluster_size.filter(pl.col("n_athletes_in_cluster") > 1)
    duplicated_set = set(duplicated_fps["fingerprint"].to_list())
    power_counts = power_rides_per_athlete(rides_df)
    manifest_rows: list[dict] = []
    excl_rows: list[dict] = []
    primaries_kept: set[str] = set()
    nonprimaries_with_drop: set[str] = set()
    if duplicated_set:
        clustered = fps.filter(pl.col("fingerprint").is_in(list(duplicated_set)))
        for fp, group in clustered.group_by("fingerprint", maintain_order=False):
            fp_str = fp[0] if isinstance(fp, tuple) else fp
            aids_in_cluster = group["athlete_id"].to_list()
            primary_aid, primary_n = choose_primary(aids_in_cluster, power_counts)
            primaries_kept.add(primary_aid)
            details_str = json.dumps(
                {
                    "primary_athlete_id": primary_aid,
                    "fingerprint": fp_str,
                    "primary_n_power_rides": primary_n,
                },
                sort_keys=True,
            )
            for r in group.iter_rows(named=True):
                if r["athlete_id"] == primary_aid:
                    continue
                manifest_rows.append(
                    {
                        "athlete_id": r["athlete_id"],
                        "ride_idx": int(r["ride_idx"]),
                        "year": int(r["year"]),
                        "fingerprint": fp_str,
                        "primary_athlete_id": primary_aid,
                        "primary_n_power_rides": int(primary_n),
                    }
                )
                excl_rows.append(
                    {
                        "athlete_id": r["athlete_id"],
                        "year": int(r["year"]),
                        "ride_idx": int(r["ride_idx"]),
                        "flag": DUPLICATE_FLAG,
                        "excluded_at": STEP_LABEL,
                        "details": details_str,
                    }
                )
                nonprimaries_with_drop.add(r["athlete_id"])
    pass1_keys = {(r["athlete_id"], r["year"], r["ride_idx"]) for r in excl_rows}
    eligible2 = rides_df.filter(_CURVE_FP_ELIGIBLE).select(["athlete_id", "year", "ride_idx", "_ch"])
    curve_rows: list[dict] = []
    for r in eligible2.iter_rows(named=True):
        key = (r["athlete_id"], r["year"], r["ride_idx"])
        if key in pass1_keys:
            continue
        curve_rows.append(
            {
                "athlete_id": r["athlete_id"],
                "year": int(r["year"]),
                "ride_idx": int(r["ride_idx"]),
                "fingerprint": "curve:" + r["_ch"],
            }
        )
    curve_fps = (
        pl.DataFrame(
            curve_rows,
            schema={
                "athlete_id": pl.Utf8,
                "year": pl.Int64,
                "ride_idx": pl.Int64,
                "fingerprint": pl.Utf8,
            },
        )
        if curve_rows
        else pl.DataFrame(
            schema={
                "athlete_id": pl.Utf8,
                "year": pl.Int64,
                "ride_idx": pl.Int64,
                "fingerprint": pl.Utf8,
            }
        )
    )
    curve_cluster_size = (
        curve_fps.group_by("fingerprint").agg(pl.col("athlete_id").n_unique().alias("n_athletes"))
        if curve_fps.height
        else pl.DataFrame(schema={"fingerprint": pl.Utf8, "n_athletes": pl.UInt32})
    )
    curve_dup_set = set(
        curve_cluster_size.filter(pl.col("n_athletes") > 1)["fingerprint"].to_list()
    )
    n_curve_clusters = len(curve_dup_set)
    curve_nonprimaries: set[str] = set()
    n_curve_dropped = 0
    if curve_dup_set:
        clustered2 = curve_fps.filter(pl.col("fingerprint").is_in(list(curve_dup_set)))
        for fp, group in clustered2.group_by("fingerprint", maintain_order=False):
            fp_str = fp[0] if isinstance(fp, tuple) else fp
            primary_aid, primary_n = choose_primary(group["athlete_id"].to_list(), power_counts)
            details_str = json.dumps(
                {
                    "primary_athlete_id": primary_aid,
                    "fingerprint": fp_str,
                    "primary_n_power_rides": primary_n,
                },
                sort_keys=True,
            )
            for r in group.iter_rows(named=True):
                if r["athlete_id"] == primary_aid:
                    continue
                manifest_rows.append(
                    {
                        "athlete_id": r["athlete_id"],
                        "ride_idx": int(r["ride_idx"]),
                        "year": int(r["year"]),
                        "fingerprint": fp_str,
                        "primary_athlete_id": primary_aid,
                        "primary_n_power_rides": int(primary_n),
                    }
                )
                excl_rows.append(
                    {
                        "athlete_id": r["athlete_id"],
                        "year": int(r["year"]),
                        "ride_idx": int(r["ride_idx"]),
                        "flag": CURVE_DUPLICATE_FLAG,
                        "excluded_at": STEP_LABEL,
                        "details": details_str,
                    }
                )
                curve_nonprimaries.add(r["athlete_id"])
                n_curve_dropped += 1
    excluded_so_far = pl.DataFrame(
        [
            {"athlete_id": a, "year": y, "ride_idx": ri}
            for a, y, ri in {(r["athlete_id"], r["year"], r["ride_idx"]) for r in excl_rows}
        ],
        schema={"athlete_id": pl.Utf8, "year": pl.Int64, "ride_idx": pl.Int64},
    )
    eligible3 = (
        rides_df.filter(pl.col("date").is_not_null())
        .select(["athlete_id", "year", "ride_idx", "date"])
        .join(excluded_so_far, on=["athlete_id", "year", "ride_idx"], how="anti")
    )
    clusters3 = (
        eligible3.group_by(["athlete_id", "year", "date"])
        .agg(pl.col("ride_idx").sort().alias("ride_idxs"))
        .filter(pl.col("ride_idxs").list.len() > 1)
    )
    n_ts_clusters = clusters3.height
    n_ts_dropped = 0
    ts_nonprimaries: set[str] = set()
    for r in clusters3.iter_rows(named=True):
        aid = r["athlete_id"]
        keep_idx = int(r["ride_idxs"][0])
        fp_str = f"timestamp:{aid}|{r['date']}"
        details_str = json.dumps(
            {
                "primary_athlete_id": aid,
                "fingerprint": fp_str,
                "kept_ride_idx": keep_idx,
                "n_in_cluster": len(r["ride_idxs"]),
            },
            sort_keys=True,
        )
        for ri in r["ride_idxs"][1:]:
            manifest_rows.append(
                {
                    "athlete_id": aid,
                    "ride_idx": int(ri),
                    "year": int(r["year"]),
                    "fingerprint": fp_str,
                    "primary_athlete_id": aid,
                    "primary_n_power_rides": int(power_counts.get(aid, 0)),
                }
            )
            excl_rows.append(
                {
                    "athlete_id": aid,
                    "year": int(r["year"]),
                    "ride_idx": int(ri),
                    "flag": TIMESTAMP_DUPLICATE_FLAG,
                    "excluded_at": STEP_LABEL,
                    "details": details_str,
                }
            )
            ts_nonprimaries.add(aid)
            n_ts_dropped += 1
    excluded_so_far_4 = {(r["athlete_id"], r["year"], r["ride_idx"]) for r in excl_rows}
    eligible4 = rides_df.filter(_CURVE_FP_ELIGIBLE).select(["athlete_id", "year", "ride_idx", "_ch"])
    cw_rows: list[dict] = []
    for r in eligible4.iter_rows(named=True):
        if (r["athlete_id"], r["year"], r["ride_idx"]) in excluded_so_far_4:
            continue
        cw_rows.append(
            {
                "athlete_id": r["athlete_id"],
                "year": int(r["year"]),
                "ride_idx": int(r["ride_idx"]),
                "ch": r["_ch"],
            }
        )
    cw_schema = {"athlete_id": pl.Utf8, "year": pl.Int64, "ride_idx": pl.Int64, "ch": pl.Utf8}
    cw_df = pl.DataFrame(cw_rows, schema=cw_schema)
    n_cw_clusters = 0
    n_cw_dropped = 0
    cw_nonprimaries: set[str] = set()
    if cw_df.height:
        clusters4 = (
            cw_df.group_by(["athlete_id", "ch"])
            .agg(pl.col("year").alias("years"), pl.col("ride_idx").alias("ride_idxs"))
            .filter(pl.col("ride_idxs").list.len() > 1)
        )
        n_cw_clusters = clusters4.height
        for r in clusters4.iter_rows(named=True):
            aid = r["athlete_id"]
            members = sorted(zip([int(y) for y in r["years"]], [int(i) for i in r["ride_idxs"]]))
            keep_year, keep_idx = members[0]
            fp_str = f"curve_within:{r['ch']}"
            details_str = json.dumps(
                {
                    "primary_athlete_id": aid,
                    "fingerprint": fp_str,
                    "kept_year": keep_year,
                    "kept_ride_idx": keep_idx,
                    "n_in_cluster": len(members),
                },
                sort_keys=True,
            )
            for yr, ri in members[1:]:
                manifest_rows.append(
                    {
                        "athlete_id": aid,
                        "ride_idx": ri,
                        "year": yr,
                        "fingerprint": fp_str,
                        "primary_athlete_id": aid,
                        "primary_n_power_rides": int(power_counts.get(aid, 0)),
                    }
                )
                excl_rows.append(
                    {
                        "athlete_id": aid,
                        "year": yr,
                        "ride_idx": ri,
                        "flag": CURVE_WITHIN_DUPLICATE_FLAG,
                        "excluded_at": STEP_LABEL,
                        "details": details_str,
                    }
                )
                cw_nonprimaries.add(aid)
                n_cw_dropped += 1
    manifest = pl.DataFrame(manifest_rows, schema=_MANIFEST_SCHEMA)
    new_excl = pl.DataFrame(excl_rows, schema=_EXCLUDED_RIDES_SCHEMA)
    if excluded_rides_df.height:
        prior = excluded_rides_df.select(list(_EXCLUDED_RIDES_SCHEMA)).filter(
            pl.col("excluded_at") != STEP_LABEL
        )
        excluded_updated = pl.concat([prior, new_excl], how="vertical")
    else:
        excluded_updated = new_excl
    return DedupResult(
        excluded_rides=excluded_updated,
        manifest=manifest,
        fingerprints_total=n_fingerprints_total,
        duplicated_fingerprints=duplicated_fps.height,
        rides_dropped=manifest.height,
        primaries_kept_n_gcods=len(primaries_kept),
        nonprimary_n_gcods_with_any_drop=len(nonprimaries_with_drop),
        curve_clusters=n_curve_clusters,
        curve_rides_dropped=n_curve_dropped,
        curve_nonprimary_n_gcods=len(curve_nonprimaries),
        timestamp_clusters=n_ts_clusters,
        timestamp_rides_dropped=n_ts_dropped,
        timestamp_n_gcods=len(ts_nonprimaries),
        curve_within_clusters=n_cw_clusters,
        curve_within_rides_dropped=n_cw_dropped,
        curve_within_n_gcods=len(cw_nonprimaries),
    )
