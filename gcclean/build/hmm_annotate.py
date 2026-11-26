"""Step 20d: the frozen HMM (PRODUCTION_CONFIG) on every ride that survives screening, from the substrate. A ride that densifies to nothing gets an empty, skipped row; feature_dead_p5 and feature_live_p75 are diagnostics and are valid only where skipped is False."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import numpy as np
import polars as pl
from gcclean.build.substrate_power import densify_and_crop
from gcclean.build.hmm_variants import PRODUCTION_CONFIG, _build_feature, segment


def _config_tag() -> str:
    payload = json.dumps(dataclasses.asdict(PRODUCTION_CONFIG), sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


CONFIG_TAG = _config_tag()
OUT_SCHEMA = {
    "athlete_id": pl.Utf8,
    "year": pl.Int64,
    "ride_idx": pl.Int64,
    "pass1_start_s": pl.Int64,
    "pass1_end_s": pl.Int64,
    "pass1_duration_capped": pl.Boolean,
    "pass1_status": pl.Utf8,
    "active_start_s": pl.Float64,
    "active_end_s": pl.Float64,
    "skipped": pl.Boolean,
    "skip_reason": pl.Utf8,
    "n_live_seconds": pl.Int64,
    "n_dead_seconds": pl.Int64,
    "n_live_runs": pl.Int64,
    "longest_live_run_s": pl.Int64,
    "live_runs": pl.List(pl.List(pl.Int64)),
    "feature_dead_p5": pl.Float64,
    "feature_live_p75": pl.Float64,
    "config_tag": pl.Utf8,
}


def _empty_row(ride: dict, *, pass1_status: str, skip_reason: str) -> dict:
    return {
        "athlete_id": ride["athlete_id"],
        "year": int(ride["year"]),
        "ride_idx": int(ride["ride_idx"]),
        "pass1_start_s": 0,
        "pass1_end_s": 0,
        "pass1_duration_capped": False,
        "pass1_status": pass1_status,
        "active_start_s": None,
        "active_end_s": None,
        "skipped": True,
        "skip_reason": skip_reason,
        "n_live_seconds": 0,
        "n_dead_seconds": 0,
        "n_live_runs": 0,
        "longest_live_run_s": 0,
        "live_runs": [],
        "feature_dead_p5": 0.0,
        "feature_live_p75": 0.0,
        "config_tag": CONFIG_TAG,
    }


def annotate_one(ride: dict, secs, power, mmp_ref_w) -> dict:
    dr = densify_and_crop(secs, power)
    if dr is None:
        return _empty_row(ride, pass1_status="empty", skip_reason="empty_after_densify")
    p_crop = dr.p_crop
    r = segment(p_crop, PRODUCTION_CONFIG, athlete_mmp_ref_w=mmp_ref_w)
    if p_crop.size:
        feat = _build_feature(np.asarray(p_crop, dtype=np.float64), PRODUCTION_CONFIG)
        dead_p5 = float(np.quantile(feat, 0.05))
        live_p75 = float(np.quantile(feat, 0.75))
    else:
        dead_p5 = live_p75 = 0.0
    skipped = r.start_s is None
    return {
        "athlete_id": ride["athlete_id"],
        "year": int(ride["year"]),
        "ride_idx": int(ride["ride_idx"]),
        "pass1_start_s": int(dr.crop_start),
        "pass1_end_s": int(dr.crop_end),
        "pass1_duration_capped": bool(dr.duration_capped),
        "pass1_status": "ok",
        "active_start_s": None if skipped else float(r.start_s),
        "active_end_s": None if skipped else float(r.end_s),
        "skipped": bool(skipped),
        "skip_reason": r.skip_reason if skipped else None,
        "n_live_seconds": int(r.n_live_seconds),
        "n_dead_seconds": int(r.n_dead_seconds),
        "n_live_runs": int(r.n_live_runs),
        "longest_live_run_s": int(r.longest_live_run_s),
        "live_runs": [[int(a), int(b)] for a, b in r.live_run_bounds],
        "feature_dead_p5": dead_p5,
        "feature_live_p75": live_p75,
        "config_tag": CONFIG_TAG,
    }


def load_mmp_ref(season: pl.DataFrame) -> dict[tuple[str, int], float]:
    """(athlete_id, year) -> the athlete-year's 1200 s season MMP, the sprint rescue's reference.
    A present but non-finite reference stops the build."""
    import math

    out: dict[tuple[str, int], float] = {}
    bad: list[tuple[str, int, float]] = []
    ref_idx = PRODUCTION_CONFIG.mmp_ref_idx
    for r in season.select(["athlete_id", "year", "mmp_9_w"]).iter_rows(named=True):
        mmp_w = r.get("mmp_9_w")
        if mmp_w is not None and ref_idx < len(mmp_w) and mmp_w[ref_idx] is not None:
            v = float(mmp_w[ref_idx])
            if not math.isfinite(v):
                bad.append((r["athlete_id"], int(r["year"]), v))
                continue
            out[(r["athlete_id"], int(r["year"]))] = v
    if bad:
        raise SystemExit(
            f"[step_20d] HALT (B-5): {len(bad)} AY(s) carry a non-finite MMP_1200 reference "
            f"(mmp_9_w[{ref_idx}]); the sprint rescue would compare against NaN/inf. AYs: {bad[:10]}"
        )
    return out


def _annotate_athlete(task) -> pl.DataFrame:
    """One athlete's rides annotated, in a worker process."""
    from gcclean.build.substrate import read_rides

    root, akeys, refs = task
    rows = []
    for (athlete_id, year, ride_idx), g in read_rides(root, akeys, ["secs", "power"]):
        ride = {"athlete_id": athlete_id, "year": int(year), "ride_idx": int(ride_idx)}
        rows.append(
            annotate_one(ride, g["secs"].to_numpy(), g["power"].to_numpy(), refs.get(int(year)))
        )
    return pl.DataFrame(rows, schema=OUT_SCHEMA)


def hmm_annotate(out, ay_tk, ledger, season):
    """Step 20d. Writes hmm_annotations_surviving: one row per ride that survives screening,
    sorted by ride key. A ride whose decode raises stops the build."""
    from gcclean.build.pool import map_athletes
    from gcclean.build.substrate import live_ride_keys
    from gcclean.common import halt

    key = ["athlete_id", "year", "ride_idx"]
    refs = load_mmp_ref(season)
    cohort = live_ride_keys(out, ay_tk, ledger).select(key).unique().sort(key)
    # Without a reference the sprint rescue is skipped and the window differs with no marker.
    ays = set(zip(cohort["athlete_id"].to_list(), cohort["year"].to_list()))
    refless = sorted(a for a in ays if a not in refs)
    if refless:
        halt(f"step 20d: {len(refless)} surviving athlete-years have no 1200 s MMP reference")
    tasks = [
        (
            out / "gcworking",
            akeys,
            {y: v for (a, y), v in refs.items() if a == akeys["athlete_id"][0]},
        )
        for akeys in cohort.partition_by("athlete_id", maintain_order=True)
    ]
    annotated = pl.concat(map_athletes(_annotate_athlete, tasks, "step 20d")).sort(key)
    if annotated.height != cohort.height:
        halt("step 20d: the annotations do not cover every surviving ride once")
    annotated.write_parquet(out / "hmm_annotations_surviving.parquet")
    print(
        f"step 20d: HMM for {annotated.height} rides; "
        f"{annotated.filter(pl.col('skipped')).height} skipped"
    )
    return annotated
