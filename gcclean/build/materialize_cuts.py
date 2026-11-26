"""Step 20f: the HMM skips and the floor cuts of steps 20d and 20e become ledger exclusions
(hmm_<reason> or mean_floor_gate, with the HMM and gate tags in details); Cut 1 is recounted on
the active-window durations, and the rest of the rides of an athlete-year it cuts are excluded
as ay_recut_post_hmm; the deliverable body mass is the durable step 04 mass of the final
survivors. The athlete-years whose Cut 1 survival rests on rides the floor kept only by
protection are counted, not cut."""

from __future__ import annotations

from pathlib import Path

import json
import polars as pl
from gcclean.build.config import MIN_QUALIFYING_RIDES, MIN_LONG_RIDES
from gcclean.build.cut1_recount import flag_below_threshold, recount_cut1_active_window
from gcclean.build.floor_gate import (
    FLOOR_RULE,
    FLOOR_SKIP_REASON,
    decision_violations,
    floor_gate_tag,
)


STEP_STEM = "step_20f_materialize_cuts"
# Named in the entry halts.
GATED_PATH = Path("hmm_annotations_gated.parquet")
GATE_FLAG = FLOOR_SKIP_REASON
CASCADE_FLAG = "ay_recut_post_hmm"
HMM_PREFIX = "hmm_"
LEDGER_SCHEMA = {
    "athlete_id": pl.Utf8,
    "year": pl.Int64,
    "ride_idx": pl.Int64,
    "flag": pl.Utf8,
    "excluded_at": pl.Utf8,
    "details": pl.Utf8,
}
MANIFEST_SCHEMA = {
    "athlete_id": pl.Utf8,
    "year": pl.Int64,
    "cut_number": pl.Utf8,
    "cut_name": pl.Utf8,
    "reason": pl.Utf8,
    "details": pl.Utf8,
}


def check_gated_entry(gated: pl.DataFrame) -> None:
    n_null_skip = gated["skipped"].null_count()
    kept = gated.filter(~pl.col("skipped").fill_null(True))
    n_null_win = kept.filter(
        pl.col("active_start_s").is_null() | pl.col("active_end_s").is_null()
    ).height
    n_nonfinite_win = kept.filter(
        pl.col("active_start_s").is_not_null()
        & pl.col("active_end_s").is_not_null()
        & (
            ~pl.col("active_start_s").cast(pl.Float64).is_finite()
            | ~pl.col("active_end_s").cast(pl.Float64).is_finite()
        )
    ).height
    if n_null_skip or n_null_win or n_nonfinite_win:
        raise SystemExit(
            f"[step_20f] HALT: {GATED_PATH.name} has {n_null_skip} null `skipped`, {n_null_win} non-skipped ride(s) with a null active-window bound and {n_nonfinite_win} with a non-finite (NaN/inf) bound."
        )


def _flag_for(skip_reason: str) -> str:
    return GATE_FLAG if skip_reason == FLOOR_SKIP_REASON else f"{HMM_PREFIX}{skip_reason}"


def check_floor_gate(gated: pl.DataFrame) -> None:
    v = decision_violations(gated)
    if v:
        raise SystemExit(
            f"[step_20f] HALT: {GATED_PATH.name} does not match the current floor rule (gate_tag {floor_gate_tag()}):\n  "
            + "\n  ".join(v)
        )


def floor_details(r: dict) -> str:
    if r["skip_reason"] == FLOOR_SKIP_REASON:
        return json.dumps(
            {
                "config_tag": r.get("config_tag"),
                "rule": FLOOR_RULE,
                "gate_tag": r.get("gate_tag"),
                "active_mean_wkg": r.get("active_mean_wkg"),
                "floor_mmp_protected": r.get("floor_mmp_protected"),
                "live_mean_frac_mmp1200": r.get("live_mean_frac_mmp1200"),
            }
        )
    return json.dumps({"config_tag": r.get("config_tag")})


def floor_protection_dependence(
    ledger: pl.DataFrame, final_surv: pl.DataFrame, gated: pl.DataFrame, gated_path
) -> pl.DataFrame:
    prot = gated.filter(
        ~pl.col("skipped") & pl.col("floor_kept_by_protection").fill_null(False)
    ).select(["athlete_id", "year", "ride_idx"])
    if prot.height == 0 or final_surv.height == 0:
        return final_surv.head(0).select(["athlete_id", "year"])
    excl = pl.concat([ledger.select(["athlete_id", "year", "ride_idx"]), prot]).unique()
    recount = recount_cut1_active_window(excl, final_surv, gated_path)
    return flag_below_threshold(recount).select(["athlete_id", "year"]).sort(["athlete_id", "year"])


def build_stage_a_exclusions(gated: pl.DataFrame) -> pl.DataFrame:
    skipped = gated.filter(pl.col("skipped"))
    rows = []
    for r in skipped.iter_rows(named=True):
        reason = r["skip_reason"]
        if reason is None:
            raise SystemExit(
                f"[step_20f] HALT: gated ride {(r['athlete_id'], r['year'], r['ride_idx'])} has skipped=True but skip_reason=None -- cannot map to a ledger flag."
            )
        rows.append(
            {
                "athlete_id": r["athlete_id"],
                "year": r["year"],
                "ride_idx": r["ride_idx"],
                "flag": _flag_for(reason),
                "excluded_at": STEP_STEM,
                "details": floor_details(r),
            }
        )
    return pl.DataFrame(rows, schema=LEDGER_SCHEMA)


def rebuild_ledger(existing: pl.DataFrame, stage_a_rows: pl.DataFrame) -> pl.DataFrame:
    cleaned = existing.filter(
        ~(
            pl.col("flag").str.starts_with(HMM_PREFIX)
            | pl.col("flag").is_in([GATE_FLAG, CASCADE_FLAG])
        )
    )
    if stage_a_rows.height == 0:
        return cleaned
    return pl.concat([cleaned, stage_a_rows], how="vertical_relaxed")


def build_cascade_manifest(cascade: pl.DataFrame) -> pl.DataFrame:
    rows = []
    for r in cascade.iter_rows(named=True):
        parts = []
        if r["n_qualifying_rides"] < MIN_QUALIFYING_RIDES:
            parts.append(f"qualifying_rides={r['n_qualifying_rides']}<{MIN_QUALIFYING_RIDES}")
        if r["n_long_rides"] < MIN_LONG_RIDES:
            parts.append(f"long_rides={r['n_long_rides']}<{MIN_LONG_RIDES}")
        rows.append(
            {
                "athlete_id": r["athlete_id"],
                "year": r["year"],
                "cut_number": "1",
                "cut_name": "ride_count_recount",
                "reason": "insufficient_rides_after_hmm_active_window",
                "details": "; ".join(parts),
            }
        )
    return (
        pl.DataFrame(rows, schema=MANIFEST_SCHEMA) if rows else pl.DataFrame(schema=MANIFEST_SCHEMA)
    )


def append_cascade_rides_to_ledger(
    ledger: pl.DataFrame, cascade_keys: pl.DataFrame, metrics: pl.DataFrame
) -> tuple[pl.DataFrame, int]:
    if cascade_keys.height == 0:
        return (ledger, 0)
    candidate = metrics.select(["athlete_id", "year", "ride_idx"]).join(
        cascade_keys, on=["athlete_id", "year"], how="inner"
    )
    excluded_keys = ledger.select(["athlete_id", "year", "ride_idx"]).unique()
    new_rides = candidate.join(excluded_keys, on=["athlete_id", "year", "ride_idx"], how="anti")
    if new_rides.height == 0:
        return (ledger, 0)
    details = json.dumps({"reason": "ay_cut_by_step_20f_cascade"})
    new_rows = new_rides.with_columns(
        [
            pl.lit(CASCADE_FLAG).alias("flag"),
            pl.lit(STEP_STEM).alias("excluded_at"),
            pl.lit(details).alias("details"),
        ]
    ).select(list(LEDGER_SCHEMA.keys()))
    return (pl.concat([ledger, new_rows], how="vertical_relaxed"), new_rides.height)


def materialize_cuts(out: Path, ay_tk: pl.DataFrame, ledger_in: pl.DataFrame, gated: pl.DataFrame):
    """Step 20f. Writes excl/07_hmm_active, manifest_phase3_hmm, tk_ay/11_hmm_active,
    ay_median_weights_step20f and step_20f_summary.json. Returns the athlete-year table and the
    ledger."""
    from gcclean.build.ay_cuts import _surviving, _write_json, apply_ay_cut
    from gcclean.build.config import MAX_WEIGHT_KG, MIN_WEIGHT_KG
    from gcclean.common import halt

    key, ay_key = ["athlete_id", "year", "ride_idx"], ["athlete_id", "year"]
    gated_path = out / GATED_PATH
    check_gated_entry(gated)
    check_floor_gate(gated)
    surviving_ay = _surviving(ay_tk)
    metrics = pl.read_parquet(out / "ride_json_metrics.parquet")
    stage_a_rows = build_stage_a_exclusions(gated)
    ledger = rebuild_ledger(ledger_in, stage_a_rows)
    recount = recount_cut1_active_window(ledger.select(key).unique(), surviving_ay, gated_path)
    cascade = flag_below_threshold(recount)
    manifest = build_cascade_manifest(cascade).sort(ay_key)
    cascade_keys = cascade.select(ay_key)
    ledger, n_cascade_rides = append_cascade_rides_to_ledger(ledger, cascade_keys, metrics)
    ledger = ledger.sort(key)
    surviving_post = surviving_ay.join(cascade_keys, on=ay_key, how="anti")
    from gcclean.build.cut0_body_mass import load_body_mass

    durable = load_body_mass(out)
    body_mass = surviving_post.join(durable, on=ay_key, how="left").sort(ay_key)
    ledger.write_parquet(out / "excl" / "07_hmm_active.parquet")
    manifest.write_parquet(out / "manifest_phase3_hmm.parquet")
    ay, entries = apply_ay_cut(ay_tk, manifest)
    ay.write_parquet(out / "tk_ay" / "11_hmm_active.parquet")
    _write_json(entries, out / "cut_log" / "20f.json")
    final_surv = _surviving(ay)
    # The deliverable W/kg divides by this mass.
    ok = body_mass.filter(pl.col("median_body_mass_kg").is_between(MIN_WEIGHT_KG, MAX_WEIGHT_KG))
    if final_surv.join(ok.select(ay_key), on=ay_key, how="anti").height:
        halt("step 20f: a surviving athlete-year has no body mass in the Cut 0 envelope")
    body_mass.write_parquet(out / "ay_median_weights_step20f.parquet")
    dep = floor_protection_dependence(ledger, final_surv, gated, gated_path)
    summary = {
        "step": STEP_STEM,
        "gated_rows": gated.height,
        "gated_skipped": int(gated["skipped"].sum()),
        "stage_a_exclusions": stage_a_rows.height,
        "stage_a_by_flag": {
            row["flag"]: int(row["n"])
            for row in stage_a_rows.group_by("flag").agg(pl.len().alias("n")).iter_rows(named=True)
        },
        "ays_cut_cascade": cascade.height,
        "cascade_rides_added": n_cascade_rides,
        "ledger_pre": ledger_in.height,
        "ledger_post": ledger.height,
        "surviving_ays_pre": surviving_ay.height,
        "surviving_ays_post": surviving_post.height,
        "body_mass_rows": body_mass.height,
        "surviving_ays_final": final_surv.height,
        "floor_rule": FLOOR_RULE,
        "floor_gate_tag": floor_gate_tag(),
        "n_floor_kept_by_protection_surviving": int(
            gated.filter(~pl.col("skipped") & pl.col("floor_kept_by_protection").fill_null(False))
            .join(final_surv, on=ay_key, how="semi")
            .height
        ),
        "n_ays_cut1_depends_on_floor_protection": dep.height,
        "ays_cut1_depends_on_floor_protection": [[a, int(y)] for a, y in dep.iter_rows()],
    }
    _write_json(summary, out / "step_20f_summary.json")
    print(
        f"step 20f: {stage_a_rows.height} HMM and floor exclusions; Cut 1 recount cut "
        f"{manifest.height} athlete-years ({n_cascade_rides} rides); {final_surv.height} remain"
    )
    return ay, ledger
