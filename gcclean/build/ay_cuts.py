"""Athlete-year cuts and the steps that make them: Cut 0 (body mass, step 04) and Cut 1 (ride
count, step 05). A cut marks the athlete-year `cut` in the athlete-year table with the cut's
number and reason; an athlete-year already cut keeps its first cut."""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl

from gcclean.build import cut0_body_mass as cut0, cut1_ride_count as cut1
from gcclean.build.cut1_recount import mmp_point_counts
from gcclean.common import halt

AY_KEY = ["athlete_id", "year"]
RIDE_KEY = ["athlete_id", "year", "ride_idx"]


def apply_ay_cut(ay_tk: pl.DataFrame, manifest: pl.DataFrame) -> tuple[pl.DataFrame, list[dict]]:
    """Mark every athlete-year in `manifest` cut. Returns the updated table and the cut-log
    entries (one per athlete-year this cut newly removed)."""
    if manifest.select(AY_KEY).is_duplicated().any():
        halt("a cut manifest names an athlete-year more than once")
    if manifest.join(ay_tk, on=AY_KEY, how="anti").height:
        halt("a cut manifest names an athlete-year that is not in the athlete-year table")
    cut_ay_set = set(zip(manifest["athlete_id"].to_list(), manifest["year"].to_list()))
    pre_cut = ay_tk.filter(pl.col("status") == "cut")
    pre_cut = set(zip(pre_cut["athlete_id"].to_list(), pre_cut["year"].to_list()))
    ay_updated = ay_tk.with_columns((pl.col("status") == "cut").alias("_was_cut")).with_columns(
        [
            pl.when(
                pl.struct(["athlete_id", "year"]).map_elements(
                    lambda r: (r["athlete_id"], r["year"]) in cut_ay_set, return_dtype=pl.Boolean
                )
            )
            .then(pl.lit("cut"))
            .otherwise(pl.col("status"))
            .alias("status")
        ]
    )
    manifest_slim = manifest.select(
        [
            "athlete_id",
            "year",
            pl.col("cut_number").alias("cut_at"),
            pl.col("reason").alias("cut_reason"),
        ]
    )
    ay_updated = ay_updated.join(manifest_slim, on=["athlete_id", "year"], how="left")
    ay_updated = ay_updated.with_columns(
        [
            pl.when(pl.col("cut_at_right").is_not_null() & ~pl.col("_was_cut"))
            .then(pl.col("cut_at_right"))
            .otherwise(pl.col("cut_at"))
            .alias("cut_at"),
            pl.when(pl.col("cut_reason_right").is_not_null() & ~pl.col("_was_cut"))
            .then(pl.col("cut_reason_right"))
            .otherwise(pl.col("cut_reason"))
            .alias("cut_reason"),
        ]
    ).drop(["cut_at_right", "cut_reason_right", "_was_cut"])
    entries = [
        {
            "athlete_id": r["athlete_id"],
            "year": int(r["year"]),
            "cut_number": r["cut_number"],
            "reason": r["reason"],
        }
        for r in manifest.iter_rows(named=True)
        if (r["athlete_id"], r["year"]) not in pre_cut
    ]
    return ay_updated.sort(AY_KEY), entries


def _write_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True), "utf-8")


def _surviving(ay: pl.DataFrame) -> pl.DataFrame:
    return ay.filter(pl.col("status") == "surviving").select(AY_KEY)


def cut0_body_mass(out: Path, ledger: pl.DataFrame) -> pl.DataFrame:
    """Step 04. Writes tk_ay/02_cut0_bodymass, manifest_cut0_body_mass, ay_median_weights. The
    median body mass is taken over the rides still in the data here (not in `ledger`, the
    exclusions after the non-cycling and duplicate removals) and frozen for every later use."""
    metrics = pl.read_parquet(out / "ride_json_metrics.parquet").join(
        ledger.select(RIDE_KEY).unique(), on=RIDE_KEY, how="anti"
    )
    ay_entry = pl.read_parquet(out / "tk_ay" / "01_extracted.parquet")
    entry_surviving = _surviving(ay_entry)
    if entry_surviving.height == 0:
        halt("Cut 0: no surviving athlete-years at entry")
    median_weights = cut0.compute_median_weights(metrics, entry_surviving)
    # Manifest rows follow the athlete-year order; sorted for a fixed order.
    manifest = cut0.build_manifest(median_weights).sort(AY_KEY)
    manifest.write_parquet(out / "manifest_cut0_body_mass.parquet")
    ay, entries = apply_ay_cut(ay_entry, manifest)
    ay.write_parquet(out / "tk_ay" / "02_cut0_bodymass.parquet")
    _write_json(entries, out / "cut_log" / "04.json")
    surviving_post = _surviving(ay)
    if surviving_post.height == 0:
        halt("Cut 0 cut every athlete-year")
    durable = cut0.build_durable_artifact(median_weights, surviving_post).sort(AY_KEY)
    durable.write_parquet(out / "ay_median_weights.parquet")
    print(f"step 04: Cut 0 removed {manifest.height} athlete-years; {surviving_post.height} remain")
    return ay


def cut1_ride_count(
    out: Path, ay_tk: pl.DataFrame, ledger: pl.DataFrame
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Step 05. Writes excl/02_durationshort, cut1_powered_no_duration, manifest_cut1_ride_count
    and tk_ay/03_cut1_ridecount. Returns the athlete-year table and the ledger."""
    metrics = pl.read_parquet(out / "ride_json_metrics.parquet")
    mmp = mmp_point_counts(out / "ride_json_power_mmp.parquet")
    if ledger["excluded_at"].null_count():
        halt("the excluded-rides ledger has rows with a null excluded_at")
    surviving = ay_tk.filter(pl.col("status") == "surviving")
    entry_surviving = surviving.select(AY_KEY)
    if entry_surviving.height == 0:
        halt("Cut 1: no surviving athlete-years at entry")
    cut1.powered_no_duration_rides(metrics, mmp, entry_surviving, ledger).write_parquet(
        out / "cut1_powered_no_duration.parquet"
    )
    ride_counts = cut1.compute_ride_counts(metrics, mmp, surviving, ledger)
    manifest = cut1.build_manifest(ride_counts).sort(AY_KEY)
    manifest.write_parquet(out / "manifest_cut1_ride_count.parquet")
    entry_other = ledger.filter(pl.col("excluded_at") != cut1.STEP_LABEL).select(RIDE_KEY).unique()
    flagged = cut1.identify_duration_too_short(metrics, entry_surviving, entry_other)
    ledger = pl.concat(
        [ledger.filter(pl.col("excluded_at") != cut1.STEP_LABEL), flagged.select(ledger.columns)],
        how="vertical",
    ).sort(RIDE_KEY)
    ledger.write_parquet(out / "excl" / "02_durationshort.parquet")
    ay, entries = apply_ay_cut(cut1.write_n_qualifying(ay_tk, ride_counts), manifest)
    ay.write_parquet(out / "tk_ay" / "03_cut1_ridecount.parquet")
    _write_json(entries, out / "cut_log" / "05.json")
    n_left = ay.filter(pl.col("status") == "surviving").height
    if n_left == 0:
        halt("Cut 1 cut every athlete-year")
    print(
        f"step 05: {flagged.height} rides under {cut1.MIN_WORKOUT_TIME_S} s excluded; Cut 1 "
        f"removed {manifest.height} athlete-years; {n_left} remain"
    )
    return ay, ledger


def cut2_floor(
    out: Path, ay_tk: pl.DataFrame, ledger: pl.DataFrame, deposit: pl.DataFrame
) -> pl.DataFrame:
    """Step 08. Writes season_mmp_9_cut2_entry (the season MMP Cut 2 tests), manifest_cut2_floor,
    cut2_floor_values (the fences applied) and tk_ay/06_cut2_floor.
    The season MMP is taken over the live rides at this step: rides excluded by the ledger,
    including those removed at step 06 (plausibility), do not set an athlete-year's best."""
    from gcclean.build import cut2_floor as cut2
    from gcclean.build.config import MAX_WEIGHT_KG, MIN_WEIGHT_KG
    from gcclean.build.season_mmp import recompute_season_mmp_9

    meta = pl.read_parquet(out / "athlete_json_metadata.parquet").select(["athlete_id", "gender"])
    surviving = _surviving(ay_tk)
    body_mass = cut0.load_body_mass(out)
    season = recompute_season_mmp_9(
        deposit.select(RIDE_KEY + ["mmp_9_w"]),
        ledger.select(RIDE_KEY).unique(),
        surviving,
        body_mass,
        min_body_mass_kg=float(MIN_WEIGHT_KG),
        max_body_mass_kg=float(MAX_WEIGHT_KG),
    ).sort(AY_KEY)
    if season.height != surviving.height:
        halt(f"Cut 2: season MMP for {season.height} of {surviving.height} athlete-years")
    if season.filter(pl.col("body_mass_status") != "plausible").height:
        halt("Cut 2: an athlete-year entering Cut 2 has no plausible body mass")
    season.write_parquet(out / "season_mmp_9_cut2_entry.parquet")
    season_g = season.join(surviving, on=AY_KEY, how="inner").join(
        meta, on="athlete_id", how="left"
    )
    # The fences are by sex: an athlete-year of any other sex stops the build, as at Cut 4,
    # rather than being tested against one sex's fence.
    if season_g.filter(pl.col("gender").is_null() | ~pl.col("gender").is_in(["M", "F"])).height:
        halt("Cut 2: an athlete-year entering Cut 2 has no M or F sex")
    # A null season value at a screening duration would be failed as below the floor.
    has_null = (
        pl.col("mmp_9_w").list.eval(pl.element().is_null()).list.any()
        | pl.col("mmp_9_wkg").list.eval(pl.element().is_null()).list.any()
    )
    if season_g.filter(has_null).height:
        halt("Cut 2: an athlete-year entering Cut 2 has a null season MMP at a screening duration")
    floor_df = cut2.compute_floor_values(season_g)
    violations = cut2.check_fence_completeness(floor_df)
    if violations:
        halt(f"Cut 2: incomplete fence table: {violations}")
    per_ay = cut2.apply_fences(season_g, floor_df)
    manifest = cut2.build_manifest(per_ay.filter(pl.col("fail_reasons").list.len() > 0))
    manifest = manifest.sort(AY_KEY)
    manifest.write_parquet(out / "manifest_cut2_floor.parquet")
    floor_df.write_parquet(out / "cut2_floor_values.parquet")
    ay, entries = apply_ay_cut(ay_tk, manifest)
    ay.write_parquet(out / "tk_ay" / "06_cut2_floor.parquet")
    _write_json(entries, out / "cut_log" / "08.json")
    print(f"step 08: Cut 2 removed {manifest.height} athlete-years; {_surviving(ay).height} remain")
    return ay


def cut3_volatility(
    out: Path, ay_tk: pl.DataFrame, ledger: pl.DataFrame, deposit: pl.DataFrame
) -> pl.DataFrame:
    """Step 09. Writes manifest_cut3_volatility, loo_influence and tk_ay/07_cut3_volatility.
    The influence is computed on the live rides of each surviving athlete-year."""
    from gcclean.build import cut3_volatility as cut3
    from gcclean.build.loo_volatility import compute_loo_influence

    excluded = ledger.select(RIDE_KEY).unique()
    ride_live = deposit.join(_surviving(ay_tk), on=AY_KEY, how="inner").join(
        excluded, on=RIDE_KEY, how="anti"
    )
    influence = compute_loo_influence(ride_live).sort(AY_KEY)
    manifest = cut3.build_manifest(cut3.flag_low_volatility(influence)).sort(AY_KEY)
    manifest.write_parquet(out / "manifest_cut3_volatility.parquet")
    influence.write_parquet(out / "loo_influence.parquet")
    ay, entries = apply_ay_cut(ay_tk, manifest)
    ay.write_parquet(out / "tk_ay" / "07_cut3_volatility.parquet")
    _write_json(entries, out / "cut_log" / "09.json")
    print(
        f"step 09: LOO influence for {influence.height} athlete-years over {ride_live.height} "
        f"rides; Cut 3 removed {manifest.height} athlete-years; {_surviving(ay).height} remain"
    )
    return ay


FINAL_RECHECK_REASONS = {
    "2": "below_mad_floor_final_rides",
    "3": "low_volatility_final_rides",
    "5": "high_volatility_final_rides",
}


def final_recheck(
    out: Path, ay_tk: pl.DataFrame, ledger: pl.DataFrame, deposit: pl.DataFrame
) -> pl.DataFrame:
    """Step 20f2, Cuts 2, 3 and 5 re-applied to the final rides. Each surviving athlete-year is tested on its live rides after 20f (the
    rides the deposit ships), with the thresholds fixed where the cuts first set them:
      - Cut 2: the step-08 fences (cut2_floor_values), below on both axes at any duration;
      - Cut 3: max leave-one-out influence below LOO_VOLATILITY_THRESHOLD_PCT;
      - Cut 5: leave-one-out influence above the cut5_thresholds.json fence at any duration.
    A failing athlete-year is cut whole (no ride salvage here), under the first of Cuts 2, 3, 5 it
    fails. Repeated until a pass cuts nothing. Writes season_mmp_9_final_recheck,
    loo_influence_final_recheck, manifest_final_recheck, tk_ay/12_final_recheck and
    cut_log/20f2.json."""
    from gcclean.build import cut2_floor as cut2
    from gcclean.build.config import (
        LOO_VOLATILITY_THRESHOLD_PCT,
        MAX_WEIGHT_KG,
        MIN_WEIGHT_KG,
        SCREENING_DURATIONS_S,
    )
    from gcclean.build.loo_volatility import compute_loo_influence
    from gcclean.build.season_mmp import recompute_season_mmp_9

    floor_df = pl.read_parquet(out / "cut2_floor_values.parquet")
    fences5 = json.loads((out / "cut5_thresholds.json").read_text(encoding="utf-8"))["thresholds_9"]
    if len(fences5) != len(SCREENING_DURATIONS_S) or any(f is None for f in fences5):
        halt("final recheck: cut5_thresholds.json does not hold a fence at every duration")
    meta = pl.read_parquet(out / "athlete_json_metadata.parquet").select(["athlete_id", "gender"])
    body_mass = cut0.load_body_mass(out)
    excluded = ledger.select(RIDE_KEY).unique()
    rides = deposit.select(RIDE_KEY + ["mmp_9_w"])
    schema = {"athlete_id": pl.Utf8, "year": pl.Int64, "cut_number": pl.Utf8,
              "cut_name": pl.Utf8, "reason": pl.Utf8, "details": pl.Utf8}
    ay, manifests, entries = ay_tk, [], []
    for n_pass in range(1, 11):
        surviving = _surviving(ay)
        live = rides.join(surviving, on=AY_KEY, how="inner").join(excluded, on=RIDE_KEY, how="anti")
        season = recompute_season_mmp_9(
            rides, excluded, surviving, body_mass,
            min_body_mass_kg=float(MIN_WEIGHT_KG), max_body_mass_kg=float(MAX_WEIGHT_KG),
        ).sort(AY_KEY)
        if season.height != surviving.height:
            halt(f"final recheck: season MMP for {season.height} of {surviving.height} athlete-years")
        season_g = season.join(meta, on="athlete_id", how="left")
        if season_g.filter(pl.col("gender").is_null() | ~pl.col("gender").is_in(["M", "F"])).height:
            halt("final recheck: a surviving athlete-year has no M or F sex")
        fail2 = cut2.apply_fences(season_g, floor_df).filter(pl.col("fail_reasons").list.len() > 0)
        infl = compute_loo_influence(live).sort(AY_KEY)
        fail3 = infl.filter(pl.col("max_influence").is_not_null()
                            & (pl.col("max_influence") < LOO_VOLATILITY_THRESHOLD_PCT))
        over5 = pl.any_horizontal([
            (pl.col("influence_9").list.get(i) > fences5[i]).fill_null(False)
            for i in range(len(SCREENING_DURATIONS_S))
        ])
        fail5 = infl.filter(over5)
        rows, seen = [], set()
        for number, name, frame, detail in (
            ("2", "floor", fail2, lambda r: f"failed_at={','.join(r['fail_reasons'])}"),
            ("3", "volatility", fail3, lambda r: f"max_influence={r['max_influence']:.3f}%"),
            ("5", "high_volatility", fail5, lambda r: "influence_9=" + ",".join(
                "" if v is None else f"{v:.2f}" for v in r["influence_9"])),
        ):
            for r in frame.iter_rows(named=True):
                key = (r["athlete_id"], r["year"])
                if key in seen:
                    continue
                seen.add(key)
                rows.append({"athlete_id": r["athlete_id"], "year": r["year"],
                             "cut_number": number, "cut_name": name,
                             "reason": FINAL_RECHECK_REASONS[number], "details": detail(r)})
        m = pl.DataFrame(rows, schema=schema).sort(AY_KEY)
        if m.height == 0:
            break
        ay, e = apply_ay_cut(ay, m)
        manifests.append(m.with_columns(pl.lit(n_pass).alias("pass")))
        entries += e
    else:
        halt("final recheck: no fixed point after 10 passes")
    manifest = (pl.concat(manifests) if manifests
                else pl.DataFrame(schema={**schema, "pass": pl.Int32})).sort(AY_KEY)
    season.write_parquet(out / "season_mmp_9_final_recheck.parquet")
    infl.write_parquet(out / "loo_influence_final_recheck.parquet")
    manifest.write_parquet(out / "manifest_final_recheck.parquet")
    ay.write_parquet(out / "tk_ay" / "12_final_recheck.parquet")
    _write_json(entries, out / "cut_log" / "20f2.json")
    by_cut = dict(manifest.group_by("cut_number").len().iter_rows()) if manifest.height else {}
    print(f"step 20f2: final recheck removed {manifest.height} athlete-years "
          f"(Cut 2 {by_cut.get('2', 0)}, Cut 3 {by_cut.get('3', 0)}, Cut 5 {by_cut.get('5', 0)}) "
          f"in {len(manifests)} cutting pass(es); {_surviving(ay).height} remain")
    return ay
