"""Steps 13 to 15b: Cut 4 (ceiling, with ride salvage), the Cut 3 recheck, the Cut 5 fences,
Cut 5 (high volatility, with ride salvage) and the artifact recheck after the salvage cuts.
Each step reads the athlete-year table and the excluded-rides ledger the step before it left."""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl

from gcclean.build.ay_cuts import AY_KEY, RIDE_KEY, _surviving, _write_json, apply_ay_cut
from gcclean.build.config import (
    LOO_VOLATILITY_THRESHOLD_PCT,
    MAX_WEIGHT_KG,
    MIN_WEIGHT_KG,
    SCREENING_DURATIONS_S,
)
from gcclean.build.cut1_recount import flag_below_threshold, recount_cut1
from gcclean.build.loo_volatility import compute_loo_influence
from gcclean.build.season_mmp import recompute_season_mmp_9
from gcclean.common import halt


def _body_mass(out: Path) -> pl.DataFrame:
    from gcclean.build.cut0_body_mass import load_body_mass

    return load_body_mass(out)


def _recount(out: Path, ledger: pl.DataFrame, surviving: pl.DataFrame) -> pl.DataFrame:
    return recount_cut1(
        ledger.select(RIDE_KEY).unique(),
        surviving,
        out / "ride_json_metrics.parquet",
        out / "ride_json_power_mmp.parquet",
    )


def _live_rides(deposit: pl.DataFrame, surviving: pl.DataFrame, ledger: pl.DataFrame):
    return deposit.join(surviving, on=AY_KEY, how="inner").join(
        ledger.select(RIDE_KEY).unique(), on=RIDE_KEY, how="anti"
    )


def _apply(out: Path, ay_tk, manifest, manifest_name: str, ay_name: str, log_name: str):
    manifest = manifest.sort(AY_KEY)
    manifest.write_parquet(out / f"{manifest_name}.parquet")
    ay, entries = apply_ay_cut(ay_tk, manifest)
    ay.write_parquet(out / "tk_ay" / f"{ay_name}.parquet")
    _write_json(entries, out / "cut_log" / f"{log_name}.json")
    return ay, manifest


def cut4_ceiling(out: Path, ay_tk: pl.DataFrame, ledger: pl.DataFrame, deposit: pl.DataFrame):
    """Step 13. Writes excl/05_ceiling, season_json_mmp_9_step13, ceiling_audit_report,
    manifest_cut4_ceiling and tk_ay/08_cut4_ceiling."""
    from gcclean.build import cut4_ceiling as c4

    surviving = _surviving(ay_tk)
    meta = pl.read_parquet(out / "athlete_json_metadata.parquet").select(["athlete_id", "gender"])
    # The ceiling has a male and a female table; an athlete-year of any other sex stops the
    # build rather than being tested against the male table.
    sex = surviving.join(meta, on="athlete_id", how="left")
    if sex.filter(pl.col("gender").is_null() | ~pl.col("gender").is_in(["M", "F"])).height:
        halt("Cut 4: a surviving athlete-year has no M or F sex")
    body_mass = _body_mass(out)
    initial = recompute_season_mmp_9(deposit, ledger, surviving, body_mass)
    # A null season value at a screening duration would skip the ceiling test there.
    has_null = (
        pl.col("mmp_9_w").list.eval(pl.element().is_null()).list.any()
        | pl.col("mmp_9_wkg").list.eval(pl.element().is_null()).list.any()
    )
    if initial.filter(has_null).height:
        halt("Cut 4: a surviving athlete-year has a null season MMP at a screening duration")
    audit0 = c4._initial_audit(initial, meta)
    salvage, new_exclusions = c4.run_salvage(audit0, deposit, ledger)
    ledger = c4.append_exclusions_to_ledger(ledger, new_exclusions).sort(RIDE_KEY)
    final = recompute_season_mmp_9(deposit, ledger, surviving, body_mass).sort(AY_KEY)
    recount = _recount(out, ledger, surviving)
    cascade = {
        (r["athlete_id"], r["year"]) for r in flag_below_threshold(recount).iter_rows(named=True)
    }
    audit = c4.merge_audit(audit0, salvage, cascade).sort(AY_KEY)
    ledger.write_parquet(out / "excl" / "05_ceiling.parquet")
    final.write_parquet(out / "season_json_mmp_9_step13.parquet")
    audit.write_parquet(out / "ceiling_audit_report.parquet")
    ay, manifest = _apply(
        out,
        ay_tk,
        c4.build_manifest(audit, recount),
        "manifest_cut4_ceiling",
        "08_cut4_ceiling",
        "13",
    )
    # Postcondition: every athlete-year still surviving clears the ceiling on its post-salvage
    # season, with a value at every screening duration (salvage cannot empty a duration).
    post = final.join(_surviving(ay), on=AY_KEY, how="inner")
    if post.filter(has_null).height:
        halt("Cut 4: salvage left a surviving athlete-year with a null season MMP at a duration")
    if c4._initial_audit(post, meta).filter(pl.col("initial_fails_any")).height:
        halt("Cut 4: a surviving athlete-year is still over the ceiling after salvage")
    print(
        f"step 13: {audit0.filter(pl.col('initial_fails_any')).height} athlete-years over the "
        f"ceiling; {len(new_exclusions)} rides excluded; {manifest.height} athlete-years cut; "
        f"{_surviving(ay).height} remain"
    )
    return ay, ledger


def cut3_recheck(out: Path, ay_tk: pl.DataFrame, ledger: pl.DataFrame, deposit: pl.DataFrame):
    """Step 14. Writes loo_influence_step14, manifest_cut3_recheck and tk_ay/09_cut3_recheck."""
    from gcclean.build import cut3_recheck as c3r

    influence = compute_loo_influence(_live_rides(deposit, _surviving(ay_tk), ledger))
    influence = influence.sort(AY_KEY)
    influence.write_parquet(out / "loo_influence_step14.parquet")
    flagged = influence.filter(
        pl.col("max_influence").is_not_null()
        & (pl.col("max_influence") < LOO_VOLATILITY_THRESHOLD_PCT)
    )
    ay, manifest = _apply(
        out, ay_tk, c3r.build_manifest(flagged), "manifest_cut3_recheck", "09_cut3_recheck", "14"
    )
    print(
        f"step 14: Cut 3 recheck removed {manifest.height} athlete-years; "
        f"{_surviving(ay).height} remain"
    )
    return ay


def cut5_fences(out: Path, ay_tk: pl.DataFrame, ledger: pl.DataFrame, deposit: pl.DataFrame):
    """The Cut 5 fences on the cohort leaving step 14. Writes cut5_thresholds.json and returns
    the nine fences. A duration with no influence values stops the build: no fence is taken
    from outside this cohort."""
    from gcclean.build.cut5_thresholds import CUT5_MAD_K, logmad_threshold

    surviving = _surviving(ay_tk)
    infl = compute_loo_influence(_live_rides(deposit, surviving, ledger))
    per_d = [[] for _ in SCREENING_DURATIONS_S]
    for v9 in infl["influence_9"].to_list():
        if v9 is None:
            continue
        for i in range(len(SCREENING_DURATIONS_S)):
            if v9[i] is not None:
                per_d[i].append(float(v9[i]))
    derived = [round(logmad_threshold(col), 1) if col else None for col in per_d]
    missing = [SCREENING_DURATIONS_S[i] for i, t in enumerate(derived) if t is None]
    if missing:
        halt(f"Cut 5: no influence values at {missing} s, so no fence can be derived there")
    record = {
        "thresholds_9": derived,
        "durations_s": list(SCREENING_DURATIONS_S),
        "mad_k": CUT5_MAD_K,
        "n_surviving_ays": int(surviving.height),
        "n_ays_with_influence": int(infl.height),
        "derived_on": (
            "post-step_14 cohort: tk_ay/09_cut3_recheck surviving "
            "INNER ride_mmp_9 ANTI excl/05_ceiling"
        ),
        "no_data_durations_filled_from_config": [
            SCREENING_DURATIONS_S[i] for i, t in enumerate(derived) if t is None
        ],
    }
    (out / "cut5_thresholds.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(f"Cut 5 fences: {record['thresholds_9']}")
    return [float(x) for x in record["thresholds_9"]]


def cut5_high_volatility(
    out: Path, ay_tk: pl.DataFrame, ledger: pl.DataFrame, deposit: pl.DataFrame, fences: list
):
    """Step 15. Writes excl/06_highvol, loo_influence_step15, high_volatility_audit_report,
    manifest_cut5_highvol and tk_ay/10_cut5_highvol."""
    from gcclean.build import cut5_high_volatility as c5

    surviving = _surviving(ay_tk)
    audit, new_exclusions = c5.run_salvage(c5.filter_rides(deposit, surviving, ledger), fences)
    ledger = c5.append_exclusions_to_ledger(ledger, new_exclusions).sort(RIDE_KEY)
    ledger.write_parquet(out / "excl" / "06_highvol.parquet")
    post = compute_loo_influence(c5.filter_rides(deposit, surviving, ledger)).sort(AY_KEY)
    post.write_parquet(out / "loo_influence_step15.parquet")
    audit.write_parquet(out / "high_volatility_audit_report.parquet")
    recount = _recount(out, ledger, surviving)
    ay, manifest = _apply(
        out,
        ay_tk,
        c5.build_manifest(audit, recount),
        "manifest_cut5_highvol",
        "10_cut5_highvol",
        "15",
    )
    print(
        f"step 15: {len(new_exclusions)} rides excluded; Cut 5 removed {manifest.height} "
        f"athlete-years; {_surviving(ay).height} remain"
    )
    return ay, ledger


def spike_recheck(out: Path, ay_tk: pl.DataFrame, ledger: pl.DataFrame, deposit: pl.DataFrame):
    """Step 15b. Writes excl/06b_spike_recheck, manifest_spike_recheck, tk_ay/10b_spike_recheck
    and season_mmp_9_postrecheck (the season MMP the HMM and the mean-floor gate read)."""
    from gcclean.build import spike_recheck as sr

    surviving = _surviving(ay_tk)
    flagged, _ = sr.scan_artifact_recheck(deposit, surviving, ledger.select(RIDE_KEY).unique(), out)
    ledger = pl.concat(
        [ledger.filter(pl.col("excluded_at") != sr.STEP_STEM), flagged.select(ledger.columns)],
        how="vertical",
    ).sort(RIDE_KEY)
    ledger.write_parquet(out / "excl" / "06b_spike_recheck.parquet")
    recount = _recount(out, ledger, surviving)
    ay, manifest = _apply(
        out,
        ay_tk,
        sr.build_manifest(recount),
        "manifest_spike_recheck",
        "10b_spike_recheck",
        "15b",
    )
    season = recompute_season_mmp_9(
        deposit,
        ledger,
        _surviving(ay),
        _body_mass(out),
        min_body_mass_kg=float(MIN_WEIGHT_KG),
        max_body_mass_kg=float(MAX_WEIGHT_KG),
    ).sort(AY_KEY)
    season.write_parquet(out / "season_mmp_9_postrecheck.parquet")
    counts = dict(flagged.group_by("flag").len().iter_rows())
    print(
        f"step 15b: {flagged.height} rides excluded {counts}; recount cut {manifest.height} "
        f"athlete-years; {_surviving(ay).height} remain"
    )
    return ay, ledger
