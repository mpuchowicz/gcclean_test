"""The build, in data order. Each step reads what the one before it produced and writes the
files a later step or a later stage reads. `start` (`--from`) resumes at a later step, reading
the earlier steps' files from `out`."""

from __future__ import annotations

from pathlib import Path

import polars as pl

from gcclean.build.deposit import build_deliverable
from gcclean.build import (
    artifact_thresholds,
    ay_cuts,
    dispositions,
    hmm_annotate,
    inventory,
    materialize_cuts,
    mean_floor_gate,
    metadata,
    mmp_audit,
    plausibility,
    pool,
    post_clean_audit,
    ride_cuts,
    salvage_cuts,
    substrate,
)

# The last step to run (`--until`: "16" stops before 20d, "20f" before 20g); None runs to the end.
UNTIL = None
STARTS = ("01", "12", "thresholds", "06", "08", "13", "16", "20d", "20e", "20f", "20g")


def run_in_two_processes(gcod: Path, out: Path, workers: int | None) -> None:
    """`gcclean build` from step 01 to the end: steps 01-16 and 20d-20g each in a fresh process,
    so 20d starts with none of the memory 01-16 held. 20d reads the step-16 tables 01-16 wrote
    (tk_ay/10b_spike_recheck, excl/06b_spike_recheck), the frames 16 passes on in one process.
    `out` is the --out folder (the build writes to out/build). Each child's output goes straight
    to this process's; a child that fails stops the build with its exit code."""
    import subprocess
    import sys

    base = [sys.executable, "-m", "gcclean", "build", "--gcod", str(gcod), "--out", str(out)]
    if workers:
        base += ["--workers", str(workers)]
    for extra in (["--until", "16"], ["--from", "20d"]):
        rc = subprocess.run(base + extra).returncode
        if rc != 0:
            raise SystemExit(rc)


def run(gcod: Path, out: Path, start: str = "01") -> None:
    if start not in STARTS:
        raise SystemExit(f"--from must be one of {STARTS}")
    if UNTIL == "16" and start not in ("01", "12", "06", "08"):
        raise SystemExit(f"--until 16 needs --from 01, 12, 06 or 08, not {start}")
    out.mkdir(parents=True, exist_ok=True)
    if start in ("20e", "20f", "20g"):
        deliverable_phase(out, None, None, start=start)
        return
    if start == "20d":
        ay = pl.read_parquet(out / "tk_ay" / "10b_spike_recheck.parquet")
        ledger = pl.read_parquet(out / "excl" / "06b_spike_recheck.parquet")
        deliverable_phase(out, ay, ledger)
        return
    if start == "16":
        ay = pl.read_parquet(out / "tk_ay" / "10b_spike_recheck.parquet")
        ledger = pl.read_parquet(out / "excl" / "06b_spike_recheck.parquet")
        post_clean_audit.post_clean_audit(out, ay, ledger)
        deliverable_phase(out, ay, ledger)
        return
    if start == "13":
        ay = pl.read_parquet(out / "tk_ay" / "07_cut3_volatility.parquet")
        ledger = pl.read_parquet(out / "excl" / "04_plausibility.parquet")
        deposit = pl.read_parquet(out / "ride_mmp_9_parquet.parquet")
        ay, ledger = salvage_and_rechecks(out, ay, ledger, deposit)
        deliverable_phase(out, ay, ledger)
        return
    if start == "01":
        original_key = inventory.build_original_key(gcod)
        original_key.write_parquet(out / "original_key.parquet")
        print(f"step 01: {original_key.height} athletes")
        metadata.extract_json_metadata(gcod, original_key, out)
        ledger = ride_cuts.cut_noncycling(out)
        ledger = ride_cuts.cut_duplicates(out, ledger)
        ride_cuts.pair_rides(gcod, out, ledger)
        ay = ay_cuts.cut0_body_mass(out, ledger)
        ay, ledger = ay_cuts.cut1_ride_count(out, ay, ledger)
        # Step 10a's worker processes follow the one --workers setting (pool.WORKERS), as the
        # later per-athlete steps do; the count changes no output (results return in task order
        # and are sorted).
        disp = substrate.build_substrate(gcod, out, ay, ledger, pool.WORKERS)
        ay, ledger = dispositions.dispositions_and_recount(out, ay, ledger, disp)
    elif start == "thresholds":
        deposit = pl.read_parquet(out / "ride_mmp_9_parquet.parquet")
        artifact_thresholds.write_artifact_thresholds(out, deposit)
        return
    elif start in ("06", "08"):
        tables = (
            ("04_cut1_recount", "03_dispositions")
            if start == "06"
            else ("05_plausibility", "04_plausibility")
        )
        ay = pl.read_parquet(out / "tk_ay" / f"{tables[0]}.parquet")
        ledger = pl.read_parquet(out / "excl" / f"{tables[1]}.parquet")
        mmp = {
            "deposit": pl.read_parquet(out / "ride_mmp_9_parquet.parquet"),
            "over_cap": pl.read_parquet(out / "timestamp_span_over_cap_rides.parquet"),
        }
    else:  # 12
        ay = pl.read_parquet(out / "tk_ay" / "04_cut1_recount.parquet")
        ledger = pl.read_parquet(out / "excl" / "03_dispositions.parquet")
    if start in ("01", "12"):
        mmp = mmp_audit.mmp_audit(out, ay, ledger)
        artifact_thresholds.write_artifact_thresholds(out, mmp["deposit"])
    if start != "08":
        ay, ledger = plausibility.plausibility_and_recount(
            out, ay, ledger, mmp["deposit"], mmp["over_cap"]
        )
    ay = ay_cuts.cut2_floor(out, ay, ledger, mmp["deposit"])
    ay = ay_cuts.cut3_volatility(out, ay, ledger, mmp["deposit"])
    ay, ledger = salvage_and_rechecks(out, ay, ledger, mmp["deposit"])
    if UNTIL == "16":
        return
    deliverable_phase(out, ay, ledger)


def salvage_and_rechecks(
    out: Path, ay: pl.DataFrame, ledger: pl.DataFrame, deposit: pl.DataFrame
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Steps 13 to 16, on the athlete-years left after Cut 3."""
    ay, ledger = salvage_cuts.cut4_ceiling(out, ay, ledger, deposit)
    ay = salvage_cuts.cut3_recheck(out, ay, ledger, deposit)
    fences = salvage_cuts.cut5_fences(out, ay, ledger, deposit)
    ay, ledger = salvage_cuts.cut5_high_volatility(out, ay, ledger, deposit, fences)
    ay, ledger = salvage_cuts.spike_recheck(out, ay, ledger, deposit)
    post_clean_audit.post_clean_audit(out, ay, ledger)
    return ay, ledger


def deliverable_phase(out: Path, ay, ledger, start: str = "20d") -> None:
    """Steps 20d to 20g, on the athlete-years and rides left after screening."""
    season = pl.read_parquet(out / "season_mmp_9_postrecheck.parquet")
    if start == "20d":
        annotations = hmm_annotate.hmm_annotate(out, ay, ledger, season)
    elif start == "20e":
        annotations = pl.read_parquet(out / "hmm_annotations_surviving.parquet")
    if start in ("20f", "20g"):
        gated = pl.read_parquet(out / "hmm_annotations_gated.parquet")
    else:
        mmp_deposit = pl.read_parquet(out / "ride_mmp_9_parquet.parquet")
        gated = mean_floor_gate.mean_floor_gate(out, annotations, season, mmp_deposit)
    ay = pl.read_parquet(out / "tk_ay" / "10b_spike_recheck.parquet") if ay is None else ay
    if ledger is None:
        ledger = pl.read_parquet(out / "excl" / "06b_spike_recheck.parquet")
    if start != "20g":
        ay_final, ledger_final = materialize_cuts.materialize_cuts(out, ay, ledger, gated)
        ay_final = ay_cuts.final_recheck(
            out, ay_final, ledger_final, pl.read_parquet(out / "ride_mmp_9_parquet.parquet")
        )
        post_clean_audit.final_integrity_check(out, ay_final, ledger_final)
    if UNTIL == "20f":
        return
    build_deliverable(out, out.parent / "data")
