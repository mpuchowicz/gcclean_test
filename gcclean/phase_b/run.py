"""Phase B in data order, in three parts that each run in their own process at the thread counts
the published outputs were made with (gcclean/__main__.py): `fit` (steps 07, 08, 09, 10, 13),
`rides` (15a, 15b) and `cumulative` (15c). Reads `<out>/phase_a`, the deposit (`<out>/data`) and
the build's activity map (`<out>/build`); writes `<out>/phase_b`."""

from __future__ import annotations

import shutil
import time
from pathlib import Path

import polars as pl

from gcclean.common import halt
from gcclean.phase_a.deposit_read import Partitions, with_activity_id
from gcclean.phase_b import (
    step_07,
    step_08,
    step_09,
    step_10,
    step_13,
    step_15a,
    step_15b,
    step_15c,
)
from gcclean.phase_b.driver import PerAthlete, run_step

# Each input a step reads, by its name in the step's READS: (folder under <out>, file).
SOURCES = {
    "per_athlete_28anchor": ("phase_a", "per_athlete_mmp_wkg_28anchor.parquet"),
    "grid": ("phase_a", "mmp_grid_canonical.parquet"),
    "mean_body_mass": ("phase_a", "per_athlete_mean_body_mass.parquet"),
    "cohort_ays": ("phase_a", "characterization_cohort_ays.parquet"),
    "athlete_meta": ("data", "athletes/athletes.parquet"),
    "manifest": ("data", "manifest/manifest.parquet"),
    "fpc_scores": ("phase_b", "fpc_scores_per_athlete.parquet"),
    "fpca_basis": ("phase_b", "fpca_basis.parquet"),
    "fpca_variance": ("phase_b", "fpca_variance_explained.parquet"),
    "ompd_params": ("phase_b", "per_athlete_ompd_params.parquet"),
    "per_athlete_modelled_curve": ("phase_b", "per_athlete_modelled_curve.parquet"),
    "per_ride_metrics": ("phase_b", "per_ride_metrics.parquet"),
}
# Per-ride outputs: written with activity_id in place of ride_idx (the deposit key).
PER_RIDE = {"per_ride_metrics"}
# Batched steps and their batch sizes (results depend only on each athlete's rows; batches run
# one after another).
BATCH_SIZE = {"step_15a": 1, "step_15c": 4}

PARTS = {
    "fit": (step_07, step_08, step_09, step_10, step_13),
    "rides": (step_15a, step_15b),
    "cumulative": (step_15c,),
}


def run(out: Path, part: str) -> None:
    dest = out / "phase_b"
    if part == "fit":
        # The folder may hold the rides and cumulative parts' files when only fit reruns; fit
        # overwrites its own files and leaves the others in place.
        dest.mkdir(parents=True, exist_ok=True)
    elif not dest.is_dir():
        halt(f"{dest} does not exist: phase B {part} runs after phase B fit")
    parts = None

    def partitions() -> Partitions:
        nonlocal parts
        if parts is None:
            parts = Partitions(out / "data", out / "build")
        return parts

    def source(step, name: str):
        if name == "partitions":
            return PerAthlete(partitions(), step.READS["partitions"])
        folder, file = SOURCES[name]
        if name not in PER_RIDE:
            return pl.scan_parquet(out / folder / file)
        # Back to ride_idx, the key the step code reads, in a file written with sink_parquet:
        # the reading step's sums run over its row groups, so the write method is fixed.
        df = pl.read_parquet(out / folder / file)
        cols = df.columns
        df = df.join(partitions().activity_map(), on=["athlete_id", "year", "activity_id"],
                     how="left", validate="1:1", maintain_order="left")
        if df["ride_idx"].null_count():
            halt(f"{file}: an activity_id is not in the activity map")
        work = dest / "_work_inputs"
        work.mkdir(exist_ok=True)
        df.select([("ride_idx" if c == "activity_id" else c) for c in cols]).lazy()             .sink_parquet(work / file)
        return pl.scan_parquet(work / file)

    for step in PARTS[part]:
        t0 = time.time()
        name = step.__name__.rsplit(".", 1)[-1]
        inputs = {n: source(step, n) for n in step.READS}
        result = run_step(step, inputs, dest / f"_work_{name}", BATCH_SIZE.get(name))
        rows = {}
        for key, path in step.OUTPUTS.items():
            df = result[key]
            lazy = isinstance(df, pl.LazyFrame)
            if key in PER_RIDE:
                df = with_activity_id(df.collect() if lazy else df, partitions().activity_map())
                df = df.lazy() if lazy else df
            # A lazy output is sunk and a frame written: a later step's sums run over the file's
            # row groups, so the write method is fixed.
            if lazy:
                df.sink_parquet(dest / Path(path).name)
                rows[key] = df.select(pl.len()).collect().item()
            else:
                df.write_parquet(dest / Path(path).name)
                rows[key] = df.height
        print(f"phase B {name}: " + ", ".join(f"{k} {n} rows" for k, n in rows.items())
              + f" [{time.time() - t0:.0f} s]", flush=True)
        # The step's batch part files are scratch: remove them once its outputs are written, so
        # phase B leaves only its declared outputs.
        shutil.rmtree(dest / f"_work_{name}", ignore_errors=True)
    shutil.rmtree(dest / "_work_inputs", ignore_errors=True)
