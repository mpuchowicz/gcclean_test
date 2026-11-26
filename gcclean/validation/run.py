"""The three validation analyses, each in its own process at the thread counts the published
outputs were made with (gcclean/__main__.py): `cohort-flow-sex` (removal rates by sex at every
screening stage), `hmm-review` (the human review of the HMM active-window labels) and
`work-parity` (active-window work from the per-second deposit against the activities table).
Each step is run by the phase B driver (gcclean/phase_b/driver.py), with its fixed batch order
and chunk sizes. Reads `<out>/data`, `<out>/build`
and `<out>/phase_a`; writes `<out>/validation/<analysis>/`."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import polars as pl

from gcclean.common import deposit_table, halt
from gcclean.phase_a.deposit_read import Partitions, with_activity_id
from gcclean.phase_b.driver import PerAthlete, run_step
from gcclean.validation.cohort_flow_sex import step_01 as cohort_flow_sex
from gcclean.validation.hmm_review import config as hmm_config
from gcclean.validation.hmm_review import step_01 as hmm_review
from gcclean.validation.work_parity import step_01 as work_parity

HMM_INPUTS = Path(hmm_config.__file__).resolve().parent / "inputs"
# work_parity ran in batches of one athlete (its results depend only on each athlete's rows).
WORK_PARITY_BATCH = 1


def _pinned(name: str) -> pl.LazyFrame:
    """A shipped hmm_review input, read only if its bytes match the pin."""
    path = HMM_INPUTS / hmm_config.INPUT_FILES[name]
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != hmm_config.PINNED_INPUT_SHA256[name]:
        halt(f"{path} is not the pinned hmm_review input")
    if path.suffix == ".json":
        json.loads(raw.decode("utf-8"))
        return pl.DataFrame({"json": [raw.decode("utf-8")]}).lazy()
    return pl.scan_parquet(path)


def _write(dest: Path, step, result: dict, per_ride: set, amap) -> dict:
    rows = {}
    for key, path in step.OUTPUTS.items():
        df = result[key]
        lazy = isinstance(df, pl.LazyFrame)
        if key in per_ride:
            df = with_activity_id(df.collect() if lazy else df, amap())
            df = df.lazy() if lazy else df
        if lazy:
            df.sink_parquet(dest / Path(path).name)
            rows[key] = df.select(pl.len()).collect().item()
        else:
            df.write_parquet(dest / Path(path).name)
            rows[key] = df.height
    return rows


def run(out: Path, part: str) -> None:
    dest = out / "validation" / part.replace("-", "_")
    dest.mkdir(parents=True, exist_ok=False)
    t0 = time.time()
    parts = None

    def partitions() -> Partitions:
        nonlocal parts
        if parts is None:
            parts = Partitions(out / "data", out / "build")
        return parts

    def amap() -> pl.DataFrame:
        return partitions().activity_map()

    if part == "cohort-flow-sex":
        step, per_ride, batch = cohort_flow_sex, set(), None
        inputs = {
            "tk_ay": pl.scan_parquet(out / "build" / "tk_ay" / "12_final_recheck.parquet"),
            "build_sex": pl.scan_parquet(out / "build" / "athlete_json_metadata.parquet"),
            "ay_meta": pl.scan_parquet(deposit_table(out / "data", "athlete_years")),
            "athlete_meta": pl.scan_parquet(deposit_table(out / "data", "athletes")),
            "phase_a_flow": pl.scan_parquet(out / "phase_a" / "cohort_flow_table.parquet"),
        }
    elif part == "hmm-review":
        step, per_ride, batch = hmm_review, set(), None
        inputs = {name: _pinned(name) for name in hmm_review.READS}
    elif part == "work-parity":
        step, per_ride, batch = work_parity, {"ride_work_parity"}, WORK_PARITY_BATCH
        # The activities table back to ride_idx, the key the step code reads.
        meta = pl.read_parquet(deposit_table(out / "data", "activities"))
        meta = meta.join(amap(), on=["athlete_id", "year", "activity_id"], how="left",
                         validate="1:1", maintain_order="left")
        if meta["ride_idx"].null_count():
            halt("ride_meta: an activity_id is not in the activity map")
        inputs = {
            "partitions": PerAthlete(partitions(), work_parity.READS["partitions"]),
            "ride_meta": meta.lazy(),
            "ay_meta": pl.scan_parquet(deposit_table(out / "data", "athlete_years")),
            # The step-20f mass file also holds the athletes step 20f2 removed whole; the batch
            # keys are every keyed input's athletes, so it is limited to the deposited ones.
            "build_mass": pl.scan_parquet(out / "build" / "ay_median_weights_step20f.parquet")
            .filter(pl.col("athlete_id").is_in(partitions().ids)),
        }
    else:
        halt(f"unknown validation part {part}")
    result = run_step(step, inputs, dest / "_work", batch)
    rows = _write(dest, step, result, per_ride, amap)
    print(f"validation {part}: " + ", ".join(f"{k} {n} rows" for k, n in rows.items())
          + f" [{time.time() - t0:.0f} s]", flush=True)
