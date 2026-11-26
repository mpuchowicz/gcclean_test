"""Phase A in data order: reads the deposit (`<out>/data`) and the build (`<out>/build`), writes
`<out>/phase_a`. Each step reads what the one before it produced."""

from __future__ import annotations

import hashlib
import io
import json
import time
from pathlib import Path

import numpy as np
import polars as pl

from gcclean.common import deposit_table, halt
from gcclean.phase_a import (
    config,
    step_01,
    step_02,
    step_03,
    step_04,
    step_06,
    step_16a,
    step_19a,
    step_24,
)
from gcclean.phase_a.deposit_read import Partitions


class RowWriter:
    """Writes one parquet file a frame at a time, rows in the order given."""

    def __init__(self, path: Path):
        self.path, self.writer, self.rows = path, None, 0

    def __call__(self, df: pl.DataFrame) -> None:
        import pyarrow.parquet as pq

        t = df.to_arrow()
        if self.writer is None:
            self.writer = pq.ParquetWriter(self.path, t.schema)
        self.writer.write_table(t)
        self.rows += df.height

    def close(self) -> None:
        if self.writer is None:
            halt(f"{self.path.name}: no rows written")
        self.writer.close()


def native_durations() -> np.ndarray:
    raw = config.NATIVE_DURATIONS_PATH.read_bytes()
    if hashlib.sha256(raw).hexdigest() != config.NATIVE_DURATIONS_SHA256:
        halt(f"{config.NATIVE_DURATIONS_PATH} is not the pinned native GCOD duration grid")
    return np.load(io.BytesIO(raw)).astype(int)


def run(out: Path) -> None:
    data, build, dest = out / "data", out / "build", out / "phase_a"
    dest.mkdir(parents=True, exist_ok=False)

    def write(name: str, df: pl.DataFrame) -> pl.DataFrame:
        df.write_parquet(dest / f"{name}.parquet")
        return df

    def log(step: str, t0: float, what: str) -> None:
        print(f"phase A {step}: {what} [{time.time() - t0:.0f} s]", flush=True)

    manifest = pl.read_parquet(deposit_table(data, "manifest"))
    ay_meta = pl.read_parquet(deposit_table(data, "athlete_years"))
    athlete_meta = pl.read_parquet(deposit_table(data, "athletes"))
    parts = Partitions(data, build)

    t0 = time.time()
    writer = RowWriter(dest / "per_ride_mmp_wkg_native.parquet")
    per_ay_native, pop_native = step_01.run(parts, native_durations(),
                                            manifest.select(["athlete_id", "n_rides"]),
                                            athlete_meta, writer)
    writer.close()
    write("per_ay_mmp_wkg_native", per_ay_native)
    write("pop_mean_mmp_wkg_native", pop_native)
    log("01", t0, f"{writer.rows} per-ride rows, {per_ay_native.height} per-AY rows")

    t0 = time.time()
    s02 = {k: write(k, v) for k, v in step_02.run(per_ay_native, ay_meta, athlete_meta).items()}
    log("02", t0, f"{s02['characterization_cohort_ays'].height} cohort AYs")

    t0 = time.time()
    s03 = step_03.run(parts, manifest.select(["athlete_id", "n_rides", "n_samples"]), ay_meta,
                      athlete_meta, s02["characterization_cohort_ays"])
    for k, v in s03.items():
        write(k, v)
    log("03", t0, f"{s03['descr_ride_metrics_per_ride'].height} rides described")

    t0 = time.time()
    floor = json.loads((build / config.FLOOR_SUMMARY).read_text("utf-8"))
    grid = write("mmp_grid_canonical", step_04.run(s02["pop_mean_mmp_wkg_clean"], floor))
    log("04", t0, f"{grid.height} anchors")

    t0 = time.time()
    s06 = {k: write(k, v) for k, v in step_06.run(parts, ay_meta, grid).items()}
    log("06", t0, f"{s06['per_athlete_mmp_wkg_28anchor']['athlete_id'].n_unique()} athlete "
                  "mean curves")

    t0 = time.time()
    before = write("cohort_mmp_before_gcod", step_16a.run(build / config.GCOD_MMP))
    log("16a", t0, f"{before.height} rows")

    t0 = time.time()
    tk = pl.read_parquet(build / config.TK_AY_TERMINAL,
                         columns=["athlete_id", "year", "status", "cut_at", "cut_reason",
                                  "n_qualifying_rides", "n_total_rides"])
    flow = write("cohort_flow_table", step_19a.run(tk, ay_meta))
    log("19a", t0, f"{flow['n_ays'][-1]} AYs at the terminus")

    t0 = time.time()
    step_24.run(build / config.TK_AY_TERMINAL, ay_meta,
                dest / "cohort_status_athlete_years.parquet")
    log("24", t0, "cut ledger re-deposited")
