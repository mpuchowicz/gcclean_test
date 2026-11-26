"""Step 10a: the 1 Hz substrate (GCworking). Each surviving ride paired with a CSV is read from its athlete's zip, checked, binned to 1 Hz and written to one parquet file per athlete (gcworking/athlete_id=<id>/part.parquet). A ride that cannot be used is recorded with its disposition: unpaired, errored (the CSV cannot be read), empty, no_usable_power, or sample_rate."""

from __future__ import annotations

import json
import os
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import polars as pl

from gcclean.build._csv_read import _read_ride_csv
from gcclean.build.fingerprint import frame_fingerprint, has_usable_power
from gcclean.build.resample import bin_to_1hz_mean, classify_sample_rate
from gcclean.common import halt


CHANNEL_COLUMNS = ["secs", "km", "power", "hr", "cad", "alt"]
KEY_COLUMNS = ["athlete_id", "year", "ride_idx"]
PARTITION_COLUMNS = KEY_COLUMNS + CHANNEL_COLUMNS
# A ride whose every sample is timed before second 0, and the note counting dropped samples.
NEGATIVE_SECS_ONLY = "negative_secs_only"
NEGATIVE_SECS_NOTE = "negative_secs_dropped"
DISPOSITION_TO_FLAG = {
    "unpaired": "csv_unpaired",
    "errored": "csv_read_error",
    "empty": "csv_empty",
    "no_usable_power": "no_usable_power",
    "sample_rate": "sample_rate",
    NEGATIVE_SECS_ONLY: "timestamp_negative_secs",
}


def _drop_negative_secs(df: pl.DataFrame) -> pl.DataFrame:
    """The ride's samples timed at second 0 or later."""
    return df.filter(pl.col("secs") >= 0)

PART_SCHEMA = {
    "athlete_id": pl.Utf8,
    "year": pl.Int64,
    "ride_idx": pl.Int64,
    "disposition": pl.Utf8,
    "n_rows": pl.Int64,
    "detail": pl.Utf8,
    "fingerprint": pl.Utf8,
}
# Each substrate worker runs polars on one thread: the 1 Hz bin means depend on the thread
# count in the last bit, and one thread gives the published bits.
WORKER_POLARS_THREADS = "1"


def partition_path(root: Path, athlete_id: str) -> Path:
    return root / f"athlete_id={athlete_id}" / "part.parquet"


def materialize_athlete(
    zip_path: Path, athlete_id: str, paired: pl.DataFrame, root: Path
) -> pl.DataFrame:
    """Write one athlete's substrate partition; return each paired ride's disposition."""
    part_rows, frames = [], []
    data_channels = [c for c in CHANNEL_COLUMNS if c != "secs"]
    if paired.height:
        with zipfile.ZipFile(zip_path) as zf:
            for row in paired.sort("ride_idx").iter_rows(named=True):
                disposition, df, detail = _read_ride_csv(zf, row["csv_filename"])
                n_rows = None
                fp_json = None
                if disposition == "materialized":
                    fp = frame_fingerprint(df, CHANNEL_COLUMNS)
                    fp_json = json.dumps(fp, sort_keys=True)
                    if not has_usable_power(fp):
                        disposition, df, detail = ("no_usable_power", None, "power_count0_or_sum0")
                    elif (rate := classify_sample_rate(df["secs"])) != "ok":
                        # On the recording's own timestamps, as before: a ride whose clock runs
                        # backwards (non_monotonic, which a sample before second 0 usually makes
                        # it) stays a sample_rate disposition.
                        disposition, df, detail = ("sample_rate", None, rate)
                    elif not (df["secs"] >= 0).any():
                        # Every sample is timed before second 0: no usable recording remains.
                        n_neg = int((df["secs"] < 0).sum())
                        disposition, df, detail = (
                            NEGATIVE_SECS_ONLY, None, f"{NEGATIVE_SECS_NOTE}={n_neg}"
                        )
                    else:
                        # Samples timed before second 0 (a recording-clock defect) are dropped:
                        # the MMP path already ignores them, and on the 1 Hz grid they would wrap
                        # to the ride's end. The count goes in the ride's detail.
                        n_neg = int((df["secs"] < 0).sum())
                        if n_neg:
                            df = _drop_negative_secs(df)
                            note = f"{NEGATIVE_SECS_NOTE}={n_neg}"
                            detail = note if detail is None else f"{detail};{note}"
                        binned = (
                            bin_to_1hz_mean(df, data_channels)
                            .with_columns(
                                [
                                    pl.lit(athlete_id).alias("athlete_id"),
                                    pl.lit(row["year"], dtype=pl.Int64).alias("year"),
                                    pl.lit(row["ride_idx"], dtype=pl.Int64).alias("ride_idx"),
                                ]
                            )
                            .select(PARTITION_COLUMNS)
                        )
                        min_power = binned["power"].min()
                        if min_power is not None and min_power < 0:
                            halt(
                                f"negative power ({min_power}) in the CSV of ({athlete_id}, "
                                f"{row['year']}, {row['ride_idx']}); no rule covers it"
                            )
                        frames.append(binned)
                        n_rows = binned.height
                part_rows.append(
                    {
                        "athlete_id": athlete_id,
                        "year": row["year"],
                        "ride_idx": row["ride_idx"],
                        "disposition": disposition,
                        "n_rows": n_rows,
                        "detail": detail,
                        "fingerprint": fp_json,
                    }
                )
    if frames:
        path = partition_path(root, athlete_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        pl.concat(frames).write_parquet(path)
    return pl.DataFrame(part_rows, schema=PART_SCHEMA)


def _worker(task):
    zip_path, athlete_id, paired, root = task
    return materialize_athlete(zip_path, athlete_id, paired, root)


def build_substrate(
    gcod: Path, out: Path, ay: pl.DataFrame, ledger: pl.DataFrame, workers: int
) -> pl.DataFrame:
    """Step 10a. Writes gcworking/, gcworking_dispositions, gcworking_errors and
    gcworking_cut_ays. Returns the dispositions."""
    surviving = ay.filter(pl.col("status") == "surviving").select(["athlete_id", "year"])
    metrics = pl.read_parquet(out / "ride_json_metrics.parquet")
    live = (
        metrics.join(surviving, on=["athlete_id", "year"], how="inner")
        .join(ledger.select(KEY_COLUMNS).unique(), on=KEY_COLUMNS, how="anti")
        .select(KEY_COLUMNS)
    )
    if live.height == 0:
        halt("no live rides to build the substrate from")
    paired = pl.read_parquet(out / "ride_csv_filename_map.parquet").join(
        live, on=KEY_COLUMNS, how="semi"
    )
    unpaired = pl.read_parquet(out / "ride_unpaired.parquet").join(live, on=KEY_COLUMNS, how="semi")
    root = out / "gcworking"
    athletes = sorted(live["athlete_id"].unique().to_list())
    by_athlete = {p["athlete_id"][0]: p for p in paired.partition_by("athlete_id")}
    tasks = [(gcod / f"{a}.zip", a, by_athlete.get(a, paired.head(0)), root) for a in athletes]
    # Workers are separate processes; they read POLARS_MAX_THREADS when polars loads in them.
    saved = os.environ["POLARS_MAX_THREADS"]
    os.environ["POLARS_MAX_THREADS"] = WORKER_POLARS_THREADS
    try:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            parts = []
            for i, part in enumerate(ex.map(_worker, tasks), 1):
                parts.append(part)
                if i % 100 == 0:
                    print(f"  substrate: {i}/{len(tasks)} athletes")
    finally:
        os.environ["POLARS_MAX_THREADS"] = saved
    nonempty = [p for p in parts if p.height]
    paired_disp = pl.concat(nonempty) if nonempty else pl.DataFrame(schema=PART_SCHEMA)
    unpaired_disp = (
        unpaired.rename({"details": "detail"})
        .with_columns(
            [
                pl.lit("unpaired").alias("disposition"),
                pl.lit(None, dtype=pl.Int64).alias("n_rows"),
                pl.lit(None, dtype=pl.Utf8).alias("fingerprint"),
            ]
        )
        .select(list(PART_SCHEMA))
    )
    dispositions = pl.concat([paired_disp, unpaired_disp]).sort(KEY_COLUMNS)
    dispositions.write_parquet(out / "gcworking_dispositions.parquet")
    # Samples timed before second 0, dropped (or the whole ride, where nothing else remains).
    neg = dispositions.filter(pl.col("detail").fill_null("").str.contains(NEGATIVE_SECS_NOTE)).with_columns(
        pl.col("detail").str.extract(NEGATIVE_SECS_NOTE + r"=(\d+)", 1).cast(pl.Int64).alias("_n")
    )
    (out / "negative_secs_summary.json").write_text(
        json.dumps(
            {
                "rides_with_samples_dropped": int(neg.filter(pl.col("disposition") != NEGATIVE_SECS_ONLY).height),
                "rides_excluded_no_samples_left": int(neg.filter(pl.col("disposition") == NEGATIVE_SECS_ONLY).height),
                "samples_dropped": int(neg["_n"].sum() or 0),
                "rides": neg.select(KEY_COLUMNS + ["disposition", "_n"]).rename({"_n": "samples_dropped"}).to_dicts(),
            },
            indent=1,
        ),
        encoding="utf-8",
    )
    dispositions.filter(pl.col("disposition") == "errored").select(KEY_COLUMNS + ["detail"]).rename(
        {"detail": "error"}
    ).write_parquet(out / "gcworking_errors.parquet")
    ay.filter(pl.col("status") == "cut").select(["athlete_id", "year"]).sort(
        ["athlete_id", "year"]
    ).write_parquet(out / "gcworking_cut_ays.parquet")
    counts = dict(dispositions.group_by("disposition").len().iter_rows())
    print(f"step 10a: substrate for {len(athletes)} athletes; dispositions {counts}")
    return dispositions


def live_ride_keys(out: Path, ay: pl.DataFrame, ledger: pl.DataFrame) -> pl.DataFrame:
    """Rides of surviving athlete-years that no exclusion has removed."""
    surviving = ay.filter(pl.col("status") == "surviving").select(["athlete_id", "year"])
    metrics = pl.read_parquet(out / "ride_json_metrics.parquet").select(KEY_COLUMNS)
    return metrics.join(surviving, on=["athlete_id", "year"], how="inner").join(
        ledger.select(KEY_COLUMNS).unique(), on=KEY_COLUMNS, how="anti"
    )


def read_rides(root: Path, keys: pl.DataFrame, columns: list[str]):
    """Yield ((athlete_id, year, ride_idx), frame) from the substrate for every key, athlete by
    athlete, each frame holding the ride's rows of `columns` in partition order. A live ride
    must be in its athlete's partition, its rows in one contiguous block."""
    ride = ["year", "ride_idx"]
    cols = ride + [c for c in columns if c not in KEY_COLUMNS]
    for athlete_id in keys["athlete_id"].unique(maintain_order=True).to_list():
        akeys = keys.filter(pl.col("athlete_id") == athlete_id).select(ride)
        p = partition_path(root, athlete_id)
        if not p.exists():
            halt(f"no substrate partition for athlete {athlete_id}, who has live rides")
        # Only the needed columns, and each ride as a slice of one frame: a large athlete's
        # partition is copied once, not once per step of the selection.
        sel = pl.read_parquet(p, columns=cols).join(
            akeys, on=ride, how="semi", maintain_order="left"
        )
        blocks = (
            sel.select(ride)
            .with_row_index("_i")
            .group_by(ride, maintain_order=True)
            .agg(pl.col("_i").first().alias("start"), pl.col("_i").last().alias("last"), pl.len())
        )
        missing = akeys.join(blocks.select(ride), on=ride, how="anti")
        if missing.height:
            halt(
                f"{missing.height} live ride(s) of athlete {athlete_id} have no substrate rows; "
                f"e.g. {missing.head(3).to_dicts()}"
            )
        if blocks.filter(pl.col("last") - pl.col("start") + 1 != pl.col("len")).height:
            halt(f"athlete {athlete_id}: a ride's substrate rows are not contiguous")
        for year, ride_idx, start, _last, n in blocks.iter_rows():
            yield (athlete_id, year, ride_idx), sel.slice(start, n)
