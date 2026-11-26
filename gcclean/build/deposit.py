"""Step 20g in the deposit format. The builders in `deliverable` produce each table keyed on
ride_idx with distance in km; the deposit keys every table on
(athlete_id, activity_id), gives distance in metres, and writes every table with one parquet writer. Each athlete's partition is built in a worker,
ride by ride, and written a row group at a time."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path

import polars as pl

from gcclean.build import deliverable as dl
from gcclean.build.config import MAX_WEIGHT_KG, MIN_WEIGHT_KG, SCREENING_DURATIONS_S
from gcclean.common import TIMESERIES_GLOB, deposit_table, halt, timeseries_part

RIDE_KEY = ["athlete_id", "year", "ride_idx"]
ROW_GROUP_SIZE = 256_000
# Execution only: how many activities the ceiling check aggregates at once (bounds its memory).
CEILING_CHECK_ACTIVITIES_PER_CHUNK = 64
# Repeated values get dictionary encoding: the ids, the flags, and power_wkg (whole watts over
# one body mass per athlete-year, so about a thousand distinct values per athlete-year). The
# other float measurements get BYTE_STREAM_SPLIT.
DEPOSIT_DICTIONARY = ("athlete_id", "activity_id", "year", "is_gap", "is_live", "power_wkg")
DEPOSIT_FLOATS = (
    "time_s",
    "power_w",
    "distance_m",
    "hr_bpm",
    "cadence_rpm",
    "altitude_m",
)
DEPOSIT_COLUMNS = (
    "athlete_id",
    "activity_id",
    "year",
    "time_s",
    "power_w",
    "power_wkg",
    "distance_m",
    "hr_bpm",
    "cadence_rpm",
    "altitude_m",
    "is_gap",
    "is_live",
)


def activity_map(build: Path) -> pl.DataFrame:
    """(athlete_id, year, ride_idx) -> activity_id, the ride's CSV file name without `.csv`."""
    m = pl.read_parquet(build / "ride_csv_filename_map.parquet").select(
        RIDE_KEY + [pl.col("csv_filename").str.strip_suffix(".csv").alias("activity_id")]
    )
    if (
        m.select(RIDE_KEY).is_duplicated().any()
        or m.select(["athlete_id", "activity_id"]).is_duplicated().any()
    ):
        halt("ride_csv_filename_map is not one activity per ride")
    return m


def _writer_options(columns) -> dict:
    """The parquet writer settings every deposited table is written with."""
    return dict(
        compression="zstd",
        compression_level=15,
        use_dictionary=[c for c in columns if c in DEPOSIT_DICTIONARY],
        column_encoding={c: "BYTE_STREAM_SPLIT" for c in columns if c in DEPOSIT_FLOATS},
        use_content_defined_chunking=True,
        write_page_index=True,
    )


def write_deposit_parquet(df: pl.DataFrame, path: Path) -> tuple[int, str]:
    """Write one deposited table; returns (size_bytes, sha256 of the bytes written)."""
    import pyarrow.parquet as pq

    buf = io.BytesIO()
    pq.write_table(df.to_arrow(), buf, row_group_size=ROW_GROUP_SIZE, **_writer_options(df.columns))
    data = buf.getvalue()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return len(data), hashlib.sha256(data).hexdigest()


def write_deposit_parquet_streamed(frames, path: Path) -> tuple[int, str] | None:
    """Write the frames, in order, as one deposited table, holding at most about one row group
    of them at a time; returns (size_bytes, sha256), or None (no file) when there are no frames.
    Each write is one whole row group of ROW_GROUP_SIZE rows (the last may be shorter), as
    write_deposit_parquet splits a whole table, so the bytes are the same as writing the frames
    concatenated with it."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    writer, pending, n_pending = None, [], 0
    try:
        for df in frames:
            t = df.to_arrow()
            if writer is None:
                path.parent.mkdir(parents=True, exist_ok=True)
                writer = pq.ParquetWriter(path, t.schema, **_writer_options(df.columns))
            pending.append(t)
            n_pending += t.num_rows
            while n_pending >= ROW_GROUP_SIZE:
                whole = pa.concat_tables(pending)
                writer.write_table(whole.slice(0, ROW_GROUP_SIZE), row_group_size=ROW_GROUP_SIZE)
                pending = [whole.slice(ROW_GROUP_SIZE)]
                n_pending -= ROW_GROUP_SIZE
        if writer is None:
            return None
        if n_pending:
            writer.write_table(pa.concat_tables(pending), row_group_size=ROW_GROUP_SIZE)
        writer.close()
        writer = None
    finally:
        if writer is not None:  # a halt mid-write leaves no partial file
            try:
                writer.close()
            finally:
                path.unlink(missing_ok=True)
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return path.stat().st_size, h.hexdigest()


def to_deposit(df: pl.DataFrame, amap: pl.DataFrame) -> pl.DataFrame:
    """A partition frame in the deposit format, rows in the same order."""
    out = df.join(amap, on=RIDE_KEY, how="left", maintain_order="left")
    if out["activity_id"].null_count():
        halt("a shipped ride has no activity_id")
    out = out.with_columns(
        (pl.col("distance_km").cast(pl.Float64) * 1000)
        .round_sig_figs(6)
        .cast(pl.Float32)
        .alias("distance_m")
    )
    return out.select(DEPOSIT_COLUMNS)


def _build_athlete(task):
    """One athlete's partition built ride by ride, put in the deposit format and written as it
    is built (a worker). The substrate is read once; each ride is a slice of it."""
    from gcclean.build.substrate import read_rides

    root, data, athlete_id, ar, body_mass_by_ay, amap = task
    substrate_by_key = {
        (int(yr), int(ri)): g
        for (_aid, yr, ri), g in read_rides(root, ar.select(RIDE_KEY), list(dl.SUBSTRATE_CHANNELS))
    }
    stats = dl.new_partition_stats()
    rides = dl.athlete_partition_rides(athlete_id, ar, substrate_by_key, body_mass_by_ay, stats)
    written = write_deposit_parquet_streamed(
        (to_deposit(df, amap) for df in rides), timeseries_part(data, athlete_id)
    )
    if written is None:
        return None, stats
    size, digest = written
    row = {
        "athlete_id": athlete_id,
        "n_rides": stats["n_rides"],
        "n_samples": stats["n_samples"],
        "total_duration_s": stats["total_duration_s"],
        "size_bytes": size,
        "part_sha256": digest,
    }
    return row, stats


def reformat_metadata(
    build: Path,
    data: Path,
    amap: pl.DataFrame,
    manifest: pl.DataFrame,
    windows: pl.DataFrame,
) -> None:
    """The metadata tables in the deposit format, with GoldenCheetah OpenData's names and types
    wherever a column means the same thing, so code written for OpenData runs unchanged:
    - athletes: `gender`, GCOD's raw value, beside GCclean's normalized `sex`;
    - activities: keyed on activity_id; `sport` and `data_flags` (GoldenCheetah's sport label and
      channel-presence string, values unchanged); `start_time_utc` (the ride JSON's UTC date,
      parsed); `utc_offset_minutes` (activity_id, the local start time, minus start_time_utc);
      `has_timeseries` (true: every shipped activity has its 1 Hz rows);
    - activities, GCclean additions: `active_start_offset_s` (the shipped window's first second
      in the recording, so wall-clock time = start_time_utc + active_start_offset_s + time_s),
      `duration_capped` (the recording was longer than 24 h and only its max-work 24 h window
      was used) and `json_mmp_confirm_status` (step 12's comparison of the ride's 1 Hz MMP with
      GoldenCheetah's own MMP: passed, diverged or unverifiable).
    Every table goes through the deposit writer."""
    p = deposit_table(data, "athletes")
    ath = pl.read_parquet(p)
    gender = pl.read_parquet(build / "athlete_json_metadata.parquet").select(["athlete_id", "gender"])
    ath = ath.join(gender, on="athlete_id", how="left", validate="1:1", maintain_order="left")
    write_deposit_parquet(ath.select(["athlete_id", "gender", "yob", "sex"]), p)
    # athlete_years: how many rides Cuts 4 and 5 removed from each athlete-year, so a user
    # can filter heavily cleaned years.
    from gcclean.build.cut4_ceiling import EXCLUSION_FLAG as CUT4_FLAG
    from gcclean.build.cut5_high_volatility import EXCLUSION_FLAG as CUT5_FLAG

    p = deposit_table(data, "athlete_years")
    ayt = pl.read_parquet(p)
    final_ledger = pl.read_parquet(build / "excl" / "07_hmm_active.parquet")
    removed = final_ledger.group_by(["athlete_id", "year"]).agg(
        (pl.col("flag") == CUT4_FLAG).sum().cast(pl.Int64).alias("n_rides_removed_cut4"),
        (pl.col("flag") == CUT5_FLAG).sum().cast(pl.Int64).alias("n_rides_removed_cut5"),
    )
    ayt = ayt.join(removed, on=["athlete_id", "year"], how="left", validate="1:1").with_columns(
        pl.col("n_rides_removed_cut4").fill_null(0), pl.col("n_rides_removed_cut5").fill_null(0)
    )
    write_deposit_parquet(ayt, p)
    p = deposit_table(data, "activities")
    rm = pl.read_parquet(p).join(amap, on=RIDE_KEY, how="left", maintain_order="left")
    if rm["activity_id"].null_count():
        halt("a shipped activities row has no activity_id")
    utc = pl.col("date").str.strptime(pl.Datetime("us", "UTC"), "%Y/%m/%d %H:%M:%S UTC", strict=False)
    local = pl.col("activity_id").str.strptime(pl.Datetime("us"), "%Y_%m_%d_%H_%M_%S", strict=False)
    rm = rm.with_columns(utc.alias("start_time_utc"), local.alias("_local"))
    if rm.filter(pl.col("start_time_utc").is_null() & pl.col("date").is_not_null()).height:
        halt("activities: a ride JSON date does not parse as YYYY/MM/DD HH:MM:SS UTC")
    if rm["_local"].null_count():
        halt("activities: an activity_id does not parse as the local start time")
    rm = rm.with_columns(
        (pl.col("_local") - pl.col("start_time_utc").dt.replace_time_zone(None))
        .dt.total_minutes()
        .alias("_offset")
    )
    # A real UTC offset is a whole quarter-hour between -12 h and +14 h.
    bad = rm.filter(
        pl.col("_offset").is_not_null()
        & ((pl.col("_offset") % 15 != 0) | ~pl.col("_offset").is_between(-12 * 60, 14 * 60))
    )
    if bad.height:
        halt(f"activities: {bad.height} ride(s) whose local start minus UTC date is not a UTC "
             f"offset, e.g. {bad.select(['athlete_id', 'activity_id', 'date']).head(3).to_dicts()}")
    per_athlete = rm.group_by("athlete_id").len().join(
        manifest.select(["athlete_id", "n_rides"]), on="athlete_id", how="full", coalesce=True
    )
    if per_athlete.filter(pl.col("len") != pl.col("n_rides")).height or per_athlete.null_count().sum_horizontal().item():
        halt("activities: the rides per athlete differ from the manifest's partitions")
    confirm = pl.read_parquet(build / "fingerprint_audit_report.parquet").select(
        [*RIDE_KEY, pl.col("confirm_status").alias("json_mmp_confirm_status")]
    )
    rm = rm.join(windows, on=RIDE_KEY, how="left", validate="1:1").join(
        confirm, on=RIDE_KEY, how="left", validate="1:1"
    )
    for col in ("active_start_offset_s", "duration_capped", "json_mmp_confirm_status"):
        if rm[col].null_count():
            halt(f"activities: {rm[col].null_count()} shipped ride(s) have no {col}")
    rm = rm.with_columns(
        pl.col("_offset").cast(pl.Int16).alias("utc_offset_minutes"),
        pl.lit(True).alias("has_timeseries"),
    ).rename({"sport_type": "sport", "gc_data_flags": "data_flags"})
    lead = ["athlete_id", "activity_id", "start_time_utc", "utc_offset_minutes", "sport",
            "data_flags", "has_timeseries", "year", "active_start_offset_s", "duration_capped",
            "json_mmp_confirm_status"]
    rest = [c for c in rm.columns if c not in (*lead, *RIDE_KEY, "_local", "_offset")]
    write_deposit_parquet(rm.select([*lead, *rest]), p)


def deliverable_season_mmp(data: Path) -> pl.DataFrame | None:
    """Each shipped athlete-year's season MMP re-derived from the shipped per-second power_w (the
    max D-second rolling mean of each activity, then the max over the athlete-year), joined to the
    shipped sex and body mass; None when the deliverable has no partitions."""
    durs = [int(D) for D in SCREENING_DURATIONS_S]
    # Each activity's power in time order; the activities' order does not matter to the maxima.
    rolling = [
        pl.col("power_w").sort_by("time_s").rolling_mean(D, min_samples=D).max().alias(f"m{D}")
        for D in durs
    ]
    parts = []
    for p in sorted(data.glob(TIMESERIES_GLOB)):
        # Memory: a partition holds one athlete, so athlete_id is checked (streamed) rather than
        # read per row, activity_id becomes an integer code, and whole activities are aggregated
        # in chunks; read whole with string keys and sorted, the largest athlete takes about 9 GB.
        aid = p.parent.name.removeprefix("athlete_id=")
        ids = (
            pl.scan_parquet(p, hive_partitioning=False)
            .select(pl.col("athlete_id").unique())
            .collect(engine="streaming")["athlete_id"]
            .to_list()
        )
        if ids != [aid]:
            halt(f"deliverable ceiling check: {p} holds athlete_id {ids[:3]}, not {aid}")
        df = pl.read_parquet(p, columns=["year", "activity_id", "time_s", "power_w"]).with_columns(
            pl.col("activity_id").cast(pl.Categorical).to_physical()
        )
        chunk = (pl.col("activity_id") // CEILING_CHECK_ACTIVITIES_PER_CHUNK).alias("_chunk")
        ride = pl.concat(
            [
                c.group_by(["year", "activity_id"]).agg(rolling)
                for c in df.with_columns(chunk).partition_by("_chunk")
            ]
        )
        del df
        parts.append(
            ride.group_by("year")
            .agg([pl.col(f"m{D}").max() for D in durs])
            .select(pl.lit(aid).alias("athlete_id"), "year", *[f"m{D}" for D in durs])
        )
    if not parts:
        return None
    sex = pl.read_parquet(deposit_table(data, "athletes")).select(["athlete_id", "sex"])
    mass = pl.read_parquet(deposit_table(data, "athlete_years")).select(
        ["athlete_id", "year", "median_body_mass_kg"]
    )
    return (
        pl.concat(parts)
        .join(sex, on="athlete_id", how="left")
        .join(mass, on=["athlete_id", "year"], how="left")
    )


def check_deliverable_ceiling(data: Path) -> list[str]:
    """Ceiling violations in the shipped deliverable, a regression guard on the bytes written:
    each athlete-year's season MMP over its shipped active windows (deliverable_season_mmp, at
    most the step 13 value it was screened on) tested with step 13's dual-axis rule against the shipped sex and body
    mass. A violation means an over-ceiling artifact got through every cut."""
    from gcclean.build.deliverable_checks import _ceiling_for_gender

    durs = [int(D) for D in SCREENING_DURATIONS_S]
    season = deliverable_season_mmp(data)
    if season is None:
        return ["deliverable ceiling check: no partitions"]
    violations = []
    for r in season.iter_rows(named=True):
        kg = r.get("median_body_mass_kg")
        if kg is None or kg <= 0:
            violations.append(f"AY ({r['athlete_id']}, {r['year']}) has no body mass in athlete_years")
            continue
        c_w, c_wkg = _ceiling_for_gender(r.get("sex"))
        for i, D in enumerate(durs):
            w = r.get(f"m{D}")
            if w is not None and w > c_w[i] and w / kg > c_wkg[i]:
                violations.append(f"AY ({r['athlete_id']}, {r['year']}) over ceiling at {D} s")
                break
    return violations


def build_deliverable(build: Path, data: Path) -> dict:
    """Step 20g. Writes the deliverable to `data` (timeseries partitions and the athletes, athlete_years,
    activities and manifest tables, data_dictionary.md) and step_20g_summary.json to `build`."""
    from gcclean.build.ay_cuts import _write_json
    from gcclean.build.pool import map_athletes

    if data.exists() and any(data.iterdir()):
        halt(f"the deliverable folder {data} is not empty")
    data.mkdir(parents=True, exist_ok=True)
    dl.set_paths(build, data)
    survivors = dl.build_survivor_frame()
    bm = dl._dedup_or_halt(
        pl.read_parquet(dl.BODY_MASS_PATH).select(["athlete_id", "year", "median_body_mass_kg"]),
        ["athlete_id", "year"],
        "body_mass divisor",
    )
    body_mass_by_ay = {
        (r["athlete_id"], int(r["year"])): float(r["median_body_mass_kg"])
        for r in bm.iter_rows(named=True)
        if r["median_body_mass_kg"] is not None
    }
    # Every shipped athlete-year needs a usable body mass for power_wkg.
    bad = [
        (a, int(y))
        for a, y in survivors.select(["athlete_id", "year"]).unique().iter_rows()
        if not (MIN_WEIGHT_KG <= body_mass_by_ay.get((a, int(y)), float("nan")) <= MAX_WEIGHT_KG)
    ]
    if bad:
        halt(
            f"step 20g: {len(bad)} surviving athlete-years lack a usable body mass; e.g. {bad[:5]}"
        )
    amap = activity_map(build)
    shipped_map = amap.join(survivors.select(RIDE_KEY), on=RIDE_KEY, how="semi")
    amap_by = shipped_map.partition_by("athlete_id", as_dict=True)
    tasks = []
    for (aid,), ar in sorted(survivors.partition_by("athlete_id", as_dict=True).items()):
        bm_a = {k: v for k, v in body_mass_by_ay.items() if k[0] == aid}
        tasks.append((build / "gcworking", data, aid, ar, bm_a, amap_by[(aid,)]))
    results = map_athletes(_build_athlete, tasks, "step 20g")
    c = dict.fromkeys(
        (
            "failed",
            "total_rides",
            "total_samples",
            "read_errors",
            "empty_traces",
            "envelope_errors",
        ),
        0,
    )
    rows = []
    windows = []
    for row, stats in results:
        windows += [(row["athlete_id"] if row else None, *w) for w in stats.get("windows", [])]
        for k in ("read_errors", "empty_traces", "envelope_errors"):
            c[k] += stats[k]
        if row is None:
            c["failed"] += 1
            continue
        rows.append(row)
        c["total_rides"] += row["n_rides"]
        c["total_samples"] += row["n_samples"]
    # A ride dropped here would be absent from the deliverable but counted by the recount.
    faults = {k: c[k] for k in ("failed", "read_errors", "envelope_errors", "empty_traces") if c[k]}
    if faults:
        halt(f"step 20g: build integrity faults {faults}")
    zips = pl.read_parquet(build / "original_key.parquet").select(
        ["athlete_id", pl.col("file_hash").alias("gcod_zip_sha256")]
    )
    manifest_schema = {
        "athlete_id": pl.Utf8,
        "n_rides": pl.Int64,
        "n_samples": pl.Int64,
        "total_duration_s": pl.Int64,
        "size_bytes": pl.Int64,
        "part_sha256": pl.Utf8,
    }
    manifest = (
        pl.DataFrame(rows, schema=manifest_schema)
        .join(zips, on="athlete_id", how="left")
        .sort("athlete_id")
    )
    if manifest["gcod_zip_sha256"].null_count():
        halt("a shipped athlete has no GCOD zip hash")
    write_deposit_parquet(manifest, deposit_table(data, "manifest"))
    meta_stats = dl.write_metadata_tables(survivors, manifest)
    window_schema = {"athlete_id": pl.Utf8, "year": pl.Int64, "ride_idx": pl.Int64,
                     "active_start_offset_s": pl.Int64, "duration_capped": pl.Boolean}
    windows = pl.DataFrame(windows, schema=window_schema, orient="row").sort(RIDE_KEY)
    if windows.select(RIDE_KEY).is_duplicated().any() or windows.height != c["total_rides"]:
        halt("step 20g: the shipped-window records are not one per shipped ride")
    windows.write_parquet(build / "shipped_window_offsets.parquet")
    reformat_metadata(build, data, amap, manifest, windows)
    ceiling = check_deliverable_ceiling(data)
    if ceiling:
        halt(f"step 20g: the deliverable fails the ceiling check ({len(ceiling)}): {ceiling[:5]}")
    hmm_tags = pl.read_parquet(dl.HMM_PATH, columns=["config_tag"])["config_tag"]
    summary = {
        "athletes_total": len(tasks),
        "athletes_failed": c["failed"],
        "total_rides": c["total_rides"],
        "total_samples": c["total_samples"],
        "read_errors": c["read_errors"],
        "empty_traces": c["empty_traces"],
        "envelope_errors": c["envelope_errors"],
        "config_tag_hmm": hmm_tags.drop_nulls().unique().to_list(),
        "body_mass_source": dl.BODY_MASS_PATH.name,
        "power_wkg_shipped": True,
        "ceiling_check": {"ran": True, "violations": ceiling},
        "metadata_stats": meta_stats,
    }
    _write_json(summary, build / "step_20g_summary.json")
    print(
        f"step 20g: {manifest.height} athletes, {c['total_rides']} rides, "
        f"{c['total_samples']:,} samples written to {data}"
    )
    return summary
