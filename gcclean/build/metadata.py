"""Step 03: athlete and ride metadata from the JSON in each zip, and the first athlete-year
table."""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl
import pyarrow.parquet as pq

from gcclean.build.inventory import ORIGINAL_KEY_SCHEMA
from gcclean.build.json_extract import (
    GENDER_STATUS_VALUES,
    ID_STATUS_VALUES,
    JSON_REPAIR_COUNT_UNIT,
    PARSE_STATUS_VALUES,
    RIDES_STATUS_VALUES,
    YOB_STATUS_VALUES,
    extract_all,
)
from gcclean.common import halt, require_schema

GC_DATA_FLAG_KEY = "TDSPHCNAGLWEVOR"  # Golden Cheetah's channel order in the `data` string

# Ride statuses that have a rule downstream: a missing or unreadable year removes the ride as a
# date exclusion; the rest pass with the meaning given in json_extract. Anything else stops.
HANDLED_PARSE_STATUSES = {
    "ok",
    "both_empty",
    "year_parse_error",
    "date_missing",
    "data_missing",
    "workout_time_missing",
    "weight_missing",
    "sport_missing",
}

# Athlete-level problems that stop the build (column, value, description, raw-value column).
ATHLETE_HALTS = (
    ("yob_status", "yob_parse_error", "a yob that is not a whole number", "yob_raw"),
    (
        "gender_status",
        "parse_error",
        "an ATHLETE.gender that is not a string",
        "athlete_raw",
    ),
    ("id_status", "parse_error", "an ATHLETE.id that is not a string", "athlete_raw"),
    ("rides_status", "rides_missing", "no RIDES key", "athlete_raw"),
    (
        "rides_status",
        "rides_parse_error",
        "a RIDES value that is not a list",
        "athlete_raw",
    ),
)

AY_COLS = [
    "athlete_id",
    "year",
    "status",
    "cut_at",
    "cut_reason",
    "n_qualifying_rides",
    "n_total_rides",
]


def _status_counts(df: pl.DataFrame, col: str, vocab: tuple[str, ...]) -> dict:
    out = {s: 0 for s in vocab}
    out.update({s: int(n) for s, n in df.group_by(col).len().iter_rows()})
    return out


def extract_json_metadata(gcod: Path, original_key: pl.DataFrame, out: Path) -> dict:
    """Write athlete_json_metadata, ride_json_metrics, ride_json_power_mmp,
    unparsable_date_rides, athlete_id_discrepancies, json_parse_log, parse_status_summary.json
    and tk_ay/01_extracted. Returns the frames later steps read."""
    require_schema(original_key, ORIGINAL_KEY_SCHEMA, "original_key")
    mmp_path = out / "ride_json_power_mmp.parquet"
    state = {"writer": None, "n_total": 0, "n_kept": 0}

    # The MMP arrays are too large to hold for the whole corpus, so they stream to disk as each
    # chunk of athletes is parsed. Rides without a year are the date exclusion recorded below.
    def mmp_sink(chunk: pl.DataFrame) -> None:
        kept = chunk.filter(pl.col("year").is_not_null())
        state["n_total"] += chunk.height
        state["n_kept"] += kept.height
        tbl = kept.to_arrow()
        if state["writer"] is None:
            state["writer"] = pq.ParquetWriter(mmp_path, tbl.schema, compression="zstd")
        state["writer"].write_table(tbl)

    try:
        meta, metrics, _, failed_zips, id_discrepancies, json_log, report = extract_all(
            gcod, original_key, workers=8, mmp_sink=mmp_sink
        )
    finally:
        if state["writer"] is not None:
            state["writer"].close()
    if state["writer"] is None:
        halt("no ride_json_power_mmp rows were extracted")
    if failed_zips:
        reasons = dict(
            json_log.filter(pl.col("outcome") == "failed").group_by("kind").len().iter_rows()
        )
        halt(
            f"{len(failed_zips)} athlete zip(s) could not be read (reasons {reasons}; "
            f"e.g. {sorted(failed_zips)[:5]})"
        )
    athlete_status = report["athlete_status"]
    for col, value, what, raw_col in ATHLETE_HALTS:
        bad = athlete_status.filter(pl.col(col) == value)
        if bad.height:
            halt(
                f"{bad.height} athlete(s) with {what}; e.g. "
                f"{bad.select('athlete_id', raw_col).head(5).to_dicts()}"
            )
    unhandled = (
        metrics.filter(~pl.col("parse_status").is_in(sorted(HANDLED_PARSE_STATUSES)))
        .group_by("parse_status")
        .len()
    )
    if unhandled.height:
        halt(f"ride values with no rule: {dict(unhandled.iter_rows())}")
    if metrics["year"].null_count() == metrics.height:
        halt("every ride has a null year: the date field was not read")

    # Rows come out in roster order (see json_extract.extract_all). Stop if that ever fails,
    # since every later step and the reproduction check rely on it.
    for name, df, key in (
        ("ride_json_metrics", metrics, ["athlete_id", "ride_idx"]),
        ("athlete_json_metadata", meta, ["athlete_id"]),
    ):
        if not df.select(key).equals(df.select(key).sort(key)):
            halt(f"{name} is not in {key} order")

    keyed_metrics = metrics.filter(pl.col("year").is_not_null())
    n_cut_dates = metrics.height - keyed_metrics.height
    if state["n_total"] != metrics.height or state["n_total"] - state["n_kept"] != n_cut_dates:
        halt("ride_json_metrics and ride_json_power_mmp disagree on rides or null years")

    meta.write_parquet(out / "athlete_json_metadata.parquet")
    keyed_metrics.write_parquet(out / "ride_json_metrics.parquet")
    id_discrepancies.write_parquet(out / "athlete_id_discrepancies.parquet")
    json_log.write_parquet(out / "json_parse_log.parquet")

    # The parse summary: ride counts by status, absent keys, and athletes read after a repair.
    counts_by_status = {s: 0 for s in PARSE_STATUS_VALUES}
    counts_by_status.update(
        {s: int(n) for s, n in metrics.group_by("parse_status").len().iter_rows()}
    )
    p_pos = GC_DATA_FLAG_KEY.index("P")
    has_p = (pl.col("gc_data_flags").str.slice(p_pos, 1) == "P").fill_null(False)
    no_mmp = metrics.filter(~pl.col("has_json_mmp"))
    n_no_mmp_p = int(no_mmp.select(has_p.sum()).item()) if no_mmp.height else 0
    n_data_absent = int((~metrics["data_key_present"]).sum())
    repaired = json_log.filter(pl.col("outcome") == "repaired")
    summary = {
        "n_total_rides": metrics.height,
        "n_ok_rides": counts_by_status["ok"],
        "counts_by_status": counts_by_status,
        "missing_key_counts": report["missing_key_counts"],
        "n_has_json_mmp": int(metrics["has_json_mmp"].sum()),
        "n_data_key_absent": n_data_absent,
        "n_no_json_mmp_with_power_flag": n_no_mmp_p,
        "n_no_json_mmp_without_power_flag": no_mmp.height - n_no_mmp_p,
        "yob_status_counts": _status_counts(athlete_status, "yob_status", YOB_STATUS_VALUES),
        "id_status_counts": _status_counts(athlete_status, "id_status", ID_STATUS_VALUES),
        "gender_status_counts": _status_counts(
            athlete_status, "gender_status", GENDER_STATUS_VALUES
        ),
        "rides_status_counts": _status_counts(athlete_status, "rides_status", RIDES_STATUS_VALUES),
        "n_failed_zips": 0,
        "failed_zip_athlete_ids": [],
        "n_json_repaired_athletes": repaired["athlete_id"].n_unique(),
        "json_repaired_lines_by_kind": {
            k: int(n) for k, n in repaired.group_by("kind").agg(pl.col("n_lines").sum()).iter_rows()
        },
        "json_repair_count_unit": JSON_REPAIR_COUNT_UNIT,
        "n_id_discrepancies": id_discrepancies.height,
    }
    (out / "parse_status_summary.json").write_text(json.dumps(summary, indent=2), "utf-8")

    # A ride whose date gives no year has no athlete-year to belong to, so it is excluded here
    # and recorded with its reason.
    unparsable = (
        metrics.filter(pl.col("year").is_null())
        .select(["athlete_id", "ride_idx", "date"])
        .with_columns(pl.lit("unparsable_date").alias("reason"))
    )
    unparsable.write_parquet(out / "unparsable_date_rides.parquet")

    # The athlete-year table: one row per athlete and year, every one surviving so far.
    # group_by returns groups in arbitrary order, so the table is sorted for a fixed order.
    ay = (
        keyed_metrics.group_by(["athlete_id", "year"])
        .agg(pl.len().alias("n_total_rides"))
        .with_columns(
            [
                pl.lit("surviving").alias("status"),
                pl.lit(None).cast(pl.Utf8).alias("cut_at"),
                pl.lit(None).cast(pl.Utf8).alias("cut_reason"),
                pl.lit(None).cast(pl.Int64).alias("n_qualifying_rides"),
                pl.col("n_total_rides").cast(pl.Int64),
            ]
        )
        .select(AY_COLS)
        .sort(["athlete_id", "year"])
    )
    if ay.height == 0:
        halt("no athlete-years: no ride has a year")
    (out / "tk_ay").mkdir(exist_ok=True)
    ay.write_parquet(out / "tk_ay" / "01_extracted.parquet")
    print(
        f"step 03: {meta.height} athletes, {keyed_metrics.height} rides "
        f"({n_cut_dates} without a year), {ay.height} athlete-years"
    )
    return {"meta": meta, "metrics": keyed_metrics, "ay": ay}
