"""Reading one ride CSV for the substrate: secs and power are required, the optional channels are filled with nulls when absent, and a CSV with fewer than two rows is empty."""

from __future__ import annotations

import zipfile

import polars as pl

from gcclean.build.gcod_csv_read import CSV_SCHEMA_OVERRIDES, EXPECTED_READ_ERRORS


REQUIRED_CHANNELS = ("secs", "power")
OPTIONAL_CHANNELS = ("km", "hr", "cad", "alt")


def _read_ride_csv(zf: zipfile.ZipFile, csv_name: str):
    try:
        with zf.open(csv_name) as f:
            df = pl.read_csv(f, schema_overrides=CSV_SCHEMA_OVERRIDES)
    except EXPECTED_READ_ERRORS as e:
        return ("errored", None, type(e).__name__)
    missing_req = [c for c in REQUIRED_CHANNELS if c not in df.columns]
    if missing_req:
        return ("errored", None, f"MissingColumns:{','.join(missing_req)}")
    if df.height < 2:
        return ("empty", None, f"raw_rows={df.height}")
    missing_opt = [c for c in OPTIONAL_CHANNELS if c not in df.columns]
    if missing_opt:
        df = df.with_columns([pl.lit(None, dtype=pl.Float64).alias(c) for c in missing_opt])
        return ("materialized", df, f"nullfilled:{','.join(missing_opt)}")
    return ("materialized", df, None)
