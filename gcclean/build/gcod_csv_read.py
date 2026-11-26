"""Reading a ride CSV from an athlete zip, with fixed column types."""

from __future__ import annotations

import zipfile
from pathlib import Path

import polars as pl


CSV_SCHEMA_OVERRIDES = {
    "secs": pl.Float64,
    "km": pl.Float64,
    "power": pl.Float64,
    "hr": pl.Float64,
    "cad": pl.Float64,
    "alt": pl.Float64,
}
EXPECTED_READ_ERRORS = (
    pl.exceptions.ComputeError,
    pl.exceptions.NoDataError,
    zipfile.BadZipFile,
)


def read_csv_from_zip(zip_path: Path, csv_name: str) -> pl.DataFrame:
    with zipfile.ZipFile(zip_path, "r") as zf:
        with zf.open(csv_name) as f:
            return pl.read_csv(f, schema_overrides=CSV_SCHEMA_OVERRIDES)
