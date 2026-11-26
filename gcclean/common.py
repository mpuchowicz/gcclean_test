"""Shared helpers: the halt used everywhere the data is not as expected, and the deposit layout."""

from __future__ import annotations

import polars as pl


class DataHalt(RuntimeError):
    """The input is not what this code was written for. The build stops rather than guess."""


def halt(reason: str) -> None:
    raise DataHalt(reason)


def require_schema(df: pl.DataFrame, schema: dict, name: str) -> None:
    """Stop unless the frame has exactly these columns with these types."""
    got = dict(df.schema)
    if got != schema:
        halt(f"{name}: schema {got} is not the expected {schema}")


# The deposit's layout under <out>/data: one folder per table, in GoldenCheetah OpenData's form.
# The 1 Hz table is Hive-partitioned by athlete_id (also kept as a column).
DEPOSIT_TABLES = ("athletes", "athlete_years", "activities", "manifest")
TIMESERIES = "timeseries"
TIMESERIES_GLOB = f"{TIMESERIES}/athlete_id=*/part.parquet"


def deposit_table(data, table: str):
    """The path of one deposited table, <data>/<table>/<table>.parquet, with its folder made so
    every writer of the table can write it."""
    if table not in DEPOSIT_TABLES:
        halt(f"{table!r} is not a deposited table {DEPOSIT_TABLES}")
    path = data / table / f"{table}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def timeseries_part(data, athlete_id: str):
    """The path of one athlete's 1 Hz partition: <data>/timeseries/athlete_id=<id>/part.parquet."""
    return data / TIMESERIES / f"athlete_id={athlete_id}" / "part.parquet"
