"""tbl_19a_cohort_flow.py -- the manuscript's cohort-flow table (cohort_flow_table.md).

Reports step 19a's cohort_flow_table and makes no number: each row's label and
counts are formatted as they are deposited, in deposit (execution) order. A removal of 0
shows as a dash; any other removal shows with a minus sign; a null removal refuses.

`present(frames, out_dir)` reads through TableRun (gcclean.presentation.table_io) and writes
cohort_flow_table.md into out_dir.
"""
from __future__ import annotations

import io
from pathlib import Path

import polars as pl

from gcclean.presentation import table_io
from gcclean.presentation.table_io import TableRun

PROJECT = Path(__file__).resolve().parents[2]
TABLE = "tbl_19a"
OUT_NAME = "cohort_flow_table.md"
SOURCES = {"flow": "outputs/cohort_flow_table.parquet"}
NONE_REMOVED = "\u2014"   # shown when a stage removed nothing
MINUS = "\u2212"          # typographic minus for a removal count


def removal(value) -> str:
    """A removal count as shown: a dash for 0, a minus sign otherwise. A null count is
    not a 0 and refuses."""
    if value is None:
        raise ValueError("cohort_flow_table carries a null removal count")
    return NONE_REMOVED if value == 0 else f"{MINUS}{value:,}"


def render(flow: pl.DataFrame) -> str:
    md_lines = [
        "| Stage | AYs remaining | AYs removed | Athletes remaining | Athletes removed |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in flow.iter_rows(named=True):
        removed_ays_str = removal(row["removed_ays"])
        removed_aths_str = removal(row["removed_athletes"])
        md_lines.append(
            f"| {row['label']} "
            f"| {row['n_ays']:,} "
            f"| {removed_ays_str} "
            f"| {row['n_athletes']:,} "
            f"| {removed_aths_str} |"
        )
    return "\n".join(md_lines) + "\n"


def main() -> None:
    run = TableRun(PROJECT, TABLE)
    flow = pl.read_parquet(io.BytesIO(run.read(SOURCES["flow"])))
    run.write(OUT_NAME, render(flow))


def present(frames: dict, out_dir: Path) -> None:
    """Write this table from `frames` ("<source>:outputs/<file>" -> DataFrame) into out_dir."""
    with table_io.session(frames, out_dir, Path(__file__).resolve().parent / "contracts",
                          "phase_a"):
        main()

if __name__ == "__main__":
    main()
