"""The tables and figures, drawn from plain files: `python -m gcclean presentation --out <dir>`.

Each input named by a contract ("<source>:outputs/<file>") is read from <dir>/<source>/<file>
(phase_a, phase_b or build), and every table and figure is written into <dir>/presentation.
The same scripts take frames from any caller through their `present(frames, out_dir)`.
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

import polars as pl

from gcclean.common import halt
from gcclean.presentation import fig_io, table_io

HERE = Path(__file__).resolve().parent
MODULES = {
    "phase_a": ["tbl_19a_cohort_flow", "fig_04_canonical_grid", "step_16_cohort_mmp_figure",
                "step_19_cohort_flow_figure", "step_21_athlete_characteristics_figure"],
    "phase_b": ["tbl_13_v3_report", "fig_07_eigenfunctions", "fig_13_v3_param_range_overlay",
                "step_17_fpca_modes_figure", "step_18_cumulative_intensity_figure",
                "step_20_reference_percentile_figure", "step_22_ompd_figure",
                "step_23_fpca_figure"],
}


def needed_inputs() -> set[str]:
    """Every "<source>:outputs/<file>" the table and figure contracts read."""
    keys: set[str] = set()
    for phase in MODULES:
        contracts = HERE / phase / "contracts"
        keys |= fig_io.contract_inputs(contracts) | table_io.contract_inputs(contracts, phase)
    return keys


def plain_path(out: Path, key: str) -> Path:
    source, rel = key.split(":", 1)
    if not rel.startswith("outputs/"):
        halt(f"{key}: an input must be under outputs/")
    return out / source / rel[len("outputs/"):]


def load_frames(out: Path) -> dict[str, pl.DataFrame]:
    frames = {}
    for key in sorted(needed_inputs()):
        path = plain_path(out, key)
        if not path.is_file():
            halt(f"{key}: {path} not found")
        frames[key] = pl.read_parquet(path)
    return frames


def present_all(frames: dict[str, pl.DataFrame], dest: Path) -> list[str]:
    """Every table and figure from `frames` into `dest`; returns the module names drawn."""
    done = []
    for phase, names in MODULES.items():
        for name in names:
            importlib.import_module(f"gcclean.presentation.{phase}.{name}").present(frames, dest)
            done.append(f"{phase}.{name}")
    return done


def run(out: Path, dest: Path | None = None) -> None:
    # The scripts log labels such as W′; a cp1252 console cannot print them.
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    dest = dest or out / "presentation"
    for name in present_all(load_frames(out), dest):
        print(f"presentation: {name}", flush=True)
