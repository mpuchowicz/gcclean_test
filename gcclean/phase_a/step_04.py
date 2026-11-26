"""Step 04: the canonical 28-anchor grid, with a display-only reference power read off the
pooled clean mean curve (log10-linear)."""
from __future__ import annotations

import numpy as np
import polars as pl

from gcclean.phase_a.config import DATA_REGION_ANCHORS_S, N_DATA_REGION_ANCHORS, T_JOIN_S


def check_build_anchors(got, expected=DATA_REGION_ANCHORS_S) -> list[int]:
    """HALT (SystemExit) unless the build's `data_region_anchors_s` (a list of ints from
    its mean_floor_gate_summary.json) equals `expected` element for element. Returns it."""
    if not isinstance(got, list) or not all(isinstance(v, int) for v in got):
        raise SystemExit("\n[step_04] HALT: the build's floor summary carries no integer list "
                         f"`data_region_anchors_s` (got {got!r}).\n")
    if got != [int(v) for v in expected]:
        diff = sorted(set(got) ^ {int(v) for v in expected})
        raise SystemExit(
            f"\n[step_04] HALT: the build's data-region anchors ({len(got)}) differ from "
            f"DATA_REGION_ANCHORS_S ({len(expected)}); durations in one list only: {diff}. "
            f"The build's floor gate protected rides at its anchors; align config.py with "
            f"the build's config.DATA_REGION_ANCHORS_S.\n")
    return got


def run(pop_mean_clean: pl.DataFrame, floor_summary: dict) -> pl.DataFrame:
    # The build's anchors first: the floor gate protected rides at these anchors.
    if "data_region_anchors_s" not in floor_summary:
        raise SystemExit("\n[step_04] HALT: the floor summary has no data_region_anchors_s\n")
    check_build_anchors(floor_summary["data_region_anchors_s"])

    df = pop_mean_clean.filter(pl.col("stratum") == "pooled").sort("duration_s")
    d = df["duration_s"].to_numpy().astype(float)
    p = df["mmp_wkg_mean"].to_numpy().astype(float)

    anchor_d = np.array(DATA_REGION_ANCHORS_S, dtype=np.int64)
    if int(anchor_d[-1]) != int(T_JOIN_S) or anchor_d.size != N_DATA_REGION_ANCHORS:
        raise RuntimeError(
            f"[step_04] the grid has {anchor_d.size} anchors ending at {anchor_d[-1]} s; "
            f"expected {N_DATA_REGION_ANCHORS} ending at {int(T_JOIN_S)} s")
    if float(d.max()) < T_JOIN_S or float(d.min()) > anchor_d[0]:
        raise RuntimeError(
            f"[step_04] pooled mean curve spans {d.min():.0f}..{d.max():.0f} s; it must "
            f"cover [{anchor_d[0]}, {int(T_JOIN_S)}] s")
    # Reference power (display only): log10-linear on the pooled curve.
    anchor_p = np.interp(np.log10(anchor_d.astype(float)), np.log10(d), p)
    return pl.DataFrame({
        "anchor_idx":  list(range(anchor_d.size)),
        "duration_s":  anchor_d,
        "mmp_wkg_ref": anchor_p,
    }, schema={"anchor_idx": pl.Int64, "duration_s": pl.Int64, "mmp_wkg_ref": pl.Float64})
