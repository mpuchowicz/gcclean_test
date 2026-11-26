"""Phase A's fixed values: the strata, the canonical 28-anchor grid and the deposit-invariant
tolerances. Each is used as written; none is tuned at run time."""

from __future__ import annotations

from pathlib import Path

# The native GCOD durations (the Puchowicz & Skiba 2025 replication grid), step 01's MMP grid.
# Shipped in this repo and read only if its bytes match the pin.
NATIVE_DURATIONS_PATH = Path(__file__).resolve().parent / "inputs" / "native_gcod_durations.npy"
NATIVE_DURATIONS_SHA256 = "0bd9407f16553e7de652e820fa0beecceffe177e4f40359987543f0b2cd31b2b"

# Build outputs phase A reads (relative to the build folder): the cut ledger, the GCOD-native
# MMP and the floor summary, plus the ride -> activity map.
TK_AY_TERMINAL = "tk_ay/12_final_recheck.parquet"
GCOD_MMP = "ride_json_power_mmp.parquet"
FLOOR_SUMMARY = "mean_floor_gate_summary.json"

STRATA = ("pooled", "male", "female")

# Canonical 28-anchor grid (step 04). A fixed, human-readable grid, declared here and not
# computed from the curve, so it does not move when the cohort changes. Below 15 s the anchors
# are whole seconds; from 20 s up they are round durations riders target, spaced evenly on the
# pooled mean curve. Every anchor carries measured MMP; the last is T_JOIN_S, the inclusion
# boundary.
DATA_REGION_ANCHORS_S = (1, 2, 3, 4, 5, 7, 9, 12, 15, 20, 25, 30, 35, 45,
                         60, 90, 120, 180, 300, 420, 600, 900, 1200, 1800,
                         2700, 3600, 5400, 7200)
N_DATA_REGION_ANCHORS = 28
if (len(DATA_REGION_ANCHORS_S) != N_DATA_REGION_ANCHORS
        or list(DATA_REGION_ANCHORS_S) != sorted(set(DATA_REGION_ANCHORS_S))):
    raise ValueError("DATA_REGION_ANCHORS_S disagrees with N_DATA_REGION_ANCHORS "
                     "or is not strictly increasing")

# The longest anchor (s): 2 h, the inclusion boundary.
T_JOIN_S = 7200.0


