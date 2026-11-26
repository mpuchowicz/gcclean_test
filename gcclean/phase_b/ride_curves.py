"""ride_curves -- the per-athlete curve read and the ride-AY coverage check shared by the
ride-characterization rules (step_15a, step_15b, step_15c), and the vocabulary of the
modelled-curve source labels.

# Failure modes this code guards against (each would otherwise give a plausible-looking wrong value):
# - An athlete curve with a missing or extra anchor read as complete.
#   Handling: athlete_curve RAISES unless the athlete has N_DATA_REGION_ANCHORS rows.
# - A cohort AY with no rides missing from the per-ride deposit.
#   Handling: check_ride_ay_coverage RAISES unless the ride AY set equals the cohort.
# - A modelled-curve source label spelled differently by its writer (step 15a) and its
#   readers (step 15b, the verifier). Handling: the labels are defined here
#   once and imported by all.
"""
from __future__ import annotations

import numpy as np
import polars as pl

from gcclean.phase_b.config import N_DATA_REGION_ANCHORS

# Source of each modelled-curve value: the monotone-QP reconstruction, or that value moved
# by the strict-decrease tie-break.
CURVE_SOURCE = "fpca_monotone"
CURVE_SOURCE_NUDGED = "fpca_monotone_nudged"


def athlete_curve(per_ath: pl.DataFrame, aid: str) -> tuple[np.ndarray, np.ndarray]:
    """(duration_s as int, mmp_wkg) of one athlete's 28-anchor mean curve, sorted by
    duration. RAISES unless the athlete has N_DATA_REGION_ANCHORS anchors."""
    sub = per_ath.filter(pl.col("athlete_id") == aid).sort("duration_s")
    durs = sub["duration_s"].to_numpy().astype(int)
    vals = sub["mmp_wkg"].to_numpy()
    if durs.shape[0] != N_DATA_REGION_ANCHORS:
        raise ValueError(f"athlete {aid} has {durs.shape[0]} anchors, "
                         f"expected {N_DATA_REGION_ANCHORS}")
    return durs, vals


def check_ride_ay_coverage(ride_ays: pl.DataFrame, cohort_ays: pl.DataFrame) -> None:
    """RAISE unless the (athlete_id, year) set behind the per-ride deposit equals the
    cohort's, membership both ways, and the cohort repeats no AY. A cohort AY with no rides
    would otherwise be absent from per_ride_metrics while step 15b's AY denominators count
    it."""
    key = ["athlete_id", "year"]
    behind = ride_ays.select(key).unique()
    want = cohort_ays.select(key).unique()
    n_extra = behind.join(want, on=key, how="anti").height
    absent = want.join(behind, on=key, how="anti")
    n_repeat = cohort_ays.height - want.height
    if n_extra or absent.height or n_repeat:
        raise ValueError(f"per-ride AYs differ from the cohort: {n_extra} not in the cohort, "
                         f"{absent.height} cohort AY(s) with no rides (e.g. "
                         f"{absent.sort(key).head(3).to_dicts()}), {n_repeat} repeated "
                         f"cohort row(s)")
