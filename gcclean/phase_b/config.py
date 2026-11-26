"""Phase B's fixed values: the strata, the 28-anchor grid, the FPCA and OmPD settings, the
percentile-table rules, the deposit-invariant tolerance and the cumulative-curve grid. Each is
used as written; none is tuned at run time."""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Stratification
# ---------------------------------------------------------------------------
STRATA = ("pooled", "male", "female")

# ---------------------------------------------------------------------------
# Canonical grid (declared in phase A; the values phase B checks against)
# ---------------------------------------------------------------------------
# 28 measured data-region anchors on [1 s, T_JOIN_S]; the last is T_JOIN_S.
DATA_REGION_ANCHORS_S = (1, 2, 3, 4, 5, 7, 9, 12, 15, 20, 25, 30, 35, 45,
                         60, 90, 120, 180, 300, 420, 600, 900, 1200, 1800,
                         2700, 3600, 5400, 7200)
N_DATA_REGION_ANCHORS = 28
if len(DATA_REGION_ANCHORS_S) != N_DATA_REGION_ANCHORS or (
        list(DATA_REGION_ANCHORS_S) != sorted(set(DATA_REGION_ANCHORS_S))):
    raise ValueError("DATA_REGION_ANCHORS_S disagrees with N_DATA_REGION_ANCHORS "
                     "or is not strictly increasing")
# The longest anchor (s): 2 h. Step 15c places a second below an athlete's 2 h power by
# its fraction of that power; no duration beyond T_JOIN_S is estimated.
T_JOIN_S = 7200.0

# ---------------------------------------------------------------------------
# FPCA (step 07) and its consumers
# ---------------------------------------------------------------------------
# CLARABEL tolerance for the per-curve monotone-projection QP, read by the shared kernel
# gcclean.phase_b.method2_fpca.solve_monotone_projection. Tightened from the solver
# default so the QP-projected scores are deterministic across reruns.
QP_SOLVER_TOL = 1e-10

# Components fit and persisted (FPC4 is diagnostic headroom for figures).
N_COMPONENTS = 4


# Model order, fixed at 3 (the Puchowicz & Skiba 2025 reporting level). Every model
# consumer (reference percentiles step 08, the FPCA-modelled curves of step 15a) works at
# K = K_FPC_MODEL. Cumulative variance at K is reported beside the common 95% threshold
# in fpca_variance_explained.parquet; nothing halts on it.
K_FPC_MODEL = 3

# ---------------------------------------------------------------------------
# Ride characterization (steps 15a, 15b, 15c)
# ---------------------------------------------------------------------------
# Minimum separation (W/kg) between adjacent anchors of an athlete's FPCA-modelled curve. Where
# the monotone-QP reconstruction has exactly equal adjacent anchors, a power would map to a
# span of durations in step 15c; a tiny deterministic nudge (v[i] = min(v[i], v[i-1] - eps))
# makes the curve strictly decreasing. eps is far below measurement resolution.
CURVE_MIN_SEP_WKG = 1e-6

# ---------------------------------------------------------------------------
# Reference percentile tables (steps 08 and 10)
# ---------------------------------------------------------------------------
# Minimum number of athletes behind a published percentile cell; below it the cell is
# null (percentile_table(min_n=...)).
PERCENTILE_MIN_N_USED = 20

# Per-percentile tail support: p is published only if n_used * min(p, 1 - p) >= this,
# so no percentile is read off beyond the extreme order statistic. Applied by
# gcclean.phase_b.percentile_table.percentile_table by default.
PERCENTILE_MIN_TAIL_COUNT = 1.0

# ---------------------------------------------------------------------------
# Deposit invariants (gcclean.phase_b.deposit_invariants)
# ---------------------------------------------------------------------------
# Largest allowed |mean of per-athlete fitted OmPD curves - mean MMP| at any data-region
# anchor, relative to the mean MMP there (step 09). Above it the mean fitted curve no
# longer describes the population mean.
STEP22_MAX_REL_GAP_TOL = 0.10

# ---------------------------------------------------------------------------
# Athlete-relative cumulative curves (step 15c)
# ---------------------------------------------------------------------------
# Duration segment (1 s to 2 h): uniform log10-duration spacing, merged with the 28
# anchors; fine against the anchor spacing (>= 0.06 log10 s from 15 s up), so the grid
# itself never shapes the curve.
CUMULATIVE_GRID_STEP_LOG10 = 0.005
# Fraction segment (below the athlete's 2 h power): steps of fraction of that power, 1 to 0.
CUMULATIVE_FRACTION_STEP = 0.005
# A season's cumulative share must end at 1 within this: float64 sums of <= ~1e7 terms.
CUMULATIVE_SHARE_END_TOL = 1e-9
