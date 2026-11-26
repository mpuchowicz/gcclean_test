"""
Step 07 -- Pooled FPCA fit and scoring on the canonical 28-anchor grid (1 s to T_JOIN_S).

Fits a pooled FPCA on the athlete mean curves from phase A step 06 (one curve per
athlete), then scores those curves onto the basis with the
monotone-constrained QP (Method 2, the constrained-score FPCA in
gcclean.phase_b.method2_fpca). FPCA is fit on log10(mmp_wkg).

Pooled only: the female stratum is small; the pooled basis keeps male and female scores in
one coordinate system.

K: N_COMPONENTS = 4 are fit and persisted (FPC4 for diagnostic figures); K_FPC_MODEL = 3 is
the model every consumer reads. Cumulative variance at K is deposited beside the common 95%
threshold (COMMON_CUM_VAR_REFERENCE); nothing halts on it.

Metric: the basis is fitted, and every curve scored, in the trapezoid-weighted
L2(log10 t) metric (method2_fpca.quadrature_weights), so constraint-inactive scores equal
the inner-product scores and nest across K.

Dual solve: the QP is solved at K = K_FPC_MODEL (production, component_idx 0..2) and at
K = N_COMPONENTS (diagnostic, component_idx 3 = FPC4). Each row's `solved_at_k` records
which solve produced it. monotone_constraint_bound is decided from the primal and is null
exactly for optimal_inaccurate solves.

Sign convention: each eigenfunction's arbitrary SVD sign is pinned from its own
zero-crossing lobes (FPC1 up = whole curve, FPC2 up = sprint, FPC3 up = middle); basis and
scores flip together, so reconstructions are unchanged.

Inputs (READS): per_athlete_28anchor (phase A per_athlete_mmp_wkg_28anchor), grid (phase A
mmp_grid_canonical).

Outputs:
    fpca_basis                component, component_idx, anchor_idx, duration_s, value
                              (log10 W/kg; component "mean" carries component_idx -1)
    fpca_variance_explained   component_idx, n_curves_fit, eigenvalue, variance_fraction,
                              cumulative_fraction, common_threshold,
                              at_or_above_common_threshold
    fpc_scores_per_athlete    athlete_id, component_idx, score, score_status,
                              monotone_constraint_bound, solved_at_k, n_seasons

# Failure modes this code guards against (each would otherwise give a plausible-looking wrong value):
# - Missing anchor -> NaN in the FPCA input matrix.
#   Handling: the positivity guard checks non-finite AND <= 0 and RAISES.
# - Sign-ambiguous eigenfunctions.
#   Handling: canonical_fpc_signs pins each sign from its own lobes and RAISES when a model
#   component's zero-crossing count differs from its documented shape (0/1/2), or when
#   K_FPC_MODEL is not the 3 shapes it pins.
# - K = 3 scores truncated from a K = 4 solve.
#   Handling: the dual solve above; solved_at_k on every row.
# - Post-QP monotonicity violation at either K.
#   Handling: RAISES at K = K_FPC_MODEL and at K = N_COMPONENTS.
# - monotone_constraint_bound null / bool mismatch with score_status.
#   Handling: check_bound_status_consistency RAISES unless null iff optimal_inaccurate.
# - Scored set or per-athlete invariants broken.
#   Handling: deposit_invariants.check_athlete_scores RAISES before the frames are returned.
# - n_seasons missing, null or not one value per athlete.
#   Handling: athlete_n_seasons RAISES.
"""
from __future__ import annotations

import numpy as np
import polars as pl

from gcclean.phase_b.config import K_FPC_MODEL, N_COMPONENTS
from gcclean.phase_b.deposit_invariants import DepositInvariantError, check_athlete_scores
from gcclean.phase_b.method2_fpca import ConstrainedScoreFPCA

READS = {
    "per_athlete_28anchor": ["athlete_id", "duration_s", "mmp_wkg", "n_gap_s_best_window",
                             "n_seasons"],
    "grid": ["anchor_idx", "duration_s", "mmp_wkg_ref"],
}
OUTPUTS = {
    "fpca_basis": "outputs/fpca_basis.parquet",
    "fpca_variance_explained": "outputs/fpca_variance_explained.parquet",
    "fpc_scores_per_athlete": "outputs/fpc_scores_per_athlete.parquet",
}


COMMON_CUM_VAR_REFERENCE = 0.95  # comparison only; nothing halts on it


def _interior_sign_changes(phi: np.ndarray) -> list[int]:
    """Indices i where phi changes sign between anchor i and i+1 (ascending
    duration order). Zero-crossing LOCATIONS are sign-invariant, so this is
    stable under skfda's arbitrary SVD orientation."""
    s = np.sign(phi)
    return [i for i in range(len(phi) - 1) if s[i] * s[i + 1] < 0]


_EXPECTED_CROSSINGS = {0: 0, 1: 1, 2: 2}   # FPC1/FPC2/FPC3 model-component mode shapes
_CONVENTION_TEXT = {
    0: "positive FPC1 = whole curve up",
    1: "positive FPC2 = sprint up",
    2: "positive FPC3 = middle-power athlete up",
}


def canonical_fpc_signs(components: np.ndarray,
                        k_model: int = K_FPC_MODEL) -> np.ndarray:
    """Per-component +1/-1 that pins each eigenfunction's arbitrary SVD sign to
    a fixed physical convention, decided from its own zero-crossing lobes:

        FPC1 (0 crossings): positive => whole curve up   -> mean(phi) > 0
        FPC2 (1 crossing):  positive => sprint up         -> mean over the short
                            (pre-crossing) lobe > 0
        FPC3 (2 crossings): positive => middle up         -> mean over the lobe
                            BETWEEN the two crossings > 0
        FPC4+ (diagnostic): deterministic default         -> phi at the 1 s anchor > 0

    `components` is (K, n_anchors) in ascending-duration order. Returns a length-K
    array of +1.0 / -1.0. Flipping phi_c and negating score_c together leaves the
    reconstruction (mean + Phi.s) bit-identical.

    RAISES if a model component (c in {0,1,2}) has a crossing count other than its
    documented shape's, or if k_model is not the 3 shapes the rule pins. FPC4+ keep
    the 1 s anchor default with no assertion.
    """
    if k_model != len(_EXPECTED_CROSSINGS):
        raise RuntimeError(
            f"canonical_fpc_signs pins {len(_EXPECTED_CROSSINGS)} model shapes "
            f"(FPC1-FPC{len(_EXPECTED_CROSSINGS)}) but K_FPC_MODEL={k_model}; define "
            f"the sign rule for the new model order before re-running.")
    K = components.shape[0]
    if K < k_model:
        raise RuntimeError(f"{K} components < K_FPC_MODEL={k_model}")
    signs = np.ones(K, dtype=float)
    for c in range(K):
        phi = components[c]
        cross = _interior_sign_changes(phi)
        if c in _EXPECTED_CROSSINGS and len(cross) != _EXPECTED_CROSSINGS[c]:
            raise RuntimeError(
                f"FPC{c+1} model-component shape guard (F3): expected "
                f"{_EXPECTED_CROSSINGS[c]} interior zero-crossing(s) but found "
                f"{len(cross)}. The physical sign convention "
                f"('{_CONVENTION_TEXT[c]}') is decided from a shape-specific lobe "
                f"and is UNDEFINED for this mode shape, so the Methods interpretation "
                f"of FPC{c+1} no longer holds -- halting rather than pinning the sign "
                f"by an unrelated rule and silently mislabeling the deposit."
            )
        if c == 0:
            lobe = phi                                    # whole curve
        elif c == 1:
            end = (cross[0] + 1) if cross else len(phi)
            lobe = phi[:end]                              # sprint (short) lobe
        elif c == 2 and len(cross) >= 2:
            lobe = phi[cross[0] + 1: cross[1] + 1]        # middle lobe (between crossings)
        else:
            lobe = phi[:1]                                # diagnostic default: 1 s anchor
        if float(np.mean(lobe)) < 0.0:
            signs[c] = -1.0
    return signs


def check_bound_status_consistency(status: np.ndarray, bound: np.ndarray,
                                   label: str) -> None:
    """RAISE unless monotone_constraint_bound is None exactly where the solve was
    optimal_inaccurate and a bool elsewhere."""
    for st, b in zip(status, bound):
        if (b is None) != (st == "optimal_inaccurate") or (
                b is not None and not isinstance(b, (bool, np.bool_))):
            raise RuntimeError(
                f"[step_07] {label}: monotone_constraint_bound={b!r} with "
                f"score_status={st!r}; expected None iff optimal_inaccurate, else bool")


def _opt_bool(b) -> bool | None:
    """Deposit value for monotone_constraint_bound: None stays None (null), never
    coerced to False."""
    return None if b is None else bool(b)


def athlete_n_seasons(ath_long: pl.DataFrame) -> dict[str, int]:
    """athlete_id -> n_seasons from step 06's athlete mean curves. RAISES unless the
    column is present, non-null and one value per athlete."""
    if "n_seasons" not in ath_long.columns:
        raise ValueError("[step_07] per_athlete_mmp_wkg_28anchor has no n_seasons column")
    per = ath_long.group_by("athlete_id").agg(pl.col("n_seasons").n_unique().alias("k"),
                                              pl.col("n_seasons").first().alias("n"))
    if ath_long["n_seasons"].null_count() or per.filter(pl.col("k") != 1).height:
        raise ValueError("[step_07] n_seasons is null or not one value per athlete")
    return {str(a): int(n) for a, n in zip(per["athlete_id"].to_list(), per["n"].to_list())}


def long_to_matrix(
    long: pl.DataFrame,
    grid_durations: np.ndarray,
    group_cols: list[str],
) -> tuple[np.ndarray, pl.DataFrame]:
    """Pivot long-format MMP into a (n_groups, n_durations) matrix.

    Returns (matrix, key_frame) where key_frame has one row per group in
    the same order as the matrix rows. RAISES on a duplicated
    (group_cols + duration_s) key, which the pivot's "first" would silently drop.
    """
    key_cols = group_cols + ["duration_s"]
    n_dup = int(long.select(key_cols).is_duplicated().sum())
    if n_dup:
        raise ValueError(
            f"long_to_matrix: {n_dup} duplicated {tuple(key_cols)} key row(s); "
            f"the pivot's aggregate_function='first' would silently drop them"
        )
    wide = long.pivot(
        on="duration_s",
        index=group_cols,
        values="mmp_wkg",
        aggregate_function="first",
    )
    duration_cols = [str(int(d)) for d in grid_durations]
    missing = [c for c in duration_cols if c not in wide.columns]
    if missing:
        raise ValueError(f"missing duration columns in long input: {missing[:5]} ...")
    matrix = wide.select(duration_cols).to_numpy().astype(float)
    keys = wide.select(group_cols)
    return matrix, keys


def transform(inputs: dict) -> dict:
    grid = inputs["grid"].collect().sort("anchor_idx")
    durations = grid["duration_s"].to_numpy().astype(float)
    anchor_idx = grid["anchor_idx"].to_numpy().astype(int)
    log_durations = np.log10(durations)

    # Athlete mean curves: the fit and scoring input.
    ath_long = inputs["per_athlete_28anchor"].collect()
    ath_matrix, ath_keys = long_to_matrix(ath_long, durations, ["athlete_id"])

    # A NaN (a missing anchor surfacing as a null in the pivot) slips past a bare
    # `<= 0` check and would poison the whole basis via log10(NaN).
    if not np.all(np.isfinite(ath_matrix)) or np.any(ath_matrix <= 0):
        n_nan = int(np.sum(~np.isfinite(ath_matrix)))
        n_bad = int(np.sum(np.isfinite(ath_matrix) & (ath_matrix <= 0)))
        raise ValueError(
            f"athlete FPCA input has {n_nan} non-finite + {n_bad} non-positive "
            f"cells -- log10 undefined and a missing anchor would poison the basis")
    log_ath = np.log10(ath_matrix)

    # Fit FPCA in log10 W/kg space on the canonical grid (the class asserts an
    # ascending log_durations grid and the trapezoid metric).
    model = ConstrainedScoreFPCA(K_max=N_COMPONENTS, qp_solver="CLARABEL")
    model.fit(log_ath, log_durations)

    mean_function = model.mean
    components = model.components
    eigenvalues = model.eigenvalues
    var_frac = model.variance_fraction
    cum_frac = model.cumulative_fraction

    # Score: production solve at K = K_FPC_MODEL, diagnostic solve at K = N_COMPONENTS.
    scores_ath_k3, status_ath_k3, bound_ath_k3 = model.transform(
        log_ath, K=K_FPC_MODEL, return_diagnostics=True)
    n_viol_ath_k3 = int((ConstrainedScoreFPCA.violations(
        model.reconstruct(scores_ath_k3, K=K_FPC_MODEL)
    ) > 0).sum())
    scores_ath_k4, status_ath_k4, bound_ath_k4 = model.transform(
        log_ath, K=N_COMPONENTS, return_diagnostics=True)
    n_viol_ath_k4 = int((ConstrainedScoreFPCA.violations(
        model.reconstruct(scores_ath_k4, K=N_COMPONENTS)
    ) > 0).sum())

    for label, st, bd in (
        ("athlete K=3 (production)", status_ath_k3, bound_ath_k3),
        ("athlete K=4 (diagnostic)", status_ath_k4, bound_ath_k4),
    ):
        check_bound_status_consistency(st, bd, label)
    # The QP guarantees monotone reconstructions; the two solves are independent joint
    # QPs, so each is checked.
    if n_viol_ath_k4:
        raise RuntimeError(
            f"monotonicity violations after QP at K={N_COMPONENTS} "
            f"(athlete={n_viol_ath_k4}); "
            f"expected 0 -- QP contract broken"
        )
    if n_viol_ath_k3:
        raise RuntimeError(
            f"monotonicity violations after QP at K={K_FPC_MODEL} "
            f"(production model): athlete={n_viol_ath_k3}; "
            f"expected 0 -- QP contract broken at the truncation every "
            f"downstream consumer reads"
        )

    # Basis persistence indexes mean_function / components by position.
    _ki = [int(k) for k in anchor_idx]
    if _ki != list(range(len(_ki))):
        raise ValueError(
            f"anchor_idx must be dense 0..N-1 for positional basis indexing; "
            f"got {_ki[:6]}..."
        )

    # Canonical FPC sign convention: phi_c and score_c flip together.
    fpc_signs = canonical_fpc_signs(components)
    components = components * fpc_signs[:, None]
    scores_ath_k3 = scores_ath_k3 * fpc_signs[None, :K_FPC_MODEL]
    scores_ath_k4 = scores_ath_k4 * fpc_signs[None, :]

    basis_rows = []
    for k_i, d in zip(anchor_idx, durations):
        basis_rows.append({"component": "mean",
                           "component_idx": -1,
                           "anchor_idx": int(k_i),
                           "duration_s": int(d),
                           "value": float(mean_function[k_i])})
    for c in range(N_COMPONENTS):
        for k_i, d in zip(anchor_idx, durations):
            basis_rows.append({"component": f"FPC{c+1}",
                               "component_idx": c,
                               "anchor_idx": int(k_i),
                               "duration_s": int(d),
                               "value": float(components[c, k_i])})
    basis_df = pl.DataFrame(basis_rows, schema={
        "component":     pl.String,
        "component_idx": pl.Int64,
        "anchor_idx":    pl.Int64,
        "duration_s":    pl.Int64,
        "value":         pl.Float64,
    })

    var_df = pl.DataFrame({
        "component_idx":       list(range(N_COMPONENTS)),
        "n_curves_fit":        [int(log_ath.shape[0])] * N_COMPONENTS,
        "eigenvalue":          [float(x) for x in eigenvalues],
        "variance_fraction":   [float(x) for x in var_frac],
        "cumulative_fraction": [float(x) for x in cum_frac],
        "common_threshold":    [float(COMMON_CUM_VAR_REFERENCE)] * len(cum_frac),
        "at_or_above_common_threshold": [bool(x >= COMMON_CUM_VAR_REFERENCE) for x in cum_frac],
    })

    # Scores in long format: component_idx < K_FPC_MODEL from the K = 3 solve,
    # FPC4 from the K = 4 solve; solved_at_k records which.
    n_seasons_of = athlete_n_seasons(ath_long)
    ath_score_rows = []
    for i, aid in enumerate(ath_keys["athlete_id"].to_list()):
        for c in range(K_FPC_MODEL):
            ath_score_rows.append({
                "athlete_id":    str(aid),
                "component_idx": c,
                "score":         float(scores_ath_k3[i, c]),
                "score_status":  str(status_ath_k3[i]),
                "monotone_constraint_bound": _opt_bool(bound_ath_k3[i]),
                "solved_at_k":   K_FPC_MODEL,
                "n_seasons":     n_seasons_of[str(aid)],
            })
        for c in range(K_FPC_MODEL, N_COMPONENTS):
            ath_score_rows.append({
                "athlete_id":    str(aid),
                "component_idx": c,
                "score":         float(scores_ath_k4[i, c]),
                "score_status":  str(status_ath_k4[i]),
                "monotone_constraint_bound": _opt_bool(bound_ath_k4[i]),
                "solved_at_k":   N_COMPONENTS,
                "n_seasons":     n_seasons_of[str(aid)],
            })
    ath_scores_df = pl.DataFrame(ath_score_rows, schema={
        "athlete_id":    pl.String,
        "component_idx": pl.Int64,
        "score":         pl.Float64,
        "score_status":  pl.String,
        "monotone_constraint_bound": pl.Boolean,
        "solved_at_k":   pl.Int64,
        "n_seasons":     pl.Int64,
    })
    try:
        check_athlete_scores(ath_scores_df, ath_long)
    except DepositInvariantError as exc:
        raise SystemExit(f"\n[step_07] HALT: {exc}\n") from exc
    return {
        "fpca_basis": basis_df,
        "fpca_variance_explained": var_df,
        "fpc_scores_per_athlete": ath_scores_df,
    }
