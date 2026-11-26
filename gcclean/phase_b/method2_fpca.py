"""Method 2 -- constrained-score QP FPCA on a standard skfda basis: a pooled FPCA basis is
fitted unconstrained, and each curve is scored by a QP that keeps its reconstruction
monotone non-increasing in duration.

The per-curve QP solves at tightened CLARABEL tolerances (`tol_gap_abs/rel/feas = 1e-10`, from
`config.QP_SOLVER_TOL`) for cross-rerun determinism. Each curve's score is the solution of a
CONVEX QP (a single unique optimum).

What the monotone constraint costs relative to the unconstrained inner-product scores in the
same trapezoid metric (RMSE inflation, out-of-sample residuals, FPC-score cross-correlations
and the FPC2-FPC3 coupling) is measured in a separate validation of the method, not in this
package. Variance fractions are grid-, cohort- and metric-dependent and are shown beside
Puchowicz & Skiba 2025 as context, not compared.

Production scores one curve per athlete, the athlete mean curve; the code is unit-agnostic,
and ``n_ay`` names the number of curves passed in.

Interface:
    fit(log_matrix, log_durations) -> self
    transform(log_matrix, K)       -> scores (n_curves, K) via one QP per curve
    reconstruct(scores, K)         -> reconstructions in log10(W/kg)
    violations(recons)             -> monotonicity violation count per row

# Failure modes this code guards against (each would otherwise give a plausible-looking wrong value):
# - Per-curve QP score status (status field).
#   Handling: solve_monotone_projection RAISES on s.value is None AND on any
#   status outside ACCEPTED_QP_STATUSES = {optimal, optimal_inaccurate}
#   (user_limit / infeasible_inaccurate etc. that still return a value are
#   not kept). optimal_inaccurate is kept and
#   surfaced via score_status (step 08 discloses n_nonoptimal), alongside
#   monotone_constraint_bound, so a projected / inaccurate solve is not
#   treated as clean. Default (return_diagnostics=False) drops them --
#   the only production caller (step 07) sets return_diagnostics=True.
# - Constraint-active score is a PROJECTION onto the constraint set,
#   not the inner-product score.
#   Handling: monotone_constraint_bound flags it; step 08 discloses
#   n_bound_pinned per published cell.
# - monotone_constraint_bound decided from an absolute dual threshold. The dual's scale
#   moves with the weights and the residual size, so a fixed threshold is not a units-free
#   test.
#   Handling: the flag is decided from the PRIMAL: bound iff the QP solution
#   departs from the closed-form unconstrained score
#   s_free = (Phi^T W Phi)^-1 Phi^T W (y - mu) by more than QP_FREE_DEPART_TOL
#   (max abs, score units), or some adjacent-anchor slack of the solution is
#   <= QP_PRIMAL_SLACK_TOL (log10 W/kg). The dual is kept as a cross-check
#   mapped into score units via KKT stationarity
#   (s - s_free = (Phi^T W Phi)^-1 Phi^T D^T lambda / 2); on an 'optimal' solve
#   a stationarity residual above QP_KKT_STATIONARITY_TOL RAISES (primal and
#   dual disagree). On 'optimal_inaccurate' the flag is None (unknown), never a
#   bool: an inaccurate solve's primal/dual cannot certify either answer.
# - FPCA metric: skfda's default Simpson weights alternate by anchor parity on
#   the uneven 28-anchor log grid (0.053 vs 0.34), so under them the basis and the
#   scoring QP would weight anchors by their parity, not their spacing.
#   Handling: quadrature_weights() returns TRAPEZOID weights (the rule
#   fdapace, the Puchowicz & Skiba 2025 benchmark, uses); fit() passes them to skfda's
#   FPCA explicitly (constructor `_weights`); the scoring QP uses the same vector.
# - A "skfda fitted under these weights" check that cannot fail (vacuous guard):
#   skfda stores fpca._weights verbatim, so comparing it with the array just passed
#   in says nothing about the fitted components.
#   Handling: fit() calls check_trapezoid_orthonormal on the FITTED components:
#   RAISES unless max|Phi W Phi^T - I| <= FPCA_ORTHONORMALITY_TOL (1e-10) under
#   the trapezoid weights. Components fitted under skfda's default Simpson rule
#   miss by ~0.24 on the production grid, so a skfda change that drops or alters
#   the weights fails loudly.
# - Two copies of the QP drifting apart.
#   Handling: the QP is the single shared kernel solve_monotone_projection (below),
#   called by this transform (step 07's scoring) and by step 15a's per-athlete modelled
#   curve, so the two cannot drift in objective, constraint or dual read. This module
#   reads only QP_SOLVER_TOL from config; the bound-decision tolerances
#   (QP_FREE_DEPART_TOL, QP_PRIMAL_SLACK_TOL, QP_KKT_STATIONARITY_TOL) and
#   FPCA_ORTHONORMALITY_TOL are defined here, beside the code they govern.
"""
from __future__ import annotations

from dataclasses import dataclass

import cvxpy as cp
import numpy as np
from skfda.preprocessing.dim_reduction import FPCA
from skfda.representation import FDataGrid

from gcclean.phase_b.config import QP_SOLVER_TOL  # the one config value this module reads

# Solver statuses whose solution is kept. Anything else
# that still returns a primal (user_limit, infeasible_inaccurate,
# unbounded_inaccurate, ...) RAISES rather than being deposited as a score.
ACCEPTED_QP_STATUSES: frozenset[str] = frozenset({"optimal", "optimal_inaccurate"})

# Primal monotone_constraint_bound rule. Calibrated on
# synthetic curves over the production 28-anchor grid at QP_SOLVER_TOL = 1e-10:
# constraint-free solves depart from the closed form by <= ~1e-8 (score units) and
# keep every adjacent slack >= ~4e-4 (log10 W/kg); constraint-active solves depart by
# >= ~1e-5 and leave an active slack <= ~1e-6; the KKT stationarity residual is
# ~1e-11. Each tolerance sits between those populations with >= ~1 decade margin.
QP_FREE_DEPART_TOL: float = 1e-6        # max |s_qp - s_free|, score units
QP_PRIMAL_SLACK_TOL: float = 1e-5       # min_j (recon_j - recon_{j+1}), log10 W/kg
QP_KKT_STATIONARITY_TOL: float = 1e-7   # max |(s - s_free) - G^-1 Phi^T D^T lam / 2|

# Post-fit metric check: the fitted components must be
# orthonormal under the trapezoid weights, max|Phi W Phi^T - I| <= this. Observed
# ~2e-15 under trapezoid and ~0.24 under skfda's Simpson default on the production
# 28-anchor grid, so the tolerance separates the two by > 5 decades each way.
FPCA_ORTHONORMALITY_TOL: float = 1e-10


def quadrature_weights(log_durations: np.ndarray) -> np.ndarray:
    """Per-anchor TRAPEZOID integration weights of the L2(log10 t) inner product the
    FPCA basis is fitted in and the scoring QP minimises:

        w_0 = (x_1 - x_0)/2,  w_j = (x_{j+1} - x_{j-1})/2,  w_last = (x_last - x_prev)/2

    The trapezoid rule is the one fdapace uses (the Puchowicz & Skiba 2025 benchmark's
    numerical-integration scores).
    skfda's FPCA default is Simpson's rule on the identity, whose weights alternate by
    anchor parity on this uneven grid (0.053 vs 0.34) -- weighting anchors by their
    index parity, not their spacing -- so ``fit`` passes these weights to skfda
    explicitly and checks (check_trapezoid_orthonormal) that the fitted basis is
    orthonormal under them. The components are then
    orthonormal under this weighting (Phi^T W Phi = I), and with the constraint
    inactive the scoring QP's solution is the inner-product score Phi^T W (y - mu).

    Raises ``ValueError`` unless the grid is 1-D, has >= 2 points and is strictly
    ascending (trapezoid weights are then strictly positive)."""
    x = np.asarray(log_durations, dtype=float)
    if x.ndim != 1 or x.shape[0] < 2 or not np.all(np.diff(x) > 0):
        raise ValueError(
            f"quadrature_weights needs a strictly ascending 1-D grid of >= 2 points; "
            f"got shape {x.shape}")
    w = np.empty_like(x)
    w[0] = (x[1] - x[0]) / 2.0
    w[-1] = (x[-1] - x[-2]) / 2.0
    w[1:-1] = (x[2:] - x[:-2]) / 2.0
    if not np.all(w > 0):  # GUARD: unreachable on an ascending grid; kept loud
        raise ValueError(f"non-positive quadrature weight(s) on the FPCA grid: {w}")
    return w


def check_trapezoid_orthonormal(components: np.ndarray, log_durations: np.ndarray) -> float:
    """Return max|Phi W Phi^T - I| for the (K, n_knots) components under the trapezoid
    weights of ``log_durations``; RAISES RuntimeError if it exceeds
    FPCA_ORTHONORMALITY_TOL (the basis is not orthonormal in the metric the scoring QP
    uses, e.g. skfda fitted it under Simpson weights)."""
    phi = np.asarray(components, dtype=float)
    w = quadrature_weights(log_durations)
    if phi.ndim != 2 or phi.shape[1] != w.shape[0]:
        raise ValueError(f"components shape {phi.shape} does not match the grid ({w.shape[0]})")
    err = float(np.max(np.abs(phi @ (w[:, None] * phi.T) - np.eye(phi.shape[0]))))
    if not np.isfinite(err) or err > FPCA_ORTHONORMALITY_TOL:
        raise RuntimeError(
            f"FPCA components are not orthonormal under the trapezoid metric: "
            f"max|Phi W Phi^T - I| = {err:.3e} > FPCA_ORTHONORMALITY_TOL="
            f"{FPCA_ORTHONORMALITY_TOL:g}. skfda did not fit the basis under "
            f"quadrature_weights(), so the scoring QP metric would not match the basis "
            f"metric and the free scores would not be inner-product scores.")
    return err


def solve_monotone_projection(
    log_target: np.ndarray,
    mean_log10: np.ndarray,
    Phi: np.ndarray,
    weights: np.ndarray,
    qp_solver: str = "CLARABEL",
) -> tuple[np.ndarray, str, bool | None]:
    """Canonical monotone-projected weighted least-squares QP shared by step 07's
    per-athlete scoring (``ConstrainedScoreFPCA.transform``) and step 15a's per-athlete
    modelled curve.

        minimize  sum_j weights_j * (mean_log10 + Phi @ s - log_target)_j^2
        s.t.      recon[:-1] >= recon[1:]   (monotone non-increasing in log10 W/kg)

    ``weights`` are the FPCA grid's trapezoid quadrature weights
    (``quadrature_weights``), the metric the basis is orthonormal in. With the
    constraint inactive the solution is exactly the closed-form score
    s_free = (Phi^T W Phi)^-1 Phi^T W (y - mu), which is Phi^T W (y - mu) for the
    orthonormal basis.

    Single source of the QP so the two consumers cannot drift in objective,
    constraint direction, solver, or bound rule.

    Tight CLARABEL tolerances (``config.QP_SOLVER_TOL``) make the solution
    deterministic across reruns; the convex QP has a single unique optimum.

    Returns ``(scores, status, monotone_constraint_bound)``:
      - ``scores`` (K,): the QP solution ``s`` (K = ``Phi.shape[1]``).
      - ``status``: the cvxpy solver status, always one of
        ``ACCEPTED_QP_STATUSES`` ("optimal" / "optimal_inaccurate").
      - ``monotone_constraint_bound``, decided from the
        PRIMAL: True iff ``max|s - s_free| > QP_FREE_DEPART_TOL`` (the solution is
        a projection, not the free score) or some adjacent slack
        ``recon_j - recon_{j+1} <= QP_PRIMAL_SLACK_TOL`` (the solution sits on the
        constraint boundary); False otherwise. ``None`` on an
        ``optimal_inaccurate`` solve: neither answer is certified there.

    Dual cross-check: on an "optimal" solve the monotonicity dual lambda, mapped into
    score units through KKT stationarity, must reproduce the primal departure,
    ``max|(s - s_free) - (Phi^T W Phi)^-1 Phi^T D^T lambda / 2| <=
    QP_KKT_STATIONARITY_TOL`` (D = adjacent-difference operator); otherwise RAISES
    (primal and dual disagree, so neither bound answer can be trusted).

    Raises ``RuntimeError`` if the QP returns no primal (``s.value is None``), if
    its status is outside ``ACCEPTED_QP_STATUSES``, if it
    returns no dual for the monotonicity constraint, or on the stationarity
    disagreement above. Raises ``ValueError`` on non-positive / mis-shaped weights or
    a (near) rank-deficient basis (cond(Phi^T W Phi) > 1e10), for which s_free and
    the bound rule are undefined.
    """
    weights = np.asarray(weights, dtype=float)
    if weights.shape != (Phi.shape[0],) or not np.all(weights > 0):
        raise ValueError(
            f"weights must be ({Phi.shape[0]},) and strictly positive; got "
            f"shape {weights.shape}")
    G = Phi.T @ (weights[:, None] * Phi)
    if not np.isfinite(np.linalg.cond(G)) or np.linalg.cond(G) > 1e10:
        raise ValueError(
            "solve_monotone_projection: Phi is (near) rank-deficient in the weighted "
            "metric (cond(Phi^T W Phi) > 1e10); the free score s_free and hence "
            "monotone_constraint_bound are undefined. The FPCA basis is orthonormal "
            "(cond = 1), so this means a malformed basis was passed.")
    s = cp.Variable(Phi.shape[1])
    recon = mean_log10 + Phi @ s
    obj = cp.sum_squares(cp.multiply(np.sqrt(weights), recon - log_target))
    constraints = [recon[:-1] >= recon[1:]]
    prob = cp.Problem(cp.Minimize(obj), constraints)
    prob.solve(
        solver=qp_solver,
        tol_gap_abs=QP_SOLVER_TOL,
        tol_gap_rel=QP_SOLVER_TOL,
        tol_feas=QP_SOLVER_TOL,
    )
    if s.value is None:
        raise RuntimeError(
            f"monotone-projection QP did not converge (status={prob.status})"
        )
    status = str(prob.status)
    if status not in ACCEPTED_QP_STATUSES:
        raise RuntimeError(
            f"monotone-projection QP returned a solution with status "
            f"{prob.status!r}, outside {sorted(ACCEPTED_QP_STATUSES)}; the value is "
            f"not a trustworthy optimum and will not be deposited as a score."
        )
    dual = constraints[0].dual_value
    if dual is None:
        raise RuntimeError(
            f"monotone-projection QP solved (status={prob.status}) but returned no "
            f"dual for the monotonicity constraint; the primal/dual cross-check "
            f"cannot run and monotone_constraint_bound will not be defaulted."
        )
    scores = np.asarray(s.value, dtype=float)
    if status != "optimal":
        # optimal_inaccurate: primal and dual are not certified to tolerance, so the
        # bound flag is unknown (None), never a guessed bool.
        return scores, status, None

    mu = np.asarray(mean_log10, dtype=float)
    s_free = np.linalg.solve(G, Phi.T @ (weights * (np.asarray(log_target, float) - mu)))
    depart = scores - s_free
    recon_v = mu + Phi @ scores
    min_slack = float(np.min(recon_v[:-1] - recon_v[1:]))
    # Dual cross-check in score units (KKT stationarity of the weighted objective).
    lam = np.asarray(dual, dtype=float).reshape(-1)
    d_t_lam = np.zeros(Phi.shape[0])
    d_t_lam[:-1] += lam
    d_t_lam[1:] -= lam
    dual_shift = np.linalg.solve(G, Phi.T @ d_t_lam) / 2.0
    kkt_resid = float(np.max(np.abs(depart - dual_shift)))
    if kkt_resid > QP_KKT_STATIONARITY_TOL:
        raise RuntimeError(
            f"monotone-projection QP primal/dual disagreement: KKT stationarity "
            f"residual {kkt_resid:.3e} > QP_KKT_STATIONARITY_TOL="
            f"{QP_KKT_STATIONARITY_TOL:g} (primal departure "
            f"{float(np.max(np.abs(depart))):.3e}, dual-implied departure "
            f"{float(np.max(np.abs(dual_shift))):.3e}); monotone_constraint_bound "
            f"cannot be certified.")
    constraint_bound = bool(float(np.max(np.abs(depart))) > QP_FREE_DEPART_TOL
                            or min_slack <= QP_PRIMAL_SLACK_TOL)
    return scores, status, constraint_bound


@dataclass
class _FittedFPCA:
    mean: np.ndarray             # (n_knots,) — μ in log10(W/kg) space
    components: np.ndarray       # (K_max, n_knots) — orthonormal FPCs
    eigenvalues: np.ndarray      # (K_max,)
    variance_fraction: np.ndarray  # (K_max,)
    cumulative_fraction: np.ndarray  # (K_max,)
    log_durations: np.ndarray    # (n_knots,) — fit grid


class ConstrainedScoreFPCA:
    """Standard FPCA basis + per-curve monotone-constrained scores.

    Fit: pooled FPCA on log10(W/kg), unconstrained, via skfda. Basis
    stays orthonormal. Variance-explained per FPC reported from the
    unconstrained fit.

    Per-curve scoring: solve a K-variable QP that finds the L2-optimal
    monotone reconstruction in the standard FPCA basis, under the same
    trapezoid-weighted L2(log10 t) metric the basis is orthonormal in.
    Constraint: `recon[i] >= recon[i+1]` for i = 0 .. n_knots-2. Solver:
    CLARABEL via cvxpy.

    For curves that are already monotone enough that the
    constraint is inactive, the QP-projected scores recover the
    unconstrained inner-product scores to numerical precision.
    """

    def __init__(self, K_max: int = 5, qp_solver: str = "CLARABEL"):
        self.K_max = K_max
        self.qp_solver = qp_solver
        self._fit: _FittedFPCA | None = None

    def fit(
        self,
        log_matrix: np.ndarray,
        log_durations: np.ndarray,
    ) -> "ConstrainedScoreFPCA":
        if log_matrix.ndim != 2:
            raise ValueError(f"log_matrix must be 2D, got shape {log_matrix.shape}")
        n_ay, n_knots = log_matrix.shape
        if log_durations.shape != (n_knots,):
            raise ValueError(
                f"log_durations shape {log_durations.shape} != (n_knots={n_knots},)"
            )
        # The monotonicity constraint recon[:-1] >= recon[1:] enforces
        # non-increasing power only if the grid is ascending in duration.
        # A mis-sorted grid would silently enforce the wrong direction and
        # still converge.
        if not np.all(np.diff(np.asarray(log_durations, dtype=float)) > 0):
            raise ValueError(
                "log_durations must be strictly ascending; the monotonicity "
                "constraint assumes an ascending duration grid"
            )
        if n_ay < self.K_max + 1:
            raise ValueError(
                f"n_ay={n_ay} < K_max+1={self.K_max + 1}; need more curves"
            )

        fd = FDataGrid(log_matrix, grid_points=log_durations)
        # Trapezoid metric passed explicitly: skfda's
        # FPCA constructor takes the grid weights as `_weights` (skfda 0.x
        # _fpca.py: FPCA.__init__(..., _weights=None); None -> Simpson in _fit_grid).
        fpca = FPCA(n_components=self.K_max, _weights=quadrature_weights(log_durations))
        fpca.fit(fd)
        mean = np.asarray(fpca.mean_.data_matrix).reshape(n_knots)
        components = np.asarray(fpca.components_.data_matrix).reshape(
            self.K_max, n_knots
        )
        # The scoring QP re-derives the metric via quadrature_weights(); the fitted
        # basis must be orthonormal in exactly that metric.
        # Checked on the OUTPUT, not on fpca._weights (which skfda stores verbatim,
        # so comparing it could never fail).
        check_trapezoid_orthonormal(components, log_durations)
        eigenvalues = np.asarray(fpca.explained_variance_, dtype=float)
        var_frac = np.asarray(fpca.explained_variance_ratio_, dtype=float)
        cum_frac = np.cumsum(var_frac)

        self._fit = _FittedFPCA(
            mean=mean,
            components=components,
            eigenvalues=eigenvalues,
            variance_fraction=var_frac,
            cumulative_fraction=cum_frac,
            log_durations=log_durations.copy(),
        )
        return self

    def _check_fitted(self) -> _FittedFPCA:
        if self._fit is None:
            raise RuntimeError("must call .fit(...) before .transform / .reconstruct")
        return self._fit

    def transform(self, log_matrix: np.ndarray, K: int,
                  return_diagnostics: bool = False):
        """Constrained scores: (n_curves, K) array.

        Solves one QP per curve (one row of log_matrix). Constraint: monotone non-increasing on
        the data-region grid.

        With ``return_diagnostics=True`` returns
        ``(scores, score_status, monotone_constraint_bound)``:
          - ``score_status`` (n_curves,) object array of the cvxpy solver
            status per curve ("optimal" / "optimal_inaccurate"; any other status
            RAISES in solve_monotone_projection). Surfacing the status lets
            consumers filter out solves that are not fully optimal.
          - ``monotone_constraint_bound`` (n_curves,) OBJECT array of
            True / False / None: True where the
            solution departs from the closed-form free score or sits on the
            constraint boundary (primal rule in solve_monotone_projection) --
            a projection onto the constraint set; False =>
            scores equal the inner-product scores to numerical precision;
            None where the solve was optimal_inaccurate (unknown). Object dtype
            on purpose: never apply ``~`` / ``astype(bool)`` to it (None would
            silently become False); compare with ``is True`` / ``is False``.
        Raises if a QP returns no solution (s.value is None) or a status
        outside ACCEPTED_QP_STATUSES.
        """
        f = self._check_fitted()
        if not (1 <= K <= self.K_max):
            raise ValueError(f"K={K} outside [1, K_max={self.K_max}]")
        if log_matrix.shape[1] != f.mean.shape[0]:
            raise ValueError(
                f"log_matrix has {log_matrix.shape[1]} knots, "
                f"fit was on {f.mean.shape[0]}"
            )

        mu = f.mean
        Phi = f.components[:K].T   # (n_knots, K)
        w = quadrature_weights(f.log_durations)
        n_ay = log_matrix.shape[0]
        scores = np.empty((n_ay, K), dtype=float)
        score_status = np.empty(n_ay, dtype=object)
        constraint_bound = np.empty(n_ay, dtype=object)

        # The per-curve monotone-projection QP is the shared kernel
        # solve_monotone_projection (above), which step 15a's modelled curve also calls.
        # Tight CLARABEL tolerances (config.QP_SOLVER_TOL) keep the score deterministic
        # across reruns; at the solver defaults (~1e-8) near-degenerate active sets let it
        # halt at slightly different within-tolerance points.
        for i in range(n_ay):
            scores[i], score_status[i], constraint_bound[i] = solve_monotone_projection(
                log_matrix[i], mu, Phi, w, qp_solver=self.qp_solver
            )
        if return_diagnostics:
            return scores, score_status, constraint_bound
        return scores

    def reconstruct(self, scores: np.ndarray, K: int) -> np.ndarray:
        """Reconstruct log10(W/kg) curves: (n_curves, n_knots)."""
        f = self._check_fitted()
        if scores.ndim != 2 or scores.shape[1] != K:
            raise ValueError(
                f"scores shape {scores.shape} mismatched with K={K}"
            )
        Phi = f.components[:K]   # (K, n_knots)
        return f.mean[None, :] + scores @ Phi

    @staticmethod
    def violations(recons: np.ndarray) -> np.ndarray:
        """Count monotonicity violations per row (column-ascending grid)."""
        if recons.ndim != 2:
            raise ValueError(f"recons must be 2D, got {recons.shape}")
        diffs = np.diff(recons, axis=1)
        return (diffs > 0).sum(axis=1).astype(int)

    # ---- Persisted-state accessors ----------------------------------------

    @property
    def mean(self) -> np.ndarray:
        return self._check_fitted().mean

    @property
    def components(self) -> np.ndarray:
        return self._check_fitted().components

    @property
    def eigenvalues(self) -> np.ndarray:
        return self._check_fitted().eigenvalues

    @property
    def variance_fraction(self) -> np.ndarray:
        return self._check_fitted().variance_fraction

    @property
    def cumulative_fraction(self) -> np.ndarray:
        return self._check_fitted().cumulative_fraction
