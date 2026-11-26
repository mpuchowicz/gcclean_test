"""Omni-domain power-duration (OmPD) model — pure functions.

Reference: Puchowicz, Baker & Clarke (2020). Development and field
validation of an omni-domain power-duration model. Journal of Sports
Sciences, 38(7), 801–813. doi:10.1080/02640414.2020.1735609.

Model (Eq. 6):

    For t <= TCPmax:
        P(t) = (W' / t) * (1 - exp(-(Pmax - CP) * t / W')) + CP

    For t > TCPmax:
        P(t) = (W' / t) * (1 - exp(-(Pmax - CP) * t / W'))
                  + CP - A * ln(t / TCPmax)

Four free parameters in physiological units (W/kg, J/kg):
    Pmax  -- maximum sprint power
    W'    -- anaerobic work capacity
    CP    -- critical power
    A     -- rate of decline at long durations

TCPmax is fixed at 1800 s per the published exploratory choice.

This module exposes:
    OMPD_PARAM_NAMES     -- ("Pmax", "Wprime", "CP", "A")
    TCPMAX_S             -- 1800.0
    ompd_curve(t, ...)   -- evaluate the model
    fit_ompd(...)        -- monotonicity-constrained NLS fit (reparameterized
                            with positivity bounds; see fit_ompd docstring)
    ompd_fit_jacobian(...) -- analytic Jacobian of the model in the fit
                            variables [Pmax - CP, W', CP, A]
    jacobian_conditioning(...) -- singular values of the column-equilibrated
                            Jacobian over the FREE (not-at-limit) fit variables:
                            condition number + numerical rank
    standard_errors(...) -- pcov -> per-fit-variable SE and relative SE
    identifiability(...) -- combines both into the non_identifiable marker

Monotonicity policy: a power-duration curve must be
monotonically non-increasing in duration -- a hard physical requirement,
not a tunable threshold. The fit enforces it by construction via the
reparameterization Pmax = Pmax_above_cp + CP with positivity bounds
(Pmax_above_cp > 0, W' > 0, CP > 0, A >= 0); these forbid W'<0, A<0, and
Pmax<CP -- the parameter regions that produce a non-monotone curve -- so
the optimizer cannot reach them. Fits that land on a limit (e.g.
A=0, no measurable long-duration decline) are KEPT and flagged per
parameter -- `Pmax_at_limit` (Pmax - CP at its limit), `Wprime_at_limit`,
`CP_at_limit`, `A_at_limit` -- so any combination is representable;
downstream consumers filter on their own terms. The A >= 0 limit is kept
because A < 0 would make power rise with duration past TCPmax.

# Failure modes this code guards against (each would otherwise give a plausible-looking wrong value):
# - W' == 0 at model evaluation (defensive guard; the fit's bounds keep W' > 0).
#   Handling: ompd_curve RAISES ValueError; no flat-CP surrogate is
#   returned, so a degenerate fit cannot masquerade as a valid curve.
# - fit_status default (status field).
#   Handling: "ok" means solver convergence only; non-convergence /
#   unphysical params -> fit_status="failed:<reason>". The positivity
#   reparameterisation makes W'<0 / Pmax<CP / A<0 unreachable, not masked.
# - Boundary-pinned fit landing (A=0 / W'=eps) still fit_status="ok".
#   Handling: flagged per parameter via the four *_at_limit booleans
#   (disclosed, not excluded). Each fit variable has its OWN at-limit band on
#   its own physical scale: a variable is at its limit
#   when it lies within OMPD_AT_LIMIT_TOL[p] = OMPD_AT_LIMIT_REL_TOL (1e-3) x
#   OMPD_TYPICAL_SCALE[p] above its lower bound (Pmax - CP 0.01 W/kg, W' 0.2
#   J/kg, CP 0.004 W/kg, A 0.0006 W/kg). The former single absolute 1e-3 band
#   meant 0.0005% of a typical W' but 0.17% of a typical A. Downstream carries
#   n_bound_pinned per published cell, counted for that cell's own parameter.
# - Cross-parameter compensation: when ONE parameter is
#   pinned (e.g. A=0), its siblings (W', CP) absorb the misfit and are distorted
#   while their own *_at_limit markers stay False.
#   Handling: OmPDFit.any_at_limit lets downstream cells count fits with ANY
#   parameter on its limit (n_any_at_limit in Table C / descriptives / V3, step 13's
#   comparison with published values),
#   not only the cell's own parameter.
# - Rank-deficient / ill-conditioned fit reported as identifiable.
#   curve_fit's TRF covariance is an SVD pseudo-inverse: a
#   direction the data do not constrain at all (exact rank deficiency) gets
#   ZERO variance, so a pcov-only marker read it as perfectly determined.
#   Handling: identifiability() computes the ANALYTIC Jacobian at popt
#   (ompd_fit_jacobian), restricts it to the FREE (not-at-limit) fit variables,
#   scales each column to unit Euclidean norm (column equilibration) and takes
#   its singular values; non_identifiable=True when the numerical rank among
#   them is below their count, or when the condition number exceeds
#   OMPD_JAC_COND_CEILING (100). jac_cond, jac_rank_free and n_free_params are
#   deposited per fit. Pinned by synthetic rank-deficient probes (tiny W'
#   saturating the exponential, so Pmax - CP has no gradient; Pmax - CP ~ 0, so
#   W' has none).
# - Jacobian-conditioning leg that never fires: a leg
#   measuring cond on columns scaled by OMPD_TYPICAL_SCALE against a 1e4 ceiling
#   derived from curve_fit's ftol, a derivation that holds only on TRF's own
#   x_scale=1 geometry; observed values sat 90-300x below the ceiling, so it
#   never fired. A condition number depends on the column scaling, and every
#   fixed scaling (raw units: typical fits ~220; typical-scale: ~31) makes it
#   partly a statement about units.
#   Handling: the scale is column equilibration, which is invariant to the
#   parameters' units and within sqrt(n_free) of the smallest condition number
#   any diagonal rescaling can reach (van der Sluis 1969), so jac_cond measures
#   only the collinearity of the parameters' effects on the curve (the
#   trade-off). With unit columns s_max <= sqrt(n_free) <= 2, so jac_cond > 100
#   means s_min < 0.02: collinearity alone can inflate a parameter's SE > 50x
#   over an orthogonal design (2-parameter equivalent: |corr| > 0.9998).
#   Synthetic probe on the production 28-anchor grid: well-posed fits
#   span jac_cond 3.5-5.2; Pmax - CP = 0.05 W/kg (W' 200) gives 267 and W' = 1e5
#   J/kg gives 822 (Pmax - CP and CP, resp. W', become collinear), and a
#   noise-free fit there is flagged by this leg alone (SEs ~0).
#   Equilibration removes column MAGNITUDE, so a free parameter that barely moves
#   the curve at all (tiny W' saturating the exponential; Pmax - CP ~ 0 leaving
#   W' gradient-free) is not seen by the cond. A separate SENSITIVITY leg
#   covers it: jac_min_rel_sensitivity = min over free columns of
#   ||J_i x OMPD_TYPICAL_SCALE_i|| / max_j ||J_j x OMPD_TYPICAL_SCALE_j|| (the
#   curve change from a typical-scale step of the least influential free
#   parameter, relative to the most influential); non_identifiable when it is
#   below OMPD_JAC_SENSITIVITY_FLOOR (1e-4). Well-posed synthetic fits span
#   0.040-0.055 (>= 400x margin); the tiny-W' and Pmax - CP ~ 0 probes give
#   8e-11 and 1e-12.
# - A free parameter whose +/-1 SE spans zero passed as identifiable: a near-zero floor
#   (SE divided by max(|x|, 0.1 x typical scale)) would pass e.g. A = 0.0028 +/- 0.025
#   W/kg as clean (103/200 synthetic fits).
#   Handling: no such floor is used. A free variable is non_identifiable when
#   SE >= |x| (rel_se >= OMPD_REL_SE_CEILING = 1.0, the +/-1 SE band reaches
#   zero) or SE is non-finite. Near-zero but tightly held values (SE < |x|) stay
#   identifiable; values inside the at-limit band are excluded (at_limit flags
#   them instead).
# - Fit with NO free variable (all four at their limit) read identifiable:
#   every criterion was vacuous over an empty set.
#   Handling: non_identifiable=True when n_free == 0 (nothing is determined away
#   from its bound; True rather than null because the answer is known), with
#   non_identifiable_reasons = "no_free_variable"; jac_cond is NaN and
#   jac_rank_free 0 there.
# - Which identifiability leg fired was invisible (each leg is reported separately).
#   Handling: non_identifiable_reasons ("|"-joined, sorted subset of
#   no_free_variable / pcov_non_finite / rank_deficient / ill_conditioned /
#   se_spans_zero; "" when identifiable; None on failed fits).
# - Pmax SE taken on the derived sum: Var(Pmax) = Var(a)+Var(CP)+2Cov can
#   be small when a and CP trade off along a ridge; and a column named Pmax_se
#   next to Pmax_wkg read as the SE of Pmax.
#   Handling: the SE of the FIT VARIABLE Pmax - CP is deposited under the honest
#   names Pmax_minus_CP_se / Pmax_minus_CP_rel_se (OmPDFit fields of the same
#   names). No SE of the derived Pmax is deposited.
# - Discarded / non-finite curve_fit covariance.
#   Handling: pcov is kept; non_identifiable=True when it is non-finite. The
#   SEs are a conditioning marker, not inference: MMP anchors are not
#   independent observations, so pcov (scaled by the residual variance) is not
#   a valid sampling covariance.
# - Failed fits carrying False markers: *_at_limit=False / non_identifiable=False on a
#   failed fit would be indistinguishable from a clean converged fit. Handling: every marker field defaults to None
#   (null) and is only set on a converged fit; any_at_limit is None on failure.
# - initial_guess CP0 fallback (silent substitution): fewer than 2
#   points in [TCPMAX_S, T_JOIN_S] s would leave no CP start but nanmin(p), a
#   different starting basin. Handling: RAISES -- the fixed grid gives every
#   athlete 5 measured anchors there, so this is unreachable for a conforming
#   input and must never fire silently. The window's upper edge is imported
#   from config.T_JOIN_S, not a re-typed numeric literal.
# - Undeclared fit constants: maxfev, the W' and A
#   starting values and the start-point clip would be bare literals. Handling:
#   hoisted to OMPD_FIT_MAXFEV, OMPD_WPRIME0_JKG, OMPD_A0_WKG,
#   OMPD_P0_CLIP_FACTOR and declared in the stage 09 contract parameters.
# - Non-finite / non-positive input points silently dropped before the fit:
#   the fit would run on fewer anchors than the caller
#   supplied and still report fit_status="ok".
#   Handling: fit_ompd FAILS when any supplied point is invalid --
#   fit_status="failed:non_finite_input" (any NaN/inf duration or power) or
#   "failed:non_positive_input" (any duration or power <= 0) -- instead of
#   fitting on the remainder.
# - mape_pct / rmse goodness of fit (continuous, not thresholded).
#   Handling: deposited per athlete; NO binary "poor-fit" cutoff (any
#   such cutoff would be arbitrary) -- quality is the continuous metric.
# - A broad `except Exception` around curve_fit would conflate genuine optimizer
#   non-convergence with an unrelated code defect.
#   Handling: only `except RuntimeError` -- scipy's documented signal
#   for legitimate non-convergence. Any other exception propagates
#   unhandled instead of being laundered into a fit_status label.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from scipy.optimize import OptimizeWarning, curve_fit

from gcclean.phase_b.config import T_JOIN_S  # data-region upper edge, single-sourced


OMPD_PARAM_NAMES: tuple[str, ...] = ("Pmax", "Wprime", "CP", "A")
TCPMAX_S: float = 1800.0
# Lower positivity bound on the fit variables Pmax_above_cp, W', CP (A's
# lower bound is exactly 0.0). Small enough never to bind a real fit; a
# fit that lands here is physiologically degenerate and gets flagged.
FIT_BOUNDS_EPS: float = 1e-6
# Lower bound per fit variable, keyed by the parameter family name. "Pmax" is
# the fit variable Pmax - CP.
OMPD_LOWER_BOUNDS: dict[str, float] = {
    "Pmax": FIT_BOUNDS_EPS, "Wprime": FIT_BOUNDS_EPS, "CP": FIT_BOUNDS_EPS, "A": 0.0}

# --- Fit-procedure constants ---------------------
# curve_fit max function evaluations; a fit that does not converge within it
# is fit_status="failed:RuntimeError" (scipy's non-convergence signal).
OMPD_FIT_MAXFEV: int = 5000
# W' starting value (J/kg): literature-default order of magnitude for trained
# cyclists (~14 kJ at 70 kg); the median fitted W' in the per-athlete deposit is
# ~187 J/kg.
OMPD_WPRIME0_JKG: float = 200.0
# A starting value (W/kg): rough per-AY tail slope magnitude (deposit
# median fitted A ~0.68 W/kg).
OMPD_A0_WKG: float = 0.6
# The start point of each eps-bounded fit variable is clipped to at least
# OMPD_P0_CLIP_FACTOR x FIT_BOUNDS_EPS, strictly inside the feasible region
# (TRF requires a strictly feasible x0; a start ON the bound is rejected).
OMPD_P0_CLIP_FACTOR: float = 10.0

# --- Per-parameter physical scales -----------
# Typical magnitude of each FIT VARIABLE in its own units, rounded from the
# per-athlete deposit medians (Pmax - CP 11.4 W/kg, W' 187 J/kg,
# CP 4.06 W/kg, A 0.68 W/kg). Used ONLY to set each variable's at-limit band.
# (The Jacobian is column-equilibrated and the SE criterion has no floor.) "Pmax" is the fit variable Pmax - CP.
OMPD_TYPICAL_SCALE: dict[str, float] = {
    "Pmax": 10.0,      # Pmax - CP, W/kg
    "Wprime": 200.0,   # J/kg
    "CP": 4.0,         # W/kg
    "A": 0.6,          # W/kg
}
# A fit variable within OMPD_AT_LIMIT_REL_TOL x its typical scale of its lower
# bound counts as "constraint active": a landing within 0.1% of a typical
# value of the bound is physically indistinguishable from the bound itself.
OMPD_AT_LIMIT_REL_TOL: float = 1e-3
OMPD_AT_LIMIT_TOL: dict[str, float] = {
    p: OMPD_AT_LIMIT_REL_TOL * s for p, s in OMPD_TYPICAL_SCALE.items()}

# --- Identifiability marker ----------
# Ceiling on a free fit variable's relative SE, SE / |value|. At >= 1.0 the
# +/-1 SE band reaches zero: the data do not hold that variable away from 0, and
# its value is set by trade-off with its siblings. No near-zero floor.
OMPD_REL_SE_CEILING: float = 1.0
# Ceiling on the condition number of the COLUMN-EQUILIBRATED Jacobian (unit-norm
# columns) over the free fit variables. Equilibration makes the number
# unit-free and near-optimal over diagonal scalings (van der Sluis 1969). With unit
# columns s_max <= sqrt(4) = 2, so cond > 100 means s_min < 0.02: collinearity of the
# parameters' effects alone can inflate an SE > 50x over an orthogonal design
# (2-parameter equivalent |corr| > 0.9998). Synthetic calibration on the production
# 28-anchor grid: well-posed fits 3.5-5.2 (>= 19x margin); Pmax - CP = 0.1 / 0.05 /
# 0.02 W/kg at W' = 200 J/kg gives 189 / 267 / 822, W' = 1e4 / 1e5 J/kg gives 77 / 822.
OMPD_JAC_COND_CEILING: float = 100.0
# Floor on the relative SENSITIVITY of the least influential free fit variable:
# ||J_i * typical_i|| / max_j ||J_j * typical_j||, the curve change from a
# typical-scale step of that parameter relative to the most influential one.
# Below 1e-4 a typical-scale change of the parameter moves the curve 1e4x less
# than the dominant parameter's does: the data cannot place it. Calibration on the
# production grid: well-posed fits 0.040-0.055 (>= 400x margin); tiny W' (0.5 J/kg,
# exponential saturated) 8e-11; Pmax - CP ~ 0 (W' gradient-free) 1e-12.
OMPD_JAC_SENSITIVITY_FLOOR: float = 1e-4


def ompd_curve(
    t: np.ndarray,
    Pmax: float,
    Wprime: float,
    CP: float,
    A: float,
    tcp_max_s: float = TCPMAX_S,
) -> np.ndarray:
    """Evaluate the OmPD model at durations t (seconds).

    Vectorized over t. Piecewise around tcp_max_s.
    """
    t = np.asarray(t, dtype=float)
    if Wprime == 0:
        # Hard division-by-zero only. Negative W' is unphysical and is
        # rejected post-fit; do NOT mask it here as a flat CP curve —
        # that hid the model collapse from the optimizer and produced
        # rows with fit_status="ok" and W'<0 in the deposit.
        raise ValueError("ompd_curve: Wprime == 0 is not a valid model state")

    # Severe-domain core (valid for all t > 0).
    expo = -(Pmax - CP) * t / Wprime
    severe = (Wprime / t) * (1.0 - np.exp(expo)) + CP

    # Prolonged-domain log-decay correction kicks in past TCPmax.
    log_decay = np.where(
        t > tcp_max_s,
        -A * np.log(t / tcp_max_s),
        0.0,
    )
    return severe + log_decay


def ompd_fit_jacobian(
    t: np.ndarray,
    pmax_above_cp: float,
    Wprime: float,
    CP: float,
    A: float,
    tcp_max_s: float = TCPMAX_S,
) -> np.ndarray:
    """Analytic Jacobian dP/dx of the model in the fit variables
    x = [Pmax - CP, W', CP, A], shape (len(t), 4).

    With u = (Pmax - CP) t / W' and E = exp(-u):
        dP/d(Pmax - CP) = E
        dP/dW'          = (1 - E - u E) / t
        dP/dCP          = 1          (Pmax - CP held fixed)
        dP/dA           = -ln(t / TCPmax) for t > TCPmax, else 0
    1 - E is evaluated as -expm1(-u) to keep the small-u limit accurate.
    """
    t = np.asarray(t, dtype=float)
    if Wprime == 0:
        raise ValueError("ompd_fit_jacobian: Wprime == 0 is not a valid model state")
    u = pmax_above_cp * t / Wprime
    E = np.exp(-u)
    d_a = E
    d_w = (-np.expm1(-u) - u * E) / t
    d_cp = np.ones_like(t)
    d_A = -np.where(t > tcp_max_s, np.log(t / tcp_max_s), 0.0)
    return np.column_stack([d_a, d_w, d_cp, d_A])


def jacobian_conditioning(
    jac: np.ndarray, at_limit: dict[str, bool],
) -> tuple[float, int, int]:
    """(condition number, numerical rank, n_free) of the Jacobian restricted to
    the free (not-at-limit) fit variables, each column scaled to unit Euclidean
    norm (column equilibration): the result is invariant to the parameters'
    units and measures only the collinearity of their effects.

    A free column of zero norm -- the parameter has no effect on the curve --
    gives cond = inf and a rank below n_free.
    Rank uses numpy's matrix_rank tolerance (s > s_max * max(m, n) * eps).
    Condition number is s_max / s_min (inf when s_min == 0; NaN when no
    variable is free; 1.0 for a single non-zero free column).
    """
    free = [i for i, n in enumerate(OMPD_PARAM_NAMES) if not at_limit[n]]
    n_free = len(free)
    if n_free == 0:
        return float("nan"), 0, 0
    js = np.asarray(jac, dtype=float)[:, free]
    if not np.isfinite(js).all():
        return float("inf"), 0, n_free
    norms = np.linalg.norm(js, axis=0)
    dead = norms <= np.finfo(float).tiny
    if dead.any():
        live = js[:, ~dead]
        rank = 0 if live.shape[1] == 0 else int(np.linalg.matrix_rank(
            live / np.linalg.norm(live, axis=0)))
        return float("inf"), rank, n_free
    js = js / norms
    s = np.linalg.svd(js, compute_uv=False)
    s_max = float(s[0]) if s.size else 0.0
    tol = s_max * max(js.shape) * np.finfo(float).eps
    rank = int((s > tol).sum())
    s_min = float(s[-1])
    cond = float("inf") if s_min == 0.0 else s_max / s_min
    return cond, rank, n_free


def jacobian_sensitivity(jac: np.ndarray, at_limit: dict[str, bool]) -> float:
    """min over the free fit variables of ||J_i * OMPD_TYPICAL_SCALE_i|| divided by
    the max of the same over the free variables (the sensitivity leg). 1.0 for a
    single free variable; NaN when none is free or the Jacobian is non-finite or
    all-zero."""
    free = [i for i, n in enumerate(OMPD_PARAM_NAMES) if not at_limit[n]]
    if not free:
        return float("nan")
    js = np.asarray(jac, dtype=float)[:, free]
    if not np.isfinite(js).all():
        return float("nan")
    typ = np.array([OMPD_TYPICAL_SCALE[OMPD_PARAM_NAMES[i]] for i in free])
    norms = np.linalg.norm(js * typ, axis=0)
    top = float(norms.max())
    return float("nan") if top == 0.0 else float(norms.min() / top)


def standard_errors(
    pcov: np.ndarray, x: dict[str, float],
) -> tuple[dict[str, float], dict[str, float]]:
    """Per-fit-variable SEs from the reparameterized pcov over
    [Pmax - CP, W', CP, A].

    Returns (se, rel_se), each keyed by parameter family name:
      se       -- sqrt(diag pcov); "Pmax" is the SE of the fit variable Pmax - CP.
      rel_se   -- se / |x| (inf when x == 0 and se > 0; 0 when both are 0); the
                  quantity compared against OMPD_REL_SE_CEILING (no floor).
    A non-finite or wrong-shape pcov yields NaN everywhere.
    `x` holds the FIT VARIABLES (x["Pmax"] = Pmax - CP).
    """
    names = OMPD_PARAM_NAMES
    pcov = np.asarray(pcov, dtype=float)
    if pcov.shape != (4, 4) or not np.isfinite(pcov).all():
        nan = {n: float("nan") for n in names}
        return dict(nan), dict(nan)
    se: dict[str, float] = {}
    rel: dict[str, float] = {}
    for i, n in enumerate(names):
        s = float(np.sqrt(max(float(pcov[i, i]), 0.0)))
        v = abs(float(x[n]))
        se[n] = s
        rel[n] = s / v if v > 0 else (0.0 if s == 0 else float("inf"))
    return se, rel


def identifiability(
    t: np.ndarray,
    x: dict[str, float],
    pcov: np.ndarray,
    at_limit: dict[str, bool],
    tcp_max_s: float = TCPMAX_S,
) -> dict:
    """Identifiability marker for a converged fit.

    `x` holds the fit variables (x["Pmax"] = Pmax - CP). non_identifiable is True
    when ANY of:
      - no fit variable is free (all four at their limit): nothing is determined
        away from its bound (True, not null -- the answer is known);
      - pcov is non-finite (curve_fit could not estimate it);
      - the numerical rank of the column-equilibrated Jacobian over the free
        (not-at-limit) fit variables is below their count;
      - its condition number exceeds OMPD_JAC_COND_CEILING;
      - the least influential free variable's relative sensitivity
        (jacobian_sensitivity) is non-finite or below OMPD_JAC_SENSITIVITY_FLOOR;
      - a free fit variable's SE is non-finite or rel_se = SE/|x| >=
        OMPD_REL_SE_CEILING (its +/-1 SE band reaches zero).
    Returns se, rel_se (dicts), jac_cond, jac_rank_free, n_free_params,
    jac_min_rel_sensitivity, non_identifiable and non_identifiable_reasons
    (sorted tuple of the legs that fired: "ill_conditioned",
    "insensitive_parameter", "no_free_variable", "pcov_non_finite",
    "rank_deficient", "se_spans_zero").
    """
    jac = ompd_fit_jacobian(t, x["Pmax"], x["Wprime"], x["CP"], x["A"],
                            tcp_max_s=tcp_max_s)
    cond, rank, n_free = jacobian_conditioning(jac, at_limit)
    sens = jacobian_sensitivity(jac, at_limit)
    se, rel = standard_errors(pcov, x)
    reasons = []
    if n_free == 0:
        reasons.append("no_free_variable")
    if not np.isfinite(np.asarray(pcov, dtype=float)).all():
        reasons.append("pcov_non_finite")
    if rank < n_free:
        reasons.append("rank_deficient")
    if n_free > 0 and (not np.isfinite(cond) or cond > OMPD_JAC_COND_CEILING):
        reasons.append("ill_conditioned")
    if n_free > 0 and (not np.isfinite(sens) or sens < OMPD_JAC_SENSITIVITY_FLOOR):
        reasons.append("insensitive_parameter")
    if any((not np.isfinite(se[n])) or rel[n] >= OMPD_REL_SE_CEILING
           for n in OMPD_PARAM_NAMES if not at_limit[n]):
        reasons.append("se_spans_zero")
    return {
        "se": se, "rel_se": rel,
        "jac_cond": cond, "jac_rank_free": rank, "n_free_params": n_free,
        "jac_min_rel_sensitivity": sens,
        "non_identifiable": bool(reasons),
        "non_identifiable_reasons": tuple(sorted(reasons)),
    }


def initial_guess(durations: np.ndarray, mmp: np.ndarray) -> np.ndarray:
    """Heuristic starting point for OmPD fit.

    Pmax0   = curve max (typically the 1-s value).
    CP0     = mean of curve values in [TCPMAX_S, T_JOIN_S] s (the long-duration
              segment used to fit the reference tail). Fewer than 2 points
              there RAISES ValueError (no fallback).
    Wprime0 = OMPD_WPRIME0_JKG (200 J/kg literature default).
    A0      = OMPD_A0_WKG (0.6 W/kg, rough per-AY tail slope magnitude).
    """
    t = np.asarray(durations, dtype=float)
    p = np.asarray(mmp, dtype=float)
    Pmax0 = float(np.nanmax(p))
    long_mask = (t >= TCPMAX_S) & (t <= T_JOIN_S)
    if int(long_mask.sum()) < 2:
        raise ValueError(
            f"initial_guess: {int(long_mask.sum())} point(s) in "
            f"[{TCPMAX_S:.0f}, {T_JOIN_S:.0f}] s; "
            f"need >= 2 for the CP starting value (no nanmin fallback, fix list A2)")
    CP0 = float(np.nanmean(p[long_mask]))
    return np.array([Pmax0, OMPD_WPRIME0_JKG, CP0, OMPD_A0_WKG], dtype=float)


@dataclass(frozen=True)
class OmPDFit:
    Pmax:        float
    Wprime:      float
    CP:          float
    A:           float
    rmse:        float
    mape_pct:    float
    n_points:    int
    fit_status:  str   # "ok" (solver converged) | "failed:<reason>"
    # Per-parameter limit markers (each with its own band): True
    # when that fit variable landed within OMPD_AT_LIMIT_TOL of its lower bound.
    # Pmax_at_limit means Pmax - CP is at its limit (Pmax ~= CP). The fit is kept
    # and flagged, not rejected. None (null) on a failed fit.
    Pmax_at_limit:   bool | None = None
    Wprime_at_limit: bool | None = None
    CP_at_limit:     bool | None = None
    A_at_limit:      bool | None = None
    # Identifiability. *_se: SE of each fit variable;
    # Pmax_minus_CP_*: the fit variable Pmax - CP (not an SE of Pmax);
    # *_rel_se: SE / |value| (inf possible near 0). jac_cond / jac_rank_free /
    # n_free_params: column-equilibrated Jacobian over the free fit variables.
    # NaN / None on failed fits.
    Pmax_minus_CP_se: float = float("nan")
    Wprime_se:        float = float("nan")
    CP_se:            float = float("nan")
    A_se:             float = float("nan")
    Pmax_minus_CP_rel_se: float = float("nan")
    Wprime_rel_se:    float = float("nan")
    CP_rel_se:        float = float("nan")
    A_rel_se:         float = float("nan")
    jac_cond:         float = float("nan")
    jac_min_rel_sensitivity: float = float("nan")
    jac_rank_free:    int | None = None
    n_free_params:    int | None = None
    non_identifiable: bool | None = None
    # "|"-joined legs that fired ("" when identifiable), e.g.
    # "ill_conditioned|se_spans_zero"; None on failed fits.
    non_identifiable_reasons: str | None = None

    @property
    def any_at_limit(self) -> bool | None:
        flags = (self.Pmax_at_limit, self.Wprime_at_limit,
                 self.CP_at_limit, self.A_at_limit)
        if any(f is None for f in flags):
            return None
        return bool(any(flags))

    def as_param_dict(self) -> dict[str, float]:
        return {
            "Pmax":   self.Pmax,
            "Wprime": self.Wprime,
            "CP":     self.CP,
            "A":      self.A,
        }


def _quality(residuals: np.ndarray, observed: np.ndarray) -> tuple[float, float]:
    """RMSE and mean absolute percentage residual (matches paper's MAPR)."""
    res = np.asarray(residuals, dtype=float)
    obs = np.asarray(observed, dtype=float)
    rmse = float(np.sqrt(np.mean(res ** 2)))
    mask = obs > 0
    if int(mask.sum()) == 0:
        mape = float("nan")
    else:
        mape = float(100.0 * np.mean(np.abs(res[mask] / obs[mask])))
    return rmse, mape


def at_limit_markers(x: dict[str, float]) -> dict[str, bool]:
    """Per-fit-variable at-limit markers: x[p] <= lower[p] + tol[p].
    `x` holds the fit variables (x["Pmax"] = Pmax - CP)."""
    return {p: bool(x[p] <= OMPD_LOWER_BOUNDS[p] + OMPD_AT_LIMIT_TOL[p])
            for p in OMPD_PARAM_NAMES}


def fit_ompd(
    durations: np.ndarray,
    mmp: np.ndarray,
    tcp_max_s: float = TCPMAX_S,
    maxfev: int = OMPD_FIT_MAXFEV,
) -> OmPDFit:
    """Fit the OmPD model to (durations, mmp) under a monotonicity constraint.

    The model is fit over the reparameterized vector [Pmax_above_cp, W', CP, A]
    with positivity bounds lower = [EPS, EPS, EPS, 0.0], upper = [inf]*4. The
    physical sprint ceiling is recovered as Pmax = Pmax_above_cp + CP after
    fitting. The positivity bounds guarantee Pmax > CP, W' > 0, A >= 0 -- a
    monotone-non-increasing model curve -- by construction, so no post-fit
    degeneracy rejection is needed (those regions are unreachable).

    Returns an OmPDFit. `fit_status` is "ok" on solver convergence or
    "failed:<reason>": non_finite_input / non_positive_input (ANY supplied
    point invalid -- the fit never runs on a silently reduced anchor set),
    too_few_points, a solver exception class name, or
    non_finite_param. The four `*_at_limit` markers are True for each fit
    variable within its own OMPD_AT_LIMIT_TOL band of its lower bound -- the
    fit is KEPT and flagged, never rejected. The SE / Jacobian fields carry the
    identifiability marker (identifiability()). Every marker is None on a
    failed fit.
    """
    t = np.asarray(durations, dtype=float)
    p = np.asarray(mmp, dtype=float)
    if t.shape != p.shape:
        raise ValueError(f"fit_ompd: durations {t.shape} and mmp {p.shape} differ")

    def _failed(reason: str) -> OmPDFit:
        return OmPDFit(
            Pmax=float("nan"), Wprime=float("nan"),
            CP=float("nan"),   A=float("nan"),
            rmse=float("nan"), mape_pct=float("nan"),
            n_points=int(t.size), fit_status=f"failed:{reason}",
        )

    if not (np.isfinite(t).all() and np.isfinite(p).all()):
        return _failed("non_finite_input")
    if not ((t > 0).all() and (p > 0).all()):
        return _failed("non_positive_input")
    if t.size < 4:
        return _failed("too_few_points")

    Pmax0, Wprime0, CP0, A0 = (float(x) for x in initial_guess(t, p))
    # Reparameterized starting point, clipped strictly into the feasible region.
    clip = OMPD_P0_CLIP_FACTOR * FIT_BOUNDS_EPS
    p0 = [
        max(Pmax0 - CP0, clip),
        max(Wprime0,     clip),
        max(CP0,         clip),
        max(A0,          0.0),
    ]
    lower = [OMPD_LOWER_BOUNDS[n] for n in OMPD_PARAM_NAMES]
    upper = [np.inf, np.inf, np.inf, np.inf]

    def model(t_arr, pmax_above_cp, Wprime, CP, A):
        return ompd_curve(t_arr, pmax_above_cp + CP, Wprime, CP, A,
                          tcp_max_s=tcp_max_s)

    try:
        with warnings.catch_warnings():
            # "Covariance could not be estimated" is captured structurally by
            # the non_identifiable marker below rather than left as console noise.
            warnings.simplefilter("ignore", OptimizeWarning)
            popt, pcov = curve_fit(
                model, t, p,
                p0=p0, bounds=(lower, upper), maxfev=maxfev,
            )
    except RuntimeError as e:
        # RuntimeError is scipy's documented signal for legitimate
        # non-convergence ("Optimal parameters not found" after maxfev
        # evaluations) -- narrowed from a broad `except Exception`
        # so an unrelated code defect raises as a
        # bug instead of being filed under fit_status="failed:<ExceptionClassName>".
        return _failed(type(e).__name__)

    pmax_above_cp, Wprime, CP, A = (float(x) for x in popt)
    Pmax = pmax_above_cp + CP
    if not all(np.isfinite([Pmax, Wprime, CP, A])):
        return _failed("non_finite_param")

    x = {"Pmax": pmax_above_cp, "Wprime": Wprime, "CP": CP, "A": A}
    at_limit = at_limit_markers(x)
    ident = identifiability(t, x, pcov, at_limit, tcp_max_s=tcp_max_s)

    p_pred = ompd_curve(t, Pmax, Wprime, CP, A, tcp_max_s=tcp_max_s)
    rmse, mape = _quality(p - p_pred, p)
    se, rel = ident["se"], ident["rel_se"]
    return OmPDFit(
        Pmax=Pmax, Wprime=Wprime, CP=CP, A=A,
        rmse=rmse, mape_pct=mape,
        n_points=int(t.size), fit_status="ok",
        Pmax_at_limit=at_limit["Pmax"],
        Wprime_at_limit=at_limit["Wprime"],
        CP_at_limit=at_limit["CP"],
        A_at_limit=at_limit["A"],
        Pmax_minus_CP_se=se["Pmax"], Wprime_se=se["Wprime"], CP_se=se["CP"],
        A_se=se["A"],
        Pmax_minus_CP_rel_se=rel["Pmax"], Wprime_rel_se=rel["Wprime"],
        CP_rel_se=rel["CP"], A_rel_se=rel["A"],
        jac_cond=float(ident["jac_cond"]),
        jac_min_rel_sensitivity=float(ident["jac_min_rel_sensitivity"]),
        jac_rank_free=int(ident["jac_rank_free"]),
        n_free_params=int(ident["n_free_params"]),
        non_identifiable=bool(ident["non_identifiable"]),
        non_identifiable_reasons="|".join(ident["non_identifiable_reasons"]),
    )
