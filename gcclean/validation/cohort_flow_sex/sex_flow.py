"""sex_flow -- the cohort-flow stage of each athlete-year, the per-stage 2x2 tests and the
athlete-clustered permutation test.

The stage taxonomy (STAGE_ORDER, STAGE_LABELS, stage_expr) restates phase A's
step_19a, which cannot be imported here (it imports phase A's own config and modules).
The copy is held to it by data: step_01 HALTs unless every stage's remaining and removed
athlete-year counts, and its athletes at risk, equal phase A's cohort_flow_table.

The 2x2 test reports the central exact p (twice the smaller one-sided Fisher p, capped at
1), the p that the conditional exact confidence interval inverts, so a row's p and interval
always agree on whether the odds ratio could be 1.

The permutation test keeps the same estimand, the difference in per-athlete-year removal
rate between women and men, and makes its p respect that one athlete's seasons are not
independent: sex labels are reshuffled among the athletes at risk, each athlete keeping
all their seasons.

# Failure modes this code guards against (each would otherwise give a plausible-looking wrong value):
# - This module's stage taxonomy drifting from phase A's.
#   Handling: step_01 reconciles counts with phase A's deposit (pinned by sha256); HALT.
# - An AY whose cut maps to no stage counted as surviving.
#   Handling: stage_expr maps it to '__unknown__' and step_01 HALTs.
# - A zero cell producing an odds ratio of 0 or infinity rendered as a finite estimate.
#   Handling: two_by_two_test returns scipy's conditional MLE as it is (0 or inf) with its
#   exact interval and writes which bound is open in ci_note and or_status.
# - A table with no removals, or no keeps, in either sex: the odds ratio is undefined (NaN).
#   Handling: two_by_two_test RAISES; nothing is written for an untestable stage.
# - A p value and an interval from different tests contradicting each other.
#   Handling: two_by_two_test RAISES unless (p < 1 - ci_level) equals (1 outside the CI).
# - A NaN p value turning every Holm value into 1.0.
#   Handling: holm() RAISES on any non-finite p.
# - Holm applied to a family that silently includes the whole-pipeline line.
#   Handling: holm() takes only the per-stage p values; the pipeline line's p_holm is null.
"""
from __future__ import annotations

import math

import numpy as np
import polars as pl
from scipy.stats import fisher_exact
from scipy.stats.contingency import odds_ratio

# Screening operations in execution order; the integer is the execution rank (phase A
# step_19a).
STAGE_ORDER: dict[str, int] = {
    "cut0_bodymass":     0,
    "cut1_ridecount":    1,
    "filt_unusable":     2,
    "filt_plausibility": 3,
    "cut2_floor":        4,
    "cut3_volatility":   5,
    "cut4_ceiling":      6,
    "cut5_highvol":      7,
    "filt_spike":        8,
    "hmm_gate":          9,
    "cut2_recheck":      10,
    "cut3_recheck":      11,
    "cut5_recheck":      12,
}
STAGE_LABELS: list[tuple[str, str]] = [
    ("cut0_bodymass",     "Cut 0 — body mass present & plausible"),
    ("cut1_ridecount",    "Cut 1 — annual ride-volume minimum"),
    ("filt_unusable",     "Ride filter — unusable rides removed"),
    ("filt_plausibility", "Ride filter — MMP-shape plausibility"),
    ("cut2_floor",        "Cut 2 — low-power floor"),
    ("cut3_volatility",   "Cut 3 — leave-one-out volatility"),
    ("cut4_ceiling",      "Cut 4 — physiological-ceiling salvage"),
    ("cut5_highvol",      "Cut 5 — high-volatility salvage"),
    ("filt_spike",        "Ride filter — isolated-spike & flat-top recheck"),
    ("hmm_gate",          "Active-window mean-power floor gate"),
    ("cut2_recheck",      "Cut 2 — low-power floor re-applied to the final rides"),
    ("cut3_recheck",      "Cut 3 — leave-one-out volatility re-applied to the final rides"),
    ("cut5_recheck",      "Cut 5 — high volatility re-applied to the final rides"),
]
PIPELINE_STAGE = "whole_pipeline"
PIPELINE_LABEL = ("Whole pipeline — extracted athlete-years, delivered vs removed at "
                  "any stage")
SURVIVING_RANK = len(STAGE_ORDER)
PERM_CHUNK = 1000   # permutations drawn per block; the draws do not depend on it


def stage_expr() -> pl.Expr:
    """The funnel stage of an AY from (status, cut_at, cut_reason), as phase A step_19a
    derives it; anything unrecognized is '__unknown__'."""
    cr = pl.col("cut_reason").fill_null("")
    return (
        pl.when(pl.col("status") == "surviving").then(pl.lit("surviving"))
        .when(cr.str.contains("after_gcworking_dispositions")).then(pl.lit("filt_unusable"))
        .when(cr.str.contains("after_plausibility")).then(pl.lit("filt_plausibility"))
        .when(cr.str.contains("after_ceiling_salvage")).then(pl.lit("cut4_ceiling"))
        .when(cr.str.contains("after_volatility_salvage")).then(pl.lit("cut5_highvol"))
        .when(cr.str.contains("after_spike_recheck")).then(pl.lit("filt_spike"))
        .when(cr.str.contains("after_hmm_active_window")).then(pl.lit("hmm_gate"))
        .when(cr.is_in(["missing_weight", "out_of_range"])).then(pl.lit("cut0_bodymass"))
        .when(cr == "insufficient_rides").then(pl.lit("cut1_ridecount"))
        .when(cr == "below_mad_floor").then(pl.lit("cut2_floor"))
        .when(cr == "below_mad_floor_final_rides").then(pl.lit("cut2_recheck"))
        .when(cr == "low_volatility_final_rides").then(pl.lit("cut3_recheck"))
        .when(cr == "high_volatility_final_rides").then(pl.lit("cut5_recheck"))
        .when(cr == "low_volatility").then(pl.lit("cut3_volatility"))
        .otherwise(pl.lit("__unknown__"))
    )


def stage_rank_expr() -> pl.Expr:
    """Execution rank of the AY's stage; surviving AYs rank after every stage."""
    return pl.col("stage").replace_strict({**STAGE_ORDER, "surviving": SURVIVING_RANK},
                                          default=None, return_dtype=pl.Int64)


def two_by_two_test(f_removed: int, f_kept: int, m_removed: int, m_kept: int,
                    ci_level: float) -> dict:
    """Exact test on [[F removed, F kept], [M removed, M kept]]: conditional MLE odds
    ratio of removal (female vs male), its exact CI, and the central p it inverts."""
    table = [[f_removed, f_kept], [m_removed, m_kept]]
    if min(f_removed + f_kept, m_removed + m_kept) <= 0:
        raise ValueError(f"a sex has no units at risk: {table}")
    if f_removed + m_removed == 0 or f_kept + m_kept == 0:
        raise ValueError(f"no removals, or no keeps, in either sex: the odds ratio is "
                         f"undefined and the stage is untestable: {table}")
    p_less = float(fisher_exact(table, alternative="less").pvalue)
    p_greater = float(fisher_exact(table, alternative="greater").pvalue)
    p = min(1.0, 2.0 * min(p_less, p_greater))
    est = odds_ratio(table, kind="conditional")
    ci = est.confidence_interval(confidence_level=ci_level)
    lo, hi, orr = float(ci.low), float(ci.high), float(est.statistic)
    if (p < 1.0 - ci_level) != (lo > 1.0 or hi < 1.0):
        raise ValueError(f"p {p} and the {ci_level} interval [{lo}, {hi}] disagree on "
                         f"whether the odds ratio could be 1: {table}")
    if f_removed == 0 or m_kept == 0:
        status, note = "zero", ("odds ratio 0 by a zero cell; the lower bound is 0 and the "
                                f"upper bound is a {1 - (1 - ci_level) / 2:.3g} one-sided bound")
    elif m_removed == 0 or f_kept == 0:
        status, note = "infinite", ("odds ratio infinite by a zero cell; the upper bound is "
                                    f"open and the lower bound is a {1 - (1 - ci_level) / 2:.3g}"
                                    " one-sided bound")
    else:
        status, note = "finite", None
    return {"odds_ratio": orr, "ci_low": lo, "ci_high": hi, "or_status": status,
            "ci_note": note, "p_value": p}


def holm(p_values: list[float]) -> list[float]:
    """Holm's step-down adjusted p values, in the input order; RAISES on a non-finite p."""
    if not all(math.isfinite(p) for p in p_values):
        raise ValueError(f"non-finite p value entering Holm: {p_values}")
    m = len(p_values)
    order = sorted(range(m), key=lambda i: (p_values[i], i))
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p_values[i]))
        adjusted[i] = running
    return adjusted


def rate_difference(removed: np.ndarray, at_risk: np.ndarray, female: np.ndarray) -> float:
    """Female minus male removal rate per athlete-year, from per-athlete counts."""
    return (removed[female].sum() / at_risk[female].sum()
            - removed[~female].sum() / at_risk[~female].sum())


def cluster_permutation_p(removed: np.ndarray, at_risk: np.ndarray, female: np.ndarray,
                          n_perm: int, seed: int, tol: float) -> tuple[float, float]:
    """(observed rate difference, two-sided permutation p). Inputs are per-athlete arrays
    in a fixed athlete order. Each permutation draws uniform keys for every athlete
    (numpy default_rng(seed).random, in blocks of PERM_CHUNK rows, which leaves the stream
    unchanged) and makes the n_female athletes with the smallest keys female. p =
    (1 + #{|d*| >= |d_obs| - tol}) / (1 + n_perm)."""
    n_ath, n_f = female.shape[0], int(female.sum())
    if n_f == 0 or n_f == n_ath:
        raise ValueError("a sex has no athletes at risk")
    observed = rate_difference(removed, at_risk, female)
    rng = np.random.default_rng(seed)
    tot_r, tot_n = float(removed.sum()), float(at_risk.sum())
    hits = 0
    for start in range(0, n_perm, PERM_CHUNK):
        keys = rng.random((min(PERM_CHUNK, n_perm - start), n_ath))
        idx = np.argpartition(keys, n_f - 1, axis=1)[:, :n_f]
        rf, nf = removed[idx].sum(axis=1), at_risk[idx].sum(axis=1)
        d = rf / nf - (tot_r - rf) / (tot_n - nf)
        hits += int(np.count_nonzero(np.abs(d) >= abs(observed) - tol))
    return float(observed), (1 + hits) / (1 + n_perm)
