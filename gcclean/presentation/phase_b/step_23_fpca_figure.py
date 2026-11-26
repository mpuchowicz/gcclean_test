"""Step 23 -- FPCA figure.

Top panel  : the mean over athletes of phase A's athlete mean W/kg curves at the 28
             data-region anchors (scatter), and the pointwise mean of each athlete's FPCA
             reconstruction (line): mean function + sum over the K_FPC_MODEL model
             components of phi_c * score_c in log10 W/kg, back-transformed by 10**x
             before averaging. Both use the same athletes.
Bottom row : KDEs of the FPC1-FPC4 scores on shared axes; FPC4 is asterisked
             (diagnostic only, not in the K_FPC_MODEL = 3 model).

Inputs: phase A outputs/per_athlete_mmp_wkg_28anchor.parquet; phase B
outputs/fpca_basis.parquet, outputs/fpc_scores_per_athlete.parquet,
outputs/fpca_variance_explained.parquet, outputs/per_athlete_fpc_score_descriptives.parquet.

Printed numbers (numbers.json): the legend's unique-athlete counts (all, constraint-bound,
non-optimal), each checked equal to stage 08's deposited pooled counts, and the panel
titles' variance_fraction.

# Failure modes this code guards against (each would otherwise give a plausible-looking wrong value):
# - Non-finite scores dropped from a KDE uncounted.
#   Handling: counted, logged and printed on the panel.
# - The reconstruction silently including FPC4.
#   Handling: only components < K_FPC_MODEL are summed.
# - A missing score treated as a zero contribution.
#   Handling: HALT naming the athlete and component.
# - Athlete-level QP flags counted once per component.
#   Handling: athlete_qp_disclosure counts unique athletes and RAISES on flags that differ
#   across an athlete's model-component rows, or a null bound without optimal_inaccurate.
# - Scatter and line drawn from different populations.
#   Handling: HALT on an athlete-count mismatch.
# - Averaging in log space (a geometric mean).
#   Handling: HALT unless the per-athlete curves are back-transformed before averaging.
# - A legend count disagreeing with stage 08's deposit.
#   Handling: check_against_descriptives HALTs on any difference.
"""
from __future__ import annotations

from pathlib import Path

from gcclean.presentation import fig_io  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
from scipy.stats import gaussian_kde  # noqa: E402

from gcclean.phase_b.config import K_FPC_MODEL, T_JOIN_S  # noqa: E402

CONTRACT        = "stage_23"
ATH_MMP_PATH    = "outputs/per_athlete_mmp_wkg_28anchor.parquet"
BASIS_PATH      = "outputs/fpca_basis.parquet"
ATH_SCORES_PATH = "outputs/fpc_scores_per_athlete.parquet"
VAR_PATH        = "outputs/fpca_variance_explained.parquet"
DESCR_PATH      = "outputs/per_athlete_fpc_score_descriptives.parquet"
FIG_W_INCHES    = 9.0
FIG_H_INCHES    = 5.5
COLOR_DATA      = "black"
COLOR_FIT       = "0.55"
LINE_W_FIT      = 2.2
LINE_W_DATA     = 1.4
N_EVAL          = 500
MAX_DUR_S       = int(T_JOIN_S)


def _log(msg: str) -> None:
    print(msg, flush=True)


def athlete_qp_disclosure(scores_ath: pl.DataFrame) -> tuple[int, int, int]:
    """(n_athletes, n_bound, n_nonoptimal) over UNIQUE athletes among the model
    components. Each athlete must carry one status and one bound value across its
    component rows (RAISE otherwise); bound is null exactly when status ==
    optimal_inaccurate (RAISE otherwise), and such athletes count as non-optimal."""
    for col in ("score_status", "monotone_constraint_bound"):
        if col not in scores_ath.columns:
            raise ValueError(f"[step_23] `{col}` absent from the per-athlete score table")
    pooled = scores_ath.filter(pl.col("component_idx") < K_FPC_MODEL)
    per_ath = pooled.group_by("athlete_id").agg(
        pl.col("score_status").n_unique().alias("n_status"),
        pl.col("monotone_constraint_bound").n_unique().alias("n_bound_vals"),
        pl.col("score_status").first().alias("status"),
        pl.col("monotone_constraint_bound").first().alias("bound"),
    )
    bad = per_ath.filter((pl.col("n_status") != 1) | (pl.col("n_bound_vals") != 1))
    if bad.height:
        raise ValueError(f"[step_23] {bad.height} athlete(s) carry differing score_status / "
                         f"monotone_constraint_bound across model components; the flags are "
                         f"athlete-level. e.g. {bad.head(3)['athlete_id'].to_list()}")
    incons = per_ath.filter(pl.col("bound").is_null() != (pl.col("status") == "optimal_inaccurate"))
    if incons.height:
        raise ValueError(f"[step_23] {incons.height} athlete(s) with null bound but status != "
                         f"optimal_inaccurate (or the reverse); e.g. "
                         f"{incons.head(3)['athlete_id'].to_list()}")
    return (per_ath.height, per_ath.filter(pl.col("bound").fill_null(False)).height,
            per_ath.filter(pl.col("status") != "optimal").height)


def mean_of_athlete_reconstructions(basis: pl.DataFrame,
                                    scores_ath: pl.DataFrame) -> tuple[np.ndarray, np.ndarray, int]:
    """(durations, pointwise mean of the back-transformed per-athlete reconstructions,
    n_athletes), summing the K_FPC_MODEL model components only."""
    mean_fn = basis.filter(pl.col("component") == "mean").sort("duration_s")
    durations = mean_fn["duration_s"].to_numpy().astype(float)
    mean_vals = mean_fn["value"].to_numpy().astype(float)
    phi = {i: basis.filter(pl.col("component") == f"FPC{i + 1}").sort("duration_s")["value"]
           .to_numpy().astype(float) for i in range(K_FPC_MODEL)}
    wide = (scores_ath.filter(pl.col("component_idx") < K_FPC_MODEL)
            .pivot(values="score", index=["athlete_id"], on="component_idx",
                   aggregate_function="first").sort("athlete_id"))
    curves = []
    for row in wide.iter_rows(named=True):
        log10_curve = mean_vals.copy()
        for i in range(K_FPC_MODEL):
            s = row.get(str(i))
            if s is None:
                raise SystemExit(f"\n[step_23] HALT: athlete_id={row.get('athlete_id')!r} has "
                                 f"no FPC{i + 1} score; a missing score is never a zero.\n")
            log10_curve = log10_curve + phi[i] * float(s)
        curves.append(10.0 ** log10_curve)
    stacked = np.asarray(curves, dtype=float)
    if not np.all(np.isfinite(stacked)) or float(stacked.max()) < 2.0:
        raise SystemExit(f"\n[step_23] HALT: per-athlete reconstructions reach only "
                         f"{float(np.nanmax(stacked)):.3f} W/kg or carry non-finite values; "
                         f"expected linear-space curves back-transformed before averaging.\n")
    return durations, stacked.mean(axis=0), len(curves)


def check_against_descriptives(descr: pl.DataFrame, n_total: int, n_bound: int,
                               n_nonopt: int) -> None:
    """HALT unless the legend counts equal stage 08's pooled deposited counts."""
    pooled = descr.filter(pl.col("stratum") == "pooled")
    got = {}
    for col in ("n_athletes_used", "n_bound_pinned", "n_nonoptimal"):
        vals = pooled[col].unique().to_list()
        if len(vals) != 1 or vals[0] is None:
            raise SystemExit(f"[step_23] descriptives {col} is not one pooled value: {vals}")
        got[col] = int(vals[0])
    mine = {"n_athletes_used": n_total, "n_bound_pinned": n_bound, "n_nonoptimal": n_nonopt}
    if mine != got:
        raise SystemExit(f"\n[step_23] HALT: legend counts {mine} differ from stage 08's "
                         f"deposit {got}.\n")


def draw_fit_panel(ax, t_data, p_data, t_fit, p_fit, fit_label: str) -> None:
    ax.scatter(t_data, p_data, color=COLOR_DATA, s=12, zorder=2,
               label="Cohort mean MMP")
    t_smooth = np.logspace(np.log10(t_fit.min()), np.log10(t_fit.max()), N_EVAL)
    ax.plot(t_smooth, np.interp(t_smooth, t_fit, p_fit), color=COLOR_FIT, linewidth=LINE_W_FIT,
            linestyle="-", label=fit_label, zorder=3)
    ax.set_xscale("log")
    ax.set_xlim(t_data.min(), t_data.max())
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{int(x):,}"))
    ax.set_ylim(0, None)
    ax.set_xlabel("Duration (s)")
    ax.set_ylabel("Power (W·kg⁻¹)")
    ax.set_title("Population-mean MMP vs FPCA reconstruction")
    ax.legend(fontsize=8, framealpha=0.7)
    ax.grid(True, which="both", linestyle=":", linewidth=0.4, alpha=0.5)


def draw_kde_panel(ax, vals: np.ndarray, xlabel: str, title: str, xlim, ylim) -> None:
    n_raw = vals.size
    vals = vals[np.isfinite(vals)]
    n_dropped = n_raw - vals.size
    _log(f"[step_23] {title}: {n_dropped} non-finite score(s) dropped from the KDE")
    if n_dropped:
        ax.text(0.02, 0.97, f"{n_dropped:,} non-finite dropped", transform=ax.transAxes,
                ha="left", va="top", fontsize=6)
    x_eval = np.linspace(xlim[0], xlim[1], N_EVAL)
    y = gaussian_kde(vals, bw_method="scott")(x_eval)
    ax.plot(x_eval, y, color=COLOR_DATA, linewidth=LINE_W_DATA)
    ax.fill_between(x_eval, 0, y, color="0.70", alpha=0.4)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Density")
    ax.set_title(title)
    ax.grid(True, axis="y", linestyle=":", linewidth=0.4, alpha=0.5)


def main() -> None:
    run = fig_io.FigureRun(CONTRACT)
    ath_mmp = (run.read("phase_a", ATH_MMP_PATH, columns=["athlete_id", "duration_s", "mmp_wkg"])
               .filter(pl.col("duration_s") <= MAX_DUR_S))
    pop = (ath_mmp.group_by("duration_s").agg(pl.col("mmp_wkg").mean().alias("m"))
           .sort("duration_s"))
    t_data = pop["duration_s"].to_numpy().astype(float)
    p_data = pop["m"].to_numpy().astype(float)

    basis = run.read("phase_b", BASIS_PATH)
    scores = run.read("phase_b", ATH_SCORES_PATH)
    n_scatter, n_scored = ath_mmp["athlete_id"].n_unique(), scores["athlete_id"].n_unique()
    if n_scored != n_scatter:
        raise SystemExit(f"\n[step_23] HALT: the scatter has {n_scatter:,} athletes but the "
                         f"reconstruction line {n_scored:,}.\n")

    t_fit, p_fit, n_curves = mean_of_athlete_reconstructions(basis, scores)
    n_total, n_bound, n_nonopt = athlete_qp_disclosure(scores)
    if n_total != n_curves:
        raise SystemExit(f"\n[step_23] HALT: {n_total} athletes in the disclosure vs "
                         f"{n_curves} reconstructed curves.\n")
    check_against_descriptives(run.read("phase_b", DESCR_PATH), n_total, n_bound, n_nonopt)
    run.number("n_athletes", n_total)
    run.number("n_constraint_bound", n_bound)
    run.number("n_nonoptimal", n_nonopt)
    _log(f"[step_23] {n_total:,} athletes; {n_bound:,} constraint-bound; {n_nonopt:,} non-optimal")
    run.number("variance_fraction",
                     run.read("phase_b", VAR_PATH).sort("component_idx")["variance_fraction"]
                     .to_list())

    fig = plt.figure(figsize=(FIG_W_INCHES, FIG_H_INCHES))
    gs = fig.add_gridspec(2, 4, wspace=0.55, hspace=0.45, height_ratios=[1.4, 1])
    ax_fit = fig.add_subplot(gs[0, :])
    ax_fpc = [fig.add_subplot(gs[1, i]) for i in range(4)]
    draw_fit_panel(ax_fit, t_data, p_data, t_fit, p_fit, "FPCA reconstruction")

    # Shared symmetric x and shared y across the four KDEs, so narrower components read
    # as taller spikes.
    all_scores = scores["score"].to_numpy()
    x_abs = float(np.max(np.abs(all_scores[np.isfinite(all_scores)])))
    xlim = (-(x_abs * 1.08), x_abs * 1.08)
    x_eval = np.linspace(xlim[0], xlim[1], N_EVAL)
    peaks = []
    for i in range(4):
        s = scores.filter(pl.col("component_idx") == i)["score"].to_numpy()
        peaks.append(float(gaussian_kde(s[np.isfinite(s)], bw_method="scott")(x_eval).max()))
    ylim = (0.0, max(peaks) * 1.05)
    for i, ax in enumerate(ax_fpc):
        suffix = "*" if i == 3 else ""
        draw_kde_panel(ax, scores.filter(pl.col("component_idx") == i)["score"].to_numpy(),
                       xlabel=f"FPC{i + 1}{suffix} score",
                       title=f"FPC{i + 1}{suffix}", xlim=xlim, ylim=ylim)
    fig.suptitle("FPCA scores and fit", fontsize=12)
    fig_io.typeset_text(fig)
    for path in run.save(fig):
        _log(f"[step_23] wrote {path.name}")
    plt.close(fig)


def present(frames: dict, out_dir: Path) -> None:
    """Draw this figure from `frames` ("<source>:outputs/<file>" -> DataFrame) into out_dir."""
    with fig_io.session(frames, out_dir, Path(__file__).resolve().parent / "contracts"):
        main()

if __name__ == "__main__":
    main()
