"""Step 21 -- athlete characteristics distribution figure.

A 2x2 figure of cohort characteristics for male and female athletes, density-normalized
so the smaller female sub-cohort is visible beside the male one:

    top-left     : median season body mass (kg), per athlete (median_season_body_mass_kg)
    top-right    : athlete-years per athlete (n_ays), proportion bars
    bottom-left  : total rides per athlete (n_rides_total), KDE reflected at 0
    bottom-right : rides per athlete-year (rides_per_ay), KDE reflected at 0

Male: black dashed. Female: grey solid. No fill.

Inputs (phase A outputs): outputs/descr_athlete_characteristics_per_athlete.parquet,
outputs/descr_ay_characteristics_per_ay.parquet.

Printed numbers (numbers.json): the legend n per sex, counted from the deposited rows.

# Failure modes this code guards against (each would otherwise give a plausible-looking wrong value):
# - Non-finite values dropped from a KDE uncounted.
#   Handling: draw_kde counts, logs and prints them on the panel.
# - A legend n with no matching curve.
#   Handling: draw_kde filters to finite values before counting and before the len < 2
#   skip, so the legend n is what feeds the KDE.
# - Per-panel legend n differing between panels of the same table.
#   Handling: each panel's n is recorded under one key; a second, different value RAISES.
# - A zero-population stratum dividing by zero in draw_bar.
#   Handling: both strata's shares are gated on their own n.
"""
from __future__ import annotations

from pathlib import Path

from gcclean.presentation import fig_io  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
from scipy.stats import gaussian_kde  # noqa: E402

CONTRACT     = "stage_21"
CHAR_PATH    = "outputs/descr_athlete_characteristics_per_athlete.parquet"
RAY_PATH     = "outputs/descr_ay_characteristics_per_ay.parquet"
FIG_W_INCHES = 7.0
FIG_H_INCHES = 6.0
LINE_WIDTH   = 1.4
COLOR_M      = "black"
COLOR_F      = "0.55"
N_EVAL       = 500


def _log(msg: str) -> None:
    print(msg, flush=True)


def draw_bar(ax, m_vals, f_vals, xlabel) -> tuple[int, int]:
    n_m, n_f = len(m_vals), len(f_vals)
    w = 0.4
    vals_all = np.concatenate([m_vals, f_vals]) if n_f else m_vals
    int_vals = np.arange(int(vals_all.min()), int(vals_all.max()) + 1)
    m_share = (np.array([(m_vals == v).sum() / n_m for v in int_vals])
               if n_m else np.zeros_like(int_vals, dtype=float))
    f_share = (np.array([(f_vals == v).sum() / n_f for v in int_vals])
               if n_f else np.zeros_like(int_vals, dtype=float))
    if n_f:
        ax.bar(int_vals + w / 2, f_share, width=w, color=COLOR_F, alpha=0.9,
               label="Female")
    if n_m:
        ax.bar(int_vals - w / 2, m_share, width=w, color=COLOR_M, alpha=0.7,
               edgecolor="none", label="Male")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Proportion")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=8))
    ax.legend(fontsize=7, framealpha=0.7)
    ax.grid(True, axis="y", linestyle=":", linewidth=0.4, alpha=0.5)
    return n_m, n_f


def draw_kde(ax, m_vals, f_vals, xlabel, log_x=False, floor=None) -> tuple[int, int]:
    """KDE per sex over finite values. `floor` is a physical lower bound (a count is
    never negative): the axis stops there and the density is reflected at it."""
    m_raw, f_raw = np.asarray(m_vals, dtype=float), np.asarray(f_vals, dtype=float)
    m_vals = m_raw[np.isfinite(m_raw)]
    f_vals = f_raw[np.isfinite(f_raw)]
    n_dropped = (m_raw.size - m_vals.size) + (f_raw.size - f_vals.size)
    _log(f"[step_21] {xlabel}: {n_dropped} non-finite value(s) dropped from the KDE")
    if n_dropped:
        ax.text(0.02, 0.97, f"{n_dropped:,} non-finite dropped", transform=ax.transAxes,
                ha="left", va="top", fontsize=6)
    n_m, n_f = len(m_vals), len(f_vals)
    all_vals = np.concatenate([m_vals, f_vals]) if n_f else m_vals
    x_min, x_max = all_vals.min(), all_vals.max()
    if log_x:
        x_eval = np.logspace(np.log10(max(x_min, 0.5)), np.log10(x_max * 1.05), N_EVAL)
    else:
        pad = (x_max - x_min) * 0.08
        x_lo = x_min - pad if floor is None else max(x_min - pad, floor)
        x_eval = np.linspace(x_lo, x_max + pad, N_EVAL)
    for vals, color, label, ls in [
        (f_vals, COLOR_F, "Female", "-"),
        (m_vals, COLOR_M, "Male", "--"),
    ]:
        if len(vals) < 2:
            continue
        kde = gaussian_kde(np.log10(vals) if log_x else vals, bw_method="scott")
        eval_pts = np.log10(x_eval) if log_x else x_eval
        y = kde(eval_pts)
        if floor is not None:
            y = y + kde(2.0 * floor - eval_pts)
        ax.plot(x_eval, y, color=color, linewidth=LINE_WIDTH, linestyle=ls, label=label)
    if log_x:
        ax.set_xscale("log")
    ax.set_xlim(x_eval[0], x_eval[-1])
    ax.set_ylim(bottom=0)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Density")
    ax.legend(fontsize=7, framealpha=0.7)
    ax.grid(True, which="both" if log_x else "major", linestyle=":", linewidth=0.4,
            alpha=0.5)
    return n_m, n_f


def main() -> None:
    run = fig_io.FigureRun(CONTRACT)
    ath = run.read("phase_a", CHAR_PATH,
                   columns=["athlete_id", "sex", "median_season_body_mass_kg", "n_ays",
                            "n_rides_total"])
    ray = run.read("phase_a", RAY_PATH, columns=["athlete_id", "year", "sex", "rides_per_ay"])
    m, f = ath.filter(pl.col("sex") == "male"), ath.filter(pl.col("sex") == "female")
    m_ray, f_ray = ray.filter(pl.col("sex") == "male"), ray.filter(pl.col("sex") == "female")
    _log(f"[step_21] male athletes: {m.height:,}, female: {f.height:,}")

    fig, axes = plt.subplots(2, 2, figsize=(FIG_W_INCHES, FIG_H_INCHES))
    panels = [
        draw_kde(axes[0, 0], m["median_season_body_mass_kg"].to_numpy(),
                 f["median_season_body_mass_kg"].to_numpy(), xlabel="Body mass (kg)"),
        draw_bar(axes[0, 1], m["n_ays"].to_numpy().astype(int),
                 f["n_ays"].to_numpy().astype(int), xlabel="Athlete-years per athlete"),
        draw_kde(axes[1, 0], m["n_rides_total"].to_numpy().astype(float),
                 f["n_rides_total"].to_numpy().astype(float),
                 xlabel="Total rides per athlete", floor=0.0),
    ]
    for n_m, n_f in panels:
        run.number("n_male_athletes", n_m)
        run.number("n_female_athletes", n_f)
    n_m, n_f = draw_kde(axes[1, 1], m_ray["rides_per_ay"].to_numpy().astype(float),
                        f_ray["rides_per_ay"].to_numpy().astype(float),
                        xlabel="Rides per athlete-year", floor=0.0)
    run.number("n_male_ays", n_m)
    run.number("n_female_ays", n_f)

    fig.suptitle("Athlete characteristics", fontsize=12)
    fig_io.typeset_text(fig)
    fig.tight_layout()
    for path in run.save(fig):
        _log(f"[step_21] wrote {path.name}")
    plt.close(fig)


def present(frames: dict, out_dir: Path) -> None:
    """Draw this figure from `frames` ("<source>:outputs/<file>" -> DataFrame) into out_dir."""
    with fig_io.session(frames, out_dir, Path(__file__).resolve().parent / "contracts"):
        main()

if __name__ == "__main__":
    main()
