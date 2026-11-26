"""Step 17 -- FPCA modes-of-variation figure.

Four panels (FPC1-FPC4): the population mean curve perturbed by +/- k SD of each
component's score, k in {0.5, 1.0, 1.5, 2.0}, on shared axes. The mean curve is the
FPCA mean in log10 W/kg, back-transformed: a geometric mean, so the legend says so (semilog x 1-7200 s, linear
y from 0). Greyscale; bands run light (-2 SD) to dark (+2 SD); mean curve black.

    curve_wkg = 10 ** (mean_log + k * SD_c * phi_c),   SD_c = sqrt(eigenvalue_c)

SD_c is the standard deviation of component c's inner-product score over the fitted
athlete mean curves (the unconstrained fit), not the empirical SD of the deposited
per-athlete QP scores; the two agree except on the constraint-active subset.

Inputs: phase B outputs/fpca_basis.parquet, outputs/fpca_variance_explained.parquet;
phase A outputs/mmp_grid_canonical.parquet (the data-region durations).

Printed numbers (numbers.json): each panel's variance_fraction, as a percent.

# Failure modes this code guards against (each would otherwise give a plausible-looking wrong value):
# - "SD" ambiguous between sqrt(eigenvalue) and the empirical QP score SD.
#   Handling: code, docstring and contract state SD = sqrt(eigenvalue).
# - A per-panel sign flip disagreeing with the deposited scores.
#   Handling: no display flip; the sign is pinned at stage 07.
# - FPC4 read as part of the model.
#   Handling: its panel title carries an asterisk.
# - Basis and grid durations disagreeing.
#   Handling: _basis_array RAISES unless the component's durations equal the grid's.
"""
from __future__ import annotations

from pathlib import Path

from gcclean.presentation import fig_io  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from gcclean.phase_b.config import N_COMPONENTS, T_JOIN_S  # noqa: E402

CONTRACT     = "stage_17"
T_MAX_S      = T_JOIN_S
K_VALUES     = [2.0, 1.5, 1.0, 0.5]
# 8 bands from -2 SD (light) to +2 SD (dark), monotone.
GREY_8       = [0.90, 0.80, 0.70, 0.60, 0.50, 0.40, 0.30, 0.20]
LINE_WIDTH   = 1.2
FIG_W_INCHES = 7.0
FIG_H_INCHES = 6.0


def _log(msg: str) -> None:
    print(msg, flush=True)


def _basis_array(basis: pl.DataFrame, component: str, durations: np.ndarray) -> np.ndarray:
    """Component values aligned to `durations` (ascending anchor order); RAISES unless
    the component's data-region durations equal `durations`."""
    sub = (basis.filter(pl.col("component") == component)
           .filter(pl.col("duration_s") <= int(T_MAX_S)).sort("anchor_idx"))
    if sub["duration_s"].to_numpy().astype(float).tolist() != durations.tolist():
        raise ValueError(f"component {component!r}: data-region durations differ from the "
                         f"phase A grid ({sub.height} rows vs {len(durations)} anchors)")
    return sub["value"].to_numpy().astype(float)


def main() -> None:
    run = fig_io.FigureRun(CONTRACT)
    basis = run.read("phase_b", "outputs/fpca_basis.parquet")
    var_df = run.read("phase_b", "outputs/fpca_variance_explained.parquet").sort("component_idx")
    grid = (run.read("phase_a", "outputs/mmp_grid_canonical.parquet")
            .filter(pl.col("duration_s") <= int(T_MAX_S)).sort("anchor_idx"))
    durations = grid["duration_s"].to_numpy().astype(float)
    sd_scores = np.sqrt(var_df["eigenvalue"].to_numpy())
    var_fracs = run.number("variance_fraction", var_df["variance_fraction"].to_list())
    if len(var_fracs) != N_COMPONENTS:
        raise SystemExit(f"[step_17] {len(var_fracs)} variance rows, N_COMPONENTS={N_COMPONENTS}")

    mean_log = _basis_array(basis, "mean", durations)
    phis = [_basis_array(basis, f"FPC{c + 1}", durations) for c in range(N_COMPONENTS)]

    # Shared y_max over both score directions of every component and k.
    y_max = 0.0
    for c in range(N_COMPONENTS):
        for k in K_VALUES:
            for sign in (1.0, -1.0):
                y_max = max(y_max, float(np.nanmax(
                    10 ** (mean_log + sign * k * sd_scores[c] * phis[c]))))
    y_max = float(np.ceil(y_max))
    _log(f"[step_17] shared y_max = {y_max:.1f} W/kg")

    fig, axes = plt.subplots(2, 2, figsize=(FIG_W_INCHES, FIG_H_INCHES), sharex=True,
                             sharey=True)
    axes_flat = axes.flatten()
    mean_wkg = 10 ** mean_log
    for c in range(N_COMPONENTS):
        ax, phi = axes_flat[c], phis[c]
        lo = {k: 10 ** (mean_log - k * sd_scores[c] * phi) for k in K_VALUES}
        hi = {k: 10 ** (mean_log + k * sd_scores[c] * phi) for k in K_VALUES}
        bands = [
            (lo[2.0], lo[1.5], GREY_8[0]), (lo[1.5], lo[1.0], GREY_8[1]),
            (lo[1.0], lo[0.5], GREY_8[2]), (lo[0.5], mean_wkg, GREY_8[3]),
            (mean_wkg, hi[0.5], GREY_8[4]), (hi[0.5], hi[1.0], GREY_8[5]),
            (hi[1.0], hi[1.5], GREY_8[6]), (hi[1.5], hi[2.0], GREY_8[7]),
        ]
        for y1, y2, grey in bands:
            ax.fill_between(durations, y1, y2, color=str(grey), linewidth=0)
        ax.plot(durations, mean_wkg, color="black", linewidth=LINE_WIDTH)
        ax.set_xscale("log")
        ax.set_xlim(durations.min(), durations.max())
        ax.set_ylim(0, y_max)
        suffix = "*" if c == 3 else ""
        ax.set_title(f"FPC {c + 1}{suffix}")
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{int(x):,}"))
        ax.grid(True, which="both", linestyle=":", linewidth=0.4, alpha=0.5)
        if c in (0, 2):
            ax.set_ylabel("Power (W/kg)")
        if c in (2, 3):
            ax.set_xlabel("Duration (s)")

    axes_flat[0].legend(handles=[
        mpatches.Patch(facecolor=str(GREY_8[7]), label="+2 SD"),
        mpatches.Patch(facecolor=str(GREY_8[4]), label="+0.5 SD"),
        plt.Line2D([0], [0], color="black", linewidth=LINE_WIDTH, label="mean curve"),
        mpatches.Patch(facecolor=str(GREY_8[3]), label="−0.5 SD"),
        mpatches.Patch(facecolor=str(GREY_8[0]), label="−2 SD"),
    ], fontsize=7, loc="upper right", framealpha=0.9)
    fig.suptitle("FPCA modes of variation", fontsize=12)
    fig_io.typeset_text(fig)
    fig.tight_layout()
    for path in run.save(fig):
        _log(f"[step_17] wrote {path.name}")
    plt.close(fig)


def present(frames: dict, out_dir: Path) -> None:
    """Draw this figure from `frames` ("<source>:outputs/<file>" -> DataFrame) into out_dir."""
    with fig_io.session(frames, out_dir, Path(__file__).resolve().parent / "contracts"):
        main()

if __name__ == "__main__":
    main()
