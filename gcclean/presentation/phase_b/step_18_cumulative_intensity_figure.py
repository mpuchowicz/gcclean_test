"""Step 18 -- athlete-relative cumulative intensity figure (Figure 4).

Two panels, pedalling time (left) and work (right): the cumulative share, from the hardest
intensity to the easiest, on one x axis in two joined segments (stage 15c):
  - 1 s to 2 h: the duration the athlete could sustain at that power (log scale), read
    through the athlete's own FPCA-modelled power-duration curve;
  - below the athlete's FPCA-modelled 2 h power: the percentage of that power, 100% down
    to 0%.
Nothing on the axis is extrapolated. Each panel draws the equal-weight mean over athletes
and the 25th-75th percentile band (each athlete's curve is the mean of their seasons).

Input (phase B outputs, stage 15c): outputs/cumulative_duration_cohort.parquet.

Printed numbers (numbers.json): the athlete count, and the mean share of pedalling time and of
work at or above the athlete's FPCA-modelled 2 h power (the cohort row at the 2 h anchor), each a deposited cell.

# Failure modes this code guards against (each would otherwise give a plausible-looking wrong value):
# - The two segments drawn as one continuous duration axis.
#   Handling: the join is marked, each segment is labelled in its own unit, and the
#   fraction segment's ticks are percentages.
# - A grid row placed by the wrong coordinate.
#   Handling: plot_x HALTs unless each row carries exactly the coordinate of its segment
#   (duration_s in the duration segment, fraction_of_modelled_2h_power in the fraction
#   segment) and the resulting x is strictly increasing.
# - A printed number not a deposited cell.
#   Handling: the 2 h shares are read from the cohort row at the last anchor; HALT unless
#   exactly one such row exists.
"""
from __future__ import annotations

from pathlib import Path

from gcclean.presentation import fig_io  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from gcclean.phase_b.config import N_DATA_REGION_ANCHORS, T_JOIN_S  # noqa: E402

CONTRACT = "stage_18"
COHORT = "outputs/cumulative_duration_cohort.parquet"
FIG_W_INCHES = 7.0      # two panels stacked, each at full width
FIG_H_INCHES = 7.5
LOG_JOIN = float(np.log10(T_JOIN_S))
DURATION_TICKS = ((1, "1 s"), (10, "10 s"), (60, "1 min"), (300, "5 min"), (1200, "20 min"),
                  (3600, "1 h"), (7200, "2 h"))
FRACTION_TICKS = (0.75, 0.5, 0.25, 0.0)
FRACTION_SPAN = 1.6     # x width of the fraction segment, in log10-duration units (display only)


def _log(msg: str) -> None:
    print(msg, flush=True)


def plot_x(cohort: pl.DataFrame) -> np.ndarray:
    """The x coordinate of each grid row: log10 duration in the duration segment,
    log10 T_JOIN_S + FRACTION_SPAN * (1 - fraction) in the fraction segment. HALTs unless each row carries
    exactly its segment's coordinate and x strictly increases."""
    seg = cohort["segment"].to_list()
    d = cohort["duration_s"].to_list()
    f = cohort["fraction_of_modelled_2h_power"].to_list()
    x = []
    for s, dd, ff in zip(seg, d, f):
        if s == "duration" and dd is not None and ff is None and dd > 0:
            x.append(float(np.log10(dd)))
        elif s == "fraction_of_modelled_2h_power" and dd is None and ff is not None and 0 <= ff < 1:
            x.append(LOG_JOIN + FRACTION_SPAN * (1.0 - float(ff)))
        else:
            raise SystemExit(f"[step_18] grid row with segment {s!r}, duration_s {dd!r}, "
                             f"fraction_of_modelled_2h_power {ff!r}")
    x = np.asarray(x)
    if not np.all(np.diff(x) > 0):
        raise SystemExit("[step_18] grid x is not strictly increasing")
    return x


def two_hour_row(cohort: pl.DataFrame) -> dict:
    rows = cohort.filter(pl.col("anchor_idx") == N_DATA_REGION_ANCHORS - 1)
    if rows.height != 1 or rows["duration_s"][0] != T_JOIN_S:
        raise SystemExit(f"[step_18] expected one cohort row at the {int(T_JOIN_S)} s anchor, "
                         f"got {rows.height}")
    return rows.row(0, named=True)


def draw_panel(ax, x: np.ndarray, cohort: pl.DataFrame, what: str, title: str) -> None:
    col = f"cum_share_{what}"
    mean = cohort[f"mean_{col}"].to_numpy() * 100
    lo, hi = cohort[f"p25_{col}"].to_numpy() * 100, cohort[f"p75_{col}"].to_numpy() * 100
    ax.fill_between(x, lo, hi, color="0.8", linewidth=0, label="25th-75th percentile")
    ax.plot(x, mean, color="black", linewidth=1.6, label="Mean")
    ax.axvline(LOG_JOIN, color="0.35", linestyle=":", linewidth=0.9)
    ax.set_xlim(0.0, LOG_JOIN + FRACTION_SPAN)
    ax.set_ylim(0, 100)
    ticks = ([np.log10(t) for t, _ in DURATION_TICKS]
             + [LOG_JOIN + FRACTION_SPAN * (1 - f) for f in FRACTION_TICKS])
    labels = [lab for _, lab in DURATION_TICKS] + [f"{int(f * 100)}%" for f in FRACTION_TICKS]
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels, fontsize=7)
    ax.set_xlabel("Sustainable duration   |   % of FPCA-modelled 2 h power", fontsize=8)
    ax.set_ylabel(f"Cumulative share of {title.lower()} (%)", fontsize=8)
    ax.set_title(title, fontsize=10)
    ax.grid(True, alpha=0.2)


def main() -> None:
    run = fig_io.FigureRun(CONTRACT)
    cohort = run.read("phase_b", COHORT).sort("grid_idx")
    x = plot_x(cohort)
    row = two_hour_row(cohort)
    n_ath = run.number("n_athletes", int(cohort["n_athletes"][0]))
    share_t = run.number("mean_share_pedalling_time_at_or_above_modelled_2h_power",
                         float(row["mean_cum_share_pedalling_time"]))
    share_w = run.number("mean_share_work_at_or_above_modelled_2h_power",
                         float(row["mean_cum_share_work"]))
    _log(f"[step_18] {n_ath} athletes; at or above FPCA-modelled 2 h power: pedalling time {share_t:.3f}, "
         f"work {share_w:.3f}")

    fig, axes = plt.subplots(2, 1, figsize=(FIG_W_INCHES, FIG_H_INCHES))
    draw_panel(axes[0], x, cohort, "pedalling_time", "Pedalling time")
    draw_panel(axes[1], x, cohort, "work", "Work")
    axes[0].legend(fontsize=7, loc="upper left")
    fig.suptitle("Pedalling time and work by athlete-relative intensity")
    fig_io.typeset_text(fig)
    fig.tight_layout()
    for path in run.save(fig):
        _log(f"[step_18] wrote {path.name}")
    plt.close(fig)


def present(frames: dict, out_dir: Path) -> None:
    """Draw this figure from `frames` ("<source>:outputs/<file>" -> DataFrame) into out_dir."""
    with fig_io.session(frames, out_dir, Path(__file__).resolve().parent / "contracts"):
        main()

if __name__ == "__main__":
    main()
