"""Step 20 -- reference W/kg percentile figure.

One panel, the pooled stratum (the manuscript figure shows the
pooled plot; the male and female percentiles stay in the deposit and the caption points to
them), showing stage 08's reference W/kg MMP percentile bands on a semilog x axis:

    5th-95th  : lightest fill
    10th-90th : medium fill
    25th-75th : darkest fill
    50th      : solid black line
    1st / 99th: thin dashed lines, only where stage 08 publishes them

The x axis stops at 7200 s (data-region anchors only). Stage 08 nulls a percentile p
unless n_used * min(p, 1-p) >= PERCENTILE_MIN_TAIL_COUNT, so a stratum's 1st/99th may be
null; that line is then absent, and y_max uses the highest supported upper percentile (99,
else 97.5, else 95).

Input (phase B outputs): outputs/reference_wkg_pointwise_percentiles.parquet.

Printed numbers (numbers.json): the pooled n, the stratum's deposited n_athletes_total (for
the caption; the figure prints no count).

# Failure modes this code guards against (each would otherwise give a plausible-looking wrong value):
# - Negative reference percentile hidden by a clamp.
#   Handling: a negative value HALTs.
# - Null (unsupported) extreme percentiles read as zero or crashing the axis.
#   Handling: upper_reference_curve falls back 99 -> 97.5 -> 95 and HALTs only if none
#   is finite; draw_panel skips an all-null extreme line.
# - A panel n that is not one deposited value.
#   Handling: stratum_n RAISES unless the stratum carries exactly one n_athletes_total.
"""
from __future__ import annotations

from pathlib import Path

from gcclean.presentation import fig_io  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

CONTRACT     = "stage_20"
REF_PATH     = "outputs/reference_wkg_pointwise_percentiles.parquet"
FIG_W_INCHES = 6.0
FIG_H_INCHES = 4.0
MAX_DUR_S    = 7200
STRATA       = ("pooled",)

BAND_FILLS = [(5.0, 95.0, "0.82"), (10.0, 90.0, "0.68"), (25.0, 75.0, "0.50")]
MEDIAN_COLOR  = "black"
EXTREME_COLOR = "black"
EXTREME_LW    = 0.7
EXTREME_LS    = "--"
MEDIAN_LW     = 1.4
STRATUM_TITLES = {"pooled": "Pooled", "male": "Male", "female": "Female"}
UPPER_FALLBACK_PERCENTILES = (99.0, 97.5, 95.0)


def _log(msg: str) -> None:
    print(msg, flush=True)


def _pivot_stratum(df: pl.DataFrame, stratum: str) -> tuple[np.ndarray, dict[float, np.ndarray]]:
    """(durations, {percentile: values}) for one stratum, data region only."""
    sub = (df.filter((pl.col("stratum") == stratum) & (pl.col("duration_s") <= MAX_DUR_S))
           .sort("duration_s"))
    durations = sub["duration_s"].unique().sort().to_numpy().astype(float)
    pct_map: dict[float, np.ndarray] = {}
    for pct in sub["percentile"].unique().to_list():
        vals = sub.filter(pl.col("percentile") == pct).sort("duration_s")["mmp_wkg"] \
            .to_numpy().astype(float)
        finite = vals[np.isfinite(vals)]
        if finite.size and finite.min() < 0:
            raise SystemExit(f"\n[step_20] HALT: negative reference percentile "
                             f"({finite.min():.4f} W/kg) at stratum={stratum}, "
                             f"percentile={pct}.\n")
        pct_map[float(pct)] = vals
    return durations, pct_map


def upper_reference_curve(pct_map: dict[float, np.ndarray], stratum: str) -> float:
    """Max over the highest percentile with any finite value (99, else 97.5, else 95).
    HALTs if none is finite."""
    for pct in UPPER_FALLBACK_PERCENTILES:
        vals = pct_map.get(pct)
        if vals is None:
            continue
        finite = vals[np.isfinite(vals)]
        if finite.size:
            return float(finite.max())
    raise SystemExit(f"\n[step_20] HALT: stratum={stratum} has no finite value at any of "
                     f"the percentiles {UPPER_FALLBACK_PERCENTILES}; cannot set y_max.\n")


def stratum_n(df: pl.DataFrame, stratum: str) -> int:
    """The stratum's deposited n_athletes_total; RAISES unless it is one value."""
    vals = df.filter(pl.col("stratum") == stratum)["n_athletes_total"].unique().to_list()
    if len(vals) != 1 or vals[0] is None:
        raise ValueError(f"[step_20] {stratum}: n_athletes_total is not one value: {vals[:3]}")
    return int(vals[0])


def draw_panel(ax, stratum: str, durations, pct_map, n_athletes: int, y_max: float) -> None:
    for lo, hi, color in BAND_FILLS:
        ax.fill_between(durations, pct_map[lo], pct_map[hi], color=color, linewidth=0)
    unsupported = []
    for pct in (1.0, 99.0):
        if not np.any(np.isfinite(pct_map[pct])):
            unsupported.append(pct)
            continue
        ax.plot(durations, pct_map[pct], color=EXTREME_COLOR, linewidth=EXTREME_LW,
                linestyle=EXTREME_LS, label=f"{pct:g}th")
    ax.plot(durations, pct_map[50.0], color=MEDIAN_COLOR, linewidth=MEDIAN_LW, label="50th")
    ax.set_xscale("log")
    ax.set_xlim(durations.min(), durations.max())
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{int(x):,}"))
    ax.set_ylim(0, y_max)
    ax.set_xlabel("Duration (s)")
    ax.set_title(STRATUM_TITLES[stratum])
    ax.grid(True, which="both", linestyle=":", linewidth=0.4, alpha=0.5)


def main() -> None:
    run = fig_io.FigureRun(CONTRACT)
    df = run.read("phase_b", REF_PATH)
    per = {s: _pivot_stratum(df, s) for s in STRATA}
    ns = run.number("n_athletes_total", {s: stratum_n(df, s) for s in STRATA})
    y_max = max(upper_reference_curve(per[s][1], s) for s in STRATA)
    y_max = float(np.ceil(y_max / 2) * 2)

    fig, ax = plt.subplots(figsize=(FIG_W_INCHES, FIG_H_INCHES))
    draw_panel(ax, "pooled", per["pooled"][0], per["pooled"][1], ns["pooled"], y_max)
    ax.set_title("")    # one panel: the figure title names it
    ax.set_ylabel("Power (W·kg⁻¹)")
    fig.suptitle("Reference percentile envelopes", fontsize=12)
    fig_io.typeset_text(fig)
    fig.tight_layout()
    for path in run.save(fig):
        _log(f"[step_20] wrote {path.name}")
    plt.close(fig)


def present(frames: dict, out_dir: Path) -> None:
    """Draw this figure from `frames` ("<source>:outputs/<file>" -> DataFrame) into out_dir."""
    with fig_io.session(frames, out_dir, Path(__file__).resolve().parent / "contracts"):
        main()

if __name__ == "__main__":
    main()
