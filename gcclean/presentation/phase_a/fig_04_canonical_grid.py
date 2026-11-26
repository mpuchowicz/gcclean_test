"""fig_04_canonical_grid -- the canonical 28-anchor grid on the pooled mean curve
(diagnostic figure).

Inputs (phase A outputs): pop_mean_mmp_wkg_clean (pooled stratum: duration_s,
mmp_wkg_mean), mmp_grid_canonical (duration_s, mmp_wkg_ref). Output: step_04_canonical_grid.

Printed numbers: the anchor count, a row count of mmp_grid_canonical (numbers.json).

# Failure modes this code guards against (each would otherwise give a plausible-looking wrong value):
# - A deposit read from a source the figure does not declare. Handling: every read is
#   FigureRun.read, which refuses at save any input the contract does not declare.
# - Interpolated reference points drawn as data. Handling: the anchors at 2700 s
#   and 5400 s, which are not native durations, are drawn with an open marker.
"""
from __future__ import annotations

from pathlib import Path

from gcclean.presentation import fig_io  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

CONTRACT = "fig_04"


def _log(msg: str) -> None:
    print(msg, flush=True)


def main() -> None:
    run = fig_io.FigureRun(CONTRACT)
    pooled = (run.read("phase_a", "outputs/pop_mean_mmp_wkg_clean.parquet",
                       columns=["stratum", "duration_s", "mmp_wkg_mean"])
              .filter(pl.col("stratum") == "pooled").sort("duration_s"))
    d = pooled["duration_s"].to_numpy().astype(float)
    p = pooled["mmp_wkg_mean"].to_numpy().astype(float)
    grid = run.read("phase_a", "outputs/mmp_grid_canonical.parquet").sort("anchor_idx")
    anchor_d = grid["duration_s"].to_numpy()
    anchor_p = grid["mmp_wkg_ref"].to_numpy()
    native = np.isin(anchor_d.astype(float), d)
    n_anchors = run.number("n_anchors", grid.height)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.semilogx(d, p, "-", color="0.15", linewidth=1.8,
                label="GCclean pooled mean curve (zero-inclusive MMP, 1 s to 2 h)")
    ax.plot(anchor_d[native], anchor_p[native], "o", color="0.15", markersize=6,
            label=f"Grid anchors (n={n_anchors})")
    ax.plot(anchor_d[~native], anchor_p[~native], "o", color="0.15", markerfacecolor="white",
            markersize=6, label="Anchors between native durations (interpolated, display only)")
    ax.set_xlabel("Duration (s, log scale)")
    ax.set_ylabel("Power (W/kg)")
    ax.set_title("Canonical 28-anchor grid")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="upper right")
    fig.tight_layout()
    for path in run.save(fig):
        _log(f"[fig_04] wrote {path.name}")
    plt.close(fig)


def present(frames: dict, out_dir: Path) -> None:
    """Draw this figure from `frames` ("<source>:outputs/<file>" -> DataFrame) into out_dir."""
    with fig_io.session(frames, out_dir, Path(__file__).resolve().parent / "contracts"):
        main()

if __name__ == "__main__":
    main()
