"""fig_07_eigenfunctions -- the fitted FPCA mean function and eigenfunctions in log10 W/kg
fit space (diagnostic figure).

Input (phase B outputs): outputs/fpca_basis.parquet. Output: step_07_eigenfunctions.
Step 17's figure shows the same basis as modes of variation (mean +/- k SD).

# Failure modes this code guards against (each would otherwise give a plausible-looking wrong value):
# - A deposit read from a source the figure does not declare. Handling: every read is
#   FigureRun.read, which refuses at save any input the contract does not declare.
# - Otherwise a plot of the deposit; no number is printed.
"""
from __future__ import annotations

from pathlib import Path

from gcclean.presentation import fig_io  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import polars as pl  # noqa: E402

from gcclean.phase_b.config import N_COMPONENTS  # noqa: E402

CONTRACT = "fig_07"


def _log(msg: str) -> None:
    print(msg, flush=True)


def main() -> None:
    run = fig_io.FigureRun(CONTRACT)
    basis = run.read("phase_b", "outputs/fpca_basis.parquet")

    fig, (ax_mean, ax_fpc) = plt.subplots(1, 2, figsize=(13, 5))
    mean_rows = basis.filter(pl.col("component") == "mean").sort("anchor_idx")
    ax_mean.semilogx(mean_rows["duration_s"], mean_rows["value"], "-", color="steelblue",
                     linewidth=1.8)
    ax_mean.set_xlabel("Duration (s, log scale)")
    ax_mean.set_ylabel("log10(W/kg)")
    ax_mean.set_title("Mean function")
    ax_mean.grid(True, which="both", alpha=0.3)

    colors = plt.cm.tab10.colors
    for k in range(N_COMPONENTS):
        rows = basis.filter(pl.col("component") == f"FPC{k + 1}").sort("anchor_idx")
        if rows.height == 0:
            raise SystemExit(f"[fig_07] fpca_basis has no FPC{k + 1} rows")
        ax_fpc.semilogx(rows["duration_s"], rows["value"], "-", color=colors[k % len(colors)],
                        linewidth=1.6, label=f"FPC{k + 1}")
    ax_fpc.axhline(0.0, color="gray", linewidth=0.7, alpha=0.5)
    ax_fpc.set_xlabel("Duration (s, log scale)")
    ax_fpc.set_ylabel("Eigenfunction loading")
    ax_fpc.set_title(f"Eigenfunctions (FPC1-{N_COMPONENTS})")
    ax_fpc.grid(True, which="both", alpha=0.3)
    ax_fpc.legend(loc="best", fontsize=9)

    fig.suptitle("Pooled FPCA basis (data-region fit)")
    fig.tight_layout()
    for path in run.save(fig):
        _log(f"[fig_07] wrote {path.name}")
    plt.close(fig)


def present(frames: dict, out_dir: Path) -> None:
    """Draw this figure from `frames` ("<source>:outputs/<file>" -> DataFrame) into out_dir."""
    with fig_io.session(frames, out_dir, Path(__file__).resolve().parent / "contracts"):
        main()

if __name__ == "__main__":
    main()
