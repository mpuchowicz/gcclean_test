"""Step 16b -- cohort MMP figure, before vs after cleaning.

Two panels in absolute watts, one curve per athlete-year (AY).

  BEFORE = every AY in stage 16a's cohort_mmp_before_gcod: GoldenCheetah's own per-ride
           MMP arrays from the OpenData JSON, per-AY season max, capped at T_JOIN_S. It
           contains the survivors and everything later cut, artefacts included.
  AFTER  = the surviving GCclean AYs: stage 02's per_ay_mmp_wkg_clean times each AY's
           median body mass from the build's ay_median_weights_step20f (the same
           rows the deposit ships as athlete_years).

Both panels share a semilog x-axis (1 s to T_JOIN_S) and a linear y-axis from 0 whose
upper limit is the after-panel maximum x 1.02, with identical limits (HALT otherwise) and
y tick labels printed on both panels. Before AYs above it are counted
(offscale_curves), the count is printed in the before panel, and each is marked with a
caret at the top edge. The two panels use different MMP kernels and substrates; the
manuscript figure legend says so (no methods text is drawn in the image).

Printed numbers (numbers.json): the before N, the after N, each panel's drawn-curve count
(printed only when it differs from N) and the before count above the y-limit. The
y-limit is a figure-side presentation value, so that last count rests on a threshold that
is not a deposited value; numbers.json says so.

Inputs: phase_a outputs/cohort_mmp_before_gcod.parquet,
phase_a outputs/per_ay_mmp_wkg_clean.parquet, build outputs/ay_median_weights_step20f.parquet.

# Failure modes this code guards against (each would otherwise give a plausible-looking wrong value):
# - Shared y-limit clipping data.
#   Handling: the limit comes from the after maximum, so no surviving AY is clipped (HALT
#   if one would be); before AYs above it are counted, printed and marked.
# - Before/after panels drawn with different MMP kernels and substrates.
#   Handling: stated in the manuscript figure legend.
# - Body mass read from an undeclared source.
#   Handling: read through FigureRun.read("build", ...), which refuses at save any input
#   the contract does not declare.
# - After-panel join or null filter dropping AYs uncounted.
#   Handling: the figure HALTs unless every surviving AY joins to a usable body mass.
# - Panel N counting AYs that are never drawn.
#   Handling: the title states the drawn count beside N whenever they differ.
# - A NaN defeating the shared y-max.
#   Handling: the max is taken over finite values only; none HALTs.
"""
from __future__ import annotations

from pathlib import Path

from gcclean.presentation import fig_io  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402

from gcclean.phase_a.config import T_JOIN_S  # noqa: E402

CONTRACT      = "stage_16b"
ALPHA         = 0.08
LINE_WIDTH    = 0.3
FIG_W_INCHES  = 13.0
FIG_H_INCHES  = 6.0


def _log(msg: str) -> None:
    print(msg, flush=True)


def offscale_curves(segs: list[np.ndarray], y_max: float) -> tuple[int, np.ndarray]:
    """(number of polylines with any point above y_max, duration of each one's maximum)."""
    xs = [float(s[int(np.argmax(s[:, 1])), 0]) for s in segs if float(s[:, 1].max()) > y_max]
    return len(xs), np.asarray(xs, dtype=float)


def _curves(df: pl.DataFrame) -> list[np.ndarray]:
    """One (n, 2) [duration, watts] polyline per AY, sorted by duration; only finite,
    positive points, and only AYs with >= 2 of them."""
    segs: list[np.ndarray] = []
    for _key, g in df.sort("duration_s").group_by(["athlete_id", "year"],
                                                   maintain_order=True):
        d = g["duration_s"].to_numpy().astype(float)
        w = g["mmp_w"].to_numpy().astype(float)
        m = np.isfinite(d) & np.isfinite(w) & (d > 0) & (w > 0)
        if m.sum() >= 2:
            segs.append(np.column_stack([d[m], w[m]]))
    return segs


def main() -> None:
    run = fig_io.FigureRun(CONTRACT)

    before = run.read("phase_a", "outputs/cohort_mmp_before_gcod.parquet",
                      columns=["athlete_id", "year", "duration_s", "mmp_w"])
    n_before = run.number("n_before_ays", before.select(["athlete_id", "year"]).unique().height)
    _log(f"[step_16] before (GCOD AYs with MMP): {n_before:,}")

    surv_wkg = run.read("phase_a", "outputs/per_ay_mmp_wkg_clean.parquet",
                        columns=["athlete_id", "year", "duration_s", "mmp_wkg"])
    ay_weight = run.read("build", "outputs/ay_median_weights_step20f.parquet",
                         columns=["athlete_id", "year", "median_body_mass_kg"])
    if ay_weight.select(["athlete_id", "year"]).is_duplicated().any():
        raise SystemExit("\n[step_16] HALT: ay_median_weights_step20f repeats an "
                         "(athlete_id, year); the join would fan out.\n")
    surv_dr = surv_wkg.filter((pl.col("duration_s") > 0) & (pl.col("duration_s") <= T_JOIN_S))
    n_surv_pre_weight = surv_dr.select(["athlete_id", "year"]).unique().height
    after = (surv_dr
             .join(ay_weight, on=["athlete_id", "year"], how="inner")
             .with_columns(mmp_w=(pl.col("mmp_wkg").cast(pl.Float64)
                                  * pl.col("median_body_mass_kg")))
             .filter(pl.col("mmp_w").is_not_null()))
    n_after_join = after.select(["athlete_id", "year"]).unique().height
    if n_after_join != n_surv_pre_weight:
        raise SystemExit(f"\n[step_16] HALT: {n_surv_pre_weight - n_after_join:,} of "
                         f"{n_surv_pre_weight:,} surviving AYs have no usable "
                         f"median_body_mass_kg in ay_median_weights_step20f; the after panel "
                         f"would not be the surviving cohort.\n")
    n_after = run.number("n_after_ays", n_after_join)
    _log(f"[step_16] after (GCclean surviving AYs): {n_after:,}")

    seg_before = _curves(before)
    seg_after = _curves(after.select(["athlete_id", "year", "duration_s", "mmp_w"]))
    n_drawn_before = run.number("n_before_drawn", len(seg_before))
    n_drawn_after = run.number("n_after_drawn", len(seg_after))
    _log(f"[step_16] before: {n_before:,} AYs, {n_drawn_before:,} drawn")
    _log(f"[step_16] after: {n_after:,} AYs, {n_drawn_after:,} drawn")

    finite = after["mmp_w"].to_numpy()
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        raise SystemExit("\n[step_16] HALT: no finite after-panel watts; the shared "
                         "y-limit cannot be set.\n")
    y_max = float(finite.max()) * 1.02
    x_min = 1.0
    x_max = float(min(T_JOIN_S, max(before["duration_s"].max(), after["duration_s"].max())))

    n_off_after, _ = offscale_curves(seg_after, y_max)
    if n_off_after:
        raise SystemExit(f"\n[step_16] HALT: {n_off_after} after-panel AY(s) exceed the "
                         f"y-limit built from the after max.\n")
    n_off_before, x_off_before = offscale_curves(seg_before, y_max)
    run.number("n_before_above_ylimit", n_off_before)
    _log(f"[step_16] before: {n_off_before:,} of {n_drawn_before:,} drawn AYs exceed the "
         f"shared y-limit {y_max:.1f} W")

    fig, axes = plt.subplots(1, 2, figsize=(FIG_W_INCHES, FIG_H_INCHES),
                             sharex=True, sharey=True)
    if n_off_before:
        axes[0].scatter(x_off_before, np.full(x_off_before.shape, y_max * 0.995),
                        marker="^", s=10, color="black", alpha=0.35, clip_on=False,
                        zorder=3)
    for ax, segs, title in (
        (axes[0], seg_before, "Before cleaning (GCOD)"),
        (axes[1], seg_after, "After cleaning (GCclean)"),
    ):
        ax.add_collection(LineCollection(segs, colors="black",
                                         linewidths=LINE_WIDTH, alpha=ALPHA))
        ax.set_xscale("log")
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(0, y_max)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Duration (s)")
        ax.set_ylabel("MMP (W)")
        ax.tick_params(axis="y", labelleft=True)   # shared axes, labelled on both panels
        ax.grid(True, which="both", alpha=0.15)
    if axes[0].get_xlim() != axes[1].get_xlim() or axes[0].get_ylim() != axes[1].get_ylim():
        raise SystemExit("\n[step_16] HALT: the before and after panels' axis limits differ.\n")
    fig.suptitle("Cohort MMP before and after cleaning", fontsize=12)
    fig_io.typeset_text(fig)
    fig.tight_layout()
    for path in run.save(fig):
        _log(f"[step_16] wrote {path.name}")
    plt.close(fig)


def present(frames: dict, out_dir: Path) -> None:
    """Draw this figure from `frames` ("<source>:outputs/<file>" -> DataFrame) into out_dir."""
    with fig_io.session(frames, out_dir, Path(__file__).resolve().parent / "contracts"):
        main()

if __name__ == "__main__":
    main()
