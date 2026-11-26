"""Step 19b -- cohort flow figure (CONSORT-style).

A vertical flow diagram: one box per screening stage with the remaining athlete-years
(AYs) and athletes, and the removed counts beside each transition arrow. Every count is a
cell of stage 19a's cohort_flow_table; the figure recounts nothing. The funnel order is
step 19a's own STAGE_LABELS.

Inputs (phase A outputs): outputs/cohort_flow_table.parquet,
outputs/characterization_cohort_ays.parquet (the delivered cohort, for the terminus check).

Printed numbers (numbers.json): every stage's n_ays, n_athletes, removed_ays,
removed_athletes, as deposited.

# Failure modes this code guards against (each would otherwise give a plausible-looking wrong value):
# - Figure/table taxonomy drift.
#   Handling: the order is step 19a's STAGE_LABELS (imported); a missing stage HALTs.
# - Funnel terminus disagreeing with the delivered cohort.
#   Handling: the terminal n_ays must equal the characterization_cohort_ays row count;
#   a mismatch HALTs. Step 19a owns this invariant; this is a
#   duplicate assertion.
"""
from __future__ import annotations

from pathlib import Path

from gcclean.presentation import fig_io  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

from gcclean.phase_a.step_19a import STAGE_LABELS as _CANON_STAGES  # noqa: E402

CONTRACT     = "stage_19b"
FIG_W_INCHES = 7.5
FIG_H_INCHES = 11.0

BOX_W        = 0.48   # box width in axes-fraction coords
BOX_H        = 0.062  # box height (sized so the 11-row funnel fits [0, 1])
BOX_X        = 0.24   # left edge of the main column (phase brackets sit to its left)
GAP          = 0.020  # gap between a box bottom and the next box top

REMOVED_X     = 0.88
REMOVED_BOX_W = 0.20
REMOVED_BOX_H = 0.048

BOX_FC      = "white"
BOX_EC      = "black"
BOX_LW      = 0.9
REMOVED_FC  = "0.92"
REMOVED_EC  = "0.55"
ARROW_COLOR = "black"
ARROW_LW    = 0.9

# Multi-line box labels, the manuscript Methods' names (Screening pipeline); a stage not
# listed falls back to the table's `label` column. A filter removes rides; the AYs under a
# filter box are those its ride removals left below the Cut 1 ride counts.
STAGE_LABELS = {
    "raw":               "Full GoldenCheetah\nOpenData corpus",
    "cut0_bodymass":     "Cut 0 (body mass)",
    "cut1_ridecount":    "Cut 1 (ride volume)",
    "filt_unusable":     "Unusable files (filter)",
    "filt_plausibility": "MMP recording artifacts (filter)",
    "cut2_floor":        "Cut 2 (implausibly low power)",
    "cut3_volatility":   "Cut 3 (implausibly\nconsistent power)",
    "cut4_ceiling":      "Cut 4 (implausibly high power)",
    "cut5_highvol":      "Cut 5 (single dominant ride)",
    "filt_spike":        "MMP-artifact check repeated\nafter Cuts 4 and 5 (filter)",
    "hmm_gate":          "Active window, mean-power floor\n(filter) and final recount (Cut 1)",
}

# Phase grouping (Methods, Screening pipeline): (title, first stage, last stage), drawn as
# a bracket to the left of the boxes. The raw corpus box sits above the phases.
PHASES = [
    ("Phase 1\nCleaning", "cut0_bodymass", "filt_unusable"),
    ("Phase 2\nPlausibility of\nmaximal efforts", "filt_plausibility", "filt_spike"),
    ("Phase 3\nTrimming to\nactive riding", "hmm_gate", "hmm_gate"),
]
BRACKET_X = 0.215   # bracket spine, axes fraction (boxes start at BOX_X)
BRACKET_TICK = 0.008


def _log(msg: str) -> None:
    print(msg, flush=True)


def draw_box(ax, x, y, w, h, label, n_ays, n_athletes, fontsize=8):
    ax.add_patch(mpatches.FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.01", facecolor=BOX_FC, edgecolor=BOX_EC,
        linewidth=BOX_LW, transform=ax.transAxes, clip_on=False))
    cx, cy = x + w / 2, y + h / 2
    ax.text(cx, cy + 0.012, label, ha="center", va="center", fontsize=fontsize,
            transform=ax.transAxes, fontweight="bold")
    ax.text(cx, cy - 0.022, f"{n_ays:,} AYs  |  {n_athletes:,} athletes",
            ha="center", va="center", fontsize=fontsize - 1, transform=ax.transAxes)


def _removed_count(n: int) -> str:
    """A removed count with its minus sign; zero stays "0"."""
    return f"−{n:,}" if n else "0"


def draw_removed(ax, x, y, w, h, removed_ays, removed_athletes, fontsize=7):
    if removed_ays == 0 and removed_athletes == 0:
        return
    ax.add_patch(mpatches.FancyBboxPatch(
        (x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.01", facecolor=REMOVED_FC,
        edgecolor=REMOVED_EC, linewidth=0.7, transform=ax.transAxes, clip_on=False))
    ax.text(x, y, f"{_removed_count(removed_ays)} AYs\n"
                  f"{_removed_count(removed_athletes)} athletes",
            ha="center", va="center", fontsize=fontsize, transform=ax.transAxes,
            color="0.25")


def ordered_stages(df) -> list[dict]:
    """The table's rows in STAGE_LABELS order; HALTs on a missing canonical stage."""
    order = [stage for stage, _ in _CANON_STAGES]
    rows = {r["stage"]: r for r in df.iter_rows(named=True)}
    missing = [s for s in order if s not in rows]
    if missing:
        raise SystemExit(f"\n[step_19] HALT: cohort_flow_table is missing canonical "
                         f"stage(s) {missing}.\n")
    return [rows[s] for s in order]


def main() -> None:
    run = fig_io.FigureRun(CONTRACT)
    stages = ordered_stages(run.read("phase_a", "outputs/cohort_flow_table.parquet"))
    delivered = run.read("phase_a", "outputs/characterization_cohort_ays.parquet",
                         columns=["athlete_id", "year"]).height
    if stages[-1]["n_ays"] != delivered:
        raise SystemExit(f"\n[step_19] HALT: funnel terminus {stages[-1]['n_ays']:,} AYs "
                         f"!= delivered cohort {delivered:,} (characterization_cohort_ays).\n")
    run.number("stage_counts", [
        {k: r[k] for k in ("stage", "n_ays", "n_athletes", "removed_ays", "removed_athletes")}
        for r in stages])

    n_stages = len(stages)
    total_h = n_stages * BOX_H + (n_stages - 1) * GAP
    top_y = 1.0 - (1.0 - total_h) / 2

    fig, ax = plt.subplots(figsize=(FIG_W_INCHES, FIG_H_INCHES))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    box_edges = []
    for i, row in enumerate(stages):
        y_top = top_y - i * (BOX_H + GAP)
        y_bot = y_top - BOX_H
        box_edges.append((y_top, y_bot))
        draw_box(ax, BOX_X, y_bot, BOX_W, BOX_H, STAGE_LABELS.get(row["stage"], row["label"]),
                 row["n_ays"], row["n_athletes"])

    cx = BOX_X + BOX_W / 2
    for i in range(n_stages - 1):
        arrow_top = box_edges[i][1]
        arrow_bot = box_edges[i + 1][0]
        ax.annotate("", xy=(cx, arrow_bot), xytext=(cx, arrow_top),
                    xycoords="axes fraction", textcoords="axes fraction",
                    arrowprops=dict(arrowstyle="-|>", color=ARROW_COLOR, lw=ARROW_LW))
        mid_y = (arrow_top + arrow_bot) / 2
        nxt = stages[i + 1]
        draw_removed(ax, REMOVED_X, mid_y, REMOVED_BOX_W, REMOVED_BOX_H,
                     nxt["removed_ays"], nxt["removed_athletes"])
        ax.annotate("", xy=(REMOVED_X - REMOVED_BOX_W / 2, mid_y), xytext=(cx, mid_y),
                    xycoords="axes fraction", textcoords="axes fraction",
                    arrowprops=dict(arrowstyle="-", color="0.55", lw=0.6))

    index = {row["stage"]: i for i, row in enumerate(stages)}
    for title, first, last in PHASES:
        y_hi = box_edges[index[first]][0] + 0.004
        y_lo = box_edges[index[last]][1] - 0.004
        ax.plot([BRACKET_X + BRACKET_TICK, BRACKET_X, BRACKET_X, BRACKET_X + BRACKET_TICK],
                [y_hi, y_hi, y_lo, y_lo], color="black", lw=0.8, transform=ax.transAxes,
                clip_on=False)
        ax.text(BRACKET_X - 0.012, (y_hi + y_lo) / 2, title, ha="right", va="center",
                fontsize=7.5, transform=ax.transAxes, linespacing=1.15)

    ax.text(0.5, top_y + 0.022, "Cohort flow", ha="center", va="bottom", gid=fig_io.FIGURE_TITLE_GID,
            transform=ax.transAxes)
    fig_io.typeset_text(fig)
    for path in run.save(fig):
        _log(f"[step_19] wrote {path.name}")
    plt.close(fig)


def present(frames: dict, out_dir: Path) -> None:
    """Draw this figure from `frames` ("<source>:outputs/<file>" -> DataFrame) into out_dir."""
    with fig_io.session(frames, out_dir, Path(__file__).resolve().parent / "contracts"):
        main()

if __name__ == "__main__":
    main()
