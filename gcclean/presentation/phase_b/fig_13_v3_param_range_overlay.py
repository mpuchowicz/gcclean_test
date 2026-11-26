"""fig_13_v3_param_range_overlay -- V3: GCclean OmPD parameter distributions vs published
cyclist cohorts (manuscript figure).

Four panels (Pmax, W', CP, A, absolute units): a histogram of the ok fits' values, the
median and p01/p99 lines, the disclosure counts, and a forest-style stack
of published-source center/spread markers above it, shaped and shaded by construct.

Inputs (phase B outputs): outputs/per_athlete_ompd_params.parquet (fit_status == "ok"
rows; the histogram), outputs/v3_published_reference_values.parquet (the published
sources), outputs/v3_param_range_check.parquet (median, p01/p99, disclosure counts).
Display constants GCCLEAN_COL_BY_PARAM / UNIT_BY_PARAM come from step 13.

Printed numbers (numbers.json): per parameter gcclean_p50, n_gcclean, n_bound_pinned,
n_non_identifiable and the non-finite count dropped from the histogram; each published
source's label, n and (when off-scale) center.

# Failure modes this code guards against (each would otherwise give a plausible-looking wrong value):
# - Displayed statistics recomputed after a silent non-finite drop.
#   Handling: median, p01 and p99 are the gcclean_p50 / p01 / p99; each panel
#   prints n, bound-pinned, non-identifiable and the non-finite count dropped; a null
#   extreme is not drawn.
# - A center marker clipped silently outside the axis while its spread overlaps it.
#   Handling: the center is checked on its own and gets its own off-scale arrow.
"""
from __future__ import annotations

import re
from pathlib import Path

from gcclean.presentation import fig_io  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from gcclean.phase_b.step_13 import GCCLEAN_COL_BY_PARAM, UNIT_BY_PARAM  # noqa: E402

CONTRACT = "fig_13"

CONSTRUCT_MARKER = {
    "fitted_asymptote":     ("o", "0.1"),
    "fresh_max_sprint":     ("s", "0.4"),
    "field_mmp_percentile": ("^", "0.65"),
}
CONSTRUCT_LEGEND_LABEL = {
    "fitted_asymptote":     "fitted CP-model asymptote",
    "fresh_max_sprint":     "fresh 3 s max sprint",
    "field_mmp_percentile": "field MMP (raw record power)",
}
# Stacked source rows: start (a multiple of the histogram's y-max) and per-row step.
ROW_START = 1.02
ROW_STEP  = 0.12


def _log(msg: str) -> None:
    print(msg, flush=True)


def deposited_summary(check: pl.DataFrame, parameter: str) -> dict:
    """The deposited v3_param_range_check row for one OmPD parameter. RAISES unless exactly
    one per_athlete_percentile row exists with a p50 and the counts."""
    rows = check.filter((pl.col("parameter") == parameter)
                        & (pl.col("value_type") == "per_athlete_percentile"))
    if rows.height != 1:
        raise ValueError(f"[fig_13] {rows.height} v3_param_range_check rows for {parameter}")
    row = rows.row(0, named=True)
    for c in ("gcclean_p50", "n_gcclean", "n_bound_pinned", "n_non_identifiable"):
        if row[c] is None:
            raise ValueError(f"[fig_13] null {c} for {parameter} in v3_param_range_check")
    return row


LABEL_ZORDER = 8     # source labels sit on an opaque box above every line and marker
PARAM_DISPLAY = {"Pmax": r"P$_\mathrm{max}$", "Wprime": "W′", "CP": "CP", "A": "A"}


def display_source(label: str) -> str:
    """One citation style on the figure: a slash list of authors ("Spragg/Leo/Swart 2023")
    prints as "Spragg et al. 2023"; every other label prints as deposited."""
    return re.sub(r"^([^/\s]+)/\S+ (\d{4})", r"\1 et al. \2", label)


def _draw_offscale_arrow(ax, x_lo, x_hi, y, side_below, color, label):
    """Arrow tip on the axis edge, tail inside the range, label beside it."""
    edge_x = x_lo if side_below else x_hi
    inward = 0.05 * (x_hi - x_lo)
    tail_x = edge_x + inward if side_below else edge_x - inward
    ax.annotate("", xy=(edge_x, y), xytext=(tail_x, y),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.6), zorder=6,
                annotation_clip=False)
    label_x = tail_x + (inward * 0.15 if side_below else -inward * 0.15)
    ax.annotate(label, (label_x, y), fontsize=9.5, va="center",
                ha="left" if side_below else "right", color="0.25", annotation_clip=False,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.5), zorder=LABEL_ZORDER)


def plot_param_comparison(fits_ok: pl.DataFrame, published: pl.DataFrame, check: pl.DataFrame,
                          record=None):
    """Draw the four panels; `record(key, value)` receives every printed number. Returns
    the figure."""
    record = record or (lambda k, v: v)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 12,
                         "axes.labelsize": 11, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 7.4))   # laid out near print width
    seen_constructs: set[str] = set()
    p50s, ns, pinned, nonid, dropped, sources = {}, {}, {}, {}, {}, []

    for ax, parameter in zip(axes.flatten(), list(GCCLEAN_COL_BY_PARAM)):
        col, unit = GCCLEAN_COL_BY_PARAM[parameter], UNIT_BY_PARAM[parameter]
        raw = fits_ok[col].to_numpy().astype(float)
        vals = raw[np.isfinite(raw)]
        n_dropped = int(raw.size - vals.size)
        _log(f"[fig_13] {parameter}: {n_dropped} non-finite value(s) dropped from the histogram")
        s = deposited_summary(check, parameter)
        p50s[parameter], ns[parameter] = s["gcclean_p50"], s["n_gcclean"]
        pinned[parameter], nonid[parameter] = s["n_bound_pinned"], s["n_non_identifiable"]
        dropped[parameter] = n_dropped
        src = published.filter(pl.col("parameter") == parameter)

        x_lo, x_hi = float(vals.min()), float(vals.max())
        pad = 0.04 * (x_hi - x_lo)
        x_lo, x_hi = x_lo - pad, x_hi + pad
        ax.hist(vals, bins=60, range=(x_lo, x_hi), color="0.75", edgecolor="white", alpha=0.85)
        y_hist_max = ax.get_ylim()[1]
        ax.set_ylim(0, y_hist_max * (1.0 + ROW_STEP * max(src.height, 1)))
        ax.set_xlim(x_lo, x_hi)
        ax.axvline(s["gcclean_p50"], color="black", lw=1.4,
                   label="GCclean median", zorder=5)
        for p_line in (s["gcclean_p01"], s["gcclean_p99"]):
            if p_line is not None:
                ax.axvline(p_line, color="black", lw=0.8, ls="--", zorder=5)

        for i, row in enumerate(src.iter_rows(named=True)):
            y = y_hist_max * (ROW_START + ROW_STEP * i)
            marker, color = CONSTRUCT_MARKER[row["construct"]]
            seen_constructs.add(row["construct"])
            entry = {"parameter": parameter, "source_label": row["source_label"], "n": row["n"]}
            below, above = row["spread_hi"] < x_lo, row["spread_lo"] > x_hi
            if below or above:
                entry["center"] = row["center"]
                _draw_offscale_arrow(ax, x_lo, x_hi, y, below, color,
                                     f"{display_source(row['source_label'])}: "
                                     f"{row['center']:.0f} {unit} (off-scale)")
            else:
                lo, hi = max(row["spread_lo"], x_lo), min(row["spread_hi"], x_hi)
                ax.plot([lo, hi], [y, y], color=color, lw=1.6, zorder=4)
                c_below, c_above = row["center"] < x_lo, row["center"] > x_hi
                if c_below or c_above:
                    entry["center"] = row["center"]
                    _draw_offscale_arrow(ax, x_lo, x_hi, y, c_below, color,
                                         f"{display_source(row['source_label'])}: "
                                         f"{row['center']:.0f} {unit} (center off-scale)")
                else:
                    ax.scatter([row["center"]], [y], marker=marker, s=55, color=color,
                               edgecolor="black", linewidths=0.5, zorder=6)
                    right_half = (row["center"] - x_lo) > (2 / 3) * (x_hi - x_lo)
                    ax.annotate(display_source(row["source_label"]),
                                (lo, y) if right_half else (hi, y),
                                xytext=(-8, 0) if right_half else (8, 0),
                                textcoords="offset points", fontsize=9.5, va="center",
                                ha="right" if right_half else "left", color="0.25",
                                bbox=dict(facecolor="white", edgecolor="none", pad=0.5),
                                zorder=LABEL_ZORDER)
            sources.append(entry)

        ax.set_xlabel(f"{PARAM_DISPLAY[parameter]} ({unit})")
        ax.set_ylabel("Count (GCclean athletes)")
        if parameter == "Wprime":
            handles, _labels = ax.get_legend_handles_labels()
            handles += [plt.Line2D([0], [0], marker=CONSTRUCT_MARKER[c][0],
                                   color=CONSTRUCT_MARKER[c][1], linestyle="", markersize=7,
                                   markeredgecolor="black", markeredgewidth=0.5,
                                   label=CONSTRUCT_LEGEND_LABEL[c])
                        for c in ("fitted_asymptote", "fresh_max_sprint", "field_mmp_percentile")
                        if c in seen_constructs]
            fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False)

    record("gcclean_p50", p50s)
    record("n_gcclean", ns)
    record("n_bound_pinned", pinned)
    record("n_non_identifiable", nonid)
    record("n_nonfinite_dropped", dropped)
    record("published_sources", sources)
    fig.suptitle("GCclean OmPD parameter distributions vs published cyclist cohorts",
                 fontsize=12, y=0.995)
    fig_io.typeset_text(fig)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    return fig


def main() -> None:
    run = fig_io.FigureRun(CONTRACT)
    fits_ok = (run.read("phase_b", "outputs/per_athlete_ompd_params.parquet")
               .filter(pl.col("fit_status") == "ok"))
    published = run.read("phase_b", "outputs/v3_published_reference_values.parquet")
    check = run.read("phase_b", "outputs/v3_param_range_check.parquet")
    fig = plot_param_comparison(fits_ok, published, check, record=run.number)
    for path in run.save(fig):
        _log(f"[fig_13] wrote {path.name}")
    plt.close(fig)


def present(frames: dict, out_dir: Path) -> None:
    """Draw this figure from `frames` ("<source>:outputs/<file>" -> DataFrame) into out_dir."""
    with fig_io.session(frames, out_dir, Path(__file__).resolve().parent / "contracts"):
        main()

if __name__ == "__main__":
    main()
