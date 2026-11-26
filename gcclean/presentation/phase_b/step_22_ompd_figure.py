"""Step 22 -- OmPD parametric model figure.

Population. Stage 10 describes the fit_status == "ok" fits and discloses failed fits
(n_fit_failed). This figure follows the same policy: a failed fit is excluded from the
line and the scatter (so they stay one population) and its count is printed; only "no ok
fit at all" HALTs. The fitted athlete set must equal phase A's 28-anchor athlete set
(stage 09 fits every cohort athlete); a membership mismatch HALTs.

Top panel   : the mean over ok-fit athletes of phase A's athlete mean W/kg curves at the
              28 data-region anchors (scatter), and the pointwise mean of each ok
              athlete's own fitted OmPD curve (line). The line is a mean of curves, not
              the model at the mean parameters. The max relative gap between them at the
              anchors is bounded by STEP22_MAX_REL_GAP_TOL (HALT above) and logged.
Bottom row  : KDEs of Pmax, W', CP and A over the FREE fits only (ok, no parameter at
              its limit, identifiable), a stated subset of all ok fits. The A panel is
              reflected about 0 and draws the A-pinned fits as a separate spike at 0
              labelled with their n. The footer gives the free n of the ok n, the
              exclusions, the A-pinned count, the A > 0 fits in neither the A density
              nor the spike, and the count of ok fits whose Pmax exceeds the athlete
              mean curve's 1 s value (structural: Pmax is the t -> 0 asymptote).

Inputs: phase A outputs/per_athlete_mmp_wkg_28anchor.parquet; phase B
outputs/per_athlete_ompd_params.parquet, outputs/per_athlete_ompd_param_descriptives.parquet.

Printed numbers (numbers.json): every count in the legend, the spike label and the
footer. Each is a count of per_athlete_ompd_params rows; where stage 10 deposits the same
count (n_athletes_used, n_fit_failed, n_any_at_limit, A's n_bound_pinned,
n_pmax_above_mean_1s), the figure HALTs unless the two agree.

# Failure modes this code guards against (each would otherwise give a plausible-looking wrong value):
# - Non-finite values dropped from a KDE uncounted.
#   Handling: counted, logged and printed on the panel.
# - Pinned / non-identifiable fits pooled into the parameter KDEs.
#   Handling: free_fit_mask keeps only free fits; the A-pinned fits are a separate spike.
# - Scatter and line drawn from different populations.
#   Handling: check_same_population anti-joins both ways (HALT); the scatter is then
#   restricted to ok-fit athletes and re-checked.
# - Figure densities read as stage 10's population.
#   Handling: kde_population_counts gives every exclusion count; the footer states them.
# - Curve/scatter gap unbounded.
#   Handling: check_max_gap HALTs above STEP22_MAX_REL_GAP_TOL.
# - Pmax above the mean-curve 1 s value.
#   Handling: the count comes from stage 09's Pmax_above_mean_1s and is printed;
#   pmax_above_mean_1s recomputes the set from the curves and main HALTs on disagreement.
# - Missing / null marker columns defaulting to "clean".
#   Handling: free_fit_mask RAISES on an absent marker column or a null marker.
# - A printed count disagreeing with stage 10's deposited count.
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

from gcclean.phase_b.config import N_DATA_REGION_ANCHORS, STEP22_MAX_REL_GAP_TOL, T_JOIN_S  # noqa: E402
from gcclean.phase_b.ompd import OMPD_PARAM_NAMES, ompd_curve  # noqa: E402

CONTRACT     = "stage_22"
ATH_MMP_PATH = "outputs/per_athlete_mmp_wkg_28anchor.parquet"
ATH_FIT_PATH = "outputs/per_athlete_ompd_params.parquet"
DESCR_PATH   = "outputs/per_athlete_ompd_param_descriptives.parquet"
FIG_W_INCHES = 9.0
FIG_H_INCHES = 5.5
COLOR_DATA   = "black"
COLOR_FIT    = "0.55"
LINE_W_FIT   = 2.2
LINE_W_DATA  = 1.4
N_EVAL       = 500
MAX_DUR_FIT  = int(T_JOIN_S)

LIMIT_COLS = tuple(f"{p}_at_limit" for p in OMPD_PARAM_NAMES)
MARKER_COLS = (*LIMIT_COLS, "non_identifiable", "Pmax_above_mean_1s")


def _log(msg: str) -> None:
    print(msg, flush=True)


def mean_of_fitted_curves(ath: pl.DataFrame, t: np.ndarray) -> np.ndarray:
    """Pointwise mean over athletes of each athlete's own fitted OmPD curve (W/kg)."""
    if ath.height == 0:
        raise ValueError("[step_22] mean_of_fitted_curves: no fits to average")
    t = np.asarray(t, dtype=float)
    acc = np.zeros_like(t)
    for pmax, wp, cp, a in ath.select(["Pmax_wkg", "Wprime_jkg", "CP_wkg", "A_wkg"]).iter_rows():
        acc += ompd_curve(t, pmax, wp, cp, a)
    return acc / ath.height


def pmax_above_mean_1s(ath: pl.DataFrame, ath_mmp: pl.DataFrame) -> pl.DataFrame:
    """Ok fits whose Pmax exceeds the athlete mean curve's value at the shortest anchor.
    Returns athlete_id, Pmax_wkg, mmp_1s_wkg, excess_wkg. RAISES if a fitted athlete has
    no shortest-anchor value. A cross-check of stage 09's Pmax_above_mean_1s."""
    t_min = ath_mmp["duration_s"].min()
    obs = (ath_mmp.filter(pl.col("duration_s") == t_min)
           .select(["athlete_id", pl.col("mmp_wkg").alias("mmp_1s_wkg")]))
    joined = ath.select(["athlete_id", "Pmax_wkg"]).join(obs, on="athlete_id", how="left")
    n_missing = joined["mmp_1s_wkg"].null_count()
    if n_missing:
        raise ValueError(f"[step_22] {n_missing} fitted athlete(s) have no mean-curve value "
                         f"at the shortest anchor ({t_min} s)")
    return (joined.filter(pl.col("Pmax_wkg") > pl.col("mmp_1s_wkg"))
            .with_columns((pl.col("Pmax_wkg") - pl.col("mmp_1s_wkg")).alias("excess_wkg")))


def check_same_population(scatter_ids: pl.Series, fit_ids: pl.Series) -> None:
    """HALT unless the two athlete sets are the same (anti-join both ways)."""
    a = pl.DataFrame({"athlete_id": scatter_ids.cast(pl.String)}).unique()
    b = pl.DataFrame({"athlete_id": fit_ids.cast(pl.String)}).unique()
    only_scatter = a.join(b, on="athlete_id", how="anti")
    only_fit = b.join(a, on="athlete_id", how="anti")
    if only_scatter.height or only_fit.height:
        raise SystemExit(
            f"\n[step_22] HALT: the scatter and the OmPD line are different populations: "
            f"{only_scatter.height} scatter athlete(s) without a fit (e.g. "
            f"{only_scatter['athlete_id'].head(3).to_list()}), {only_fit.height} fitted "
            f"athlete(s) absent from the scatter (e.g. "
            f"{only_fit['athlete_id'].head(3).to_list()}).\n")


def check_max_gap(p_fit_at_anchors: np.ndarray, p_data: np.ndarray,
                  t_data: np.ndarray) -> tuple[float, float, float]:
    """(max |gap| W/kg, max relative gap, anchor s of the max relative gap). HALTs when
    the max relative gap exceeds STEP22_MAX_REL_GAP_TOL."""
    gap = np.abs(np.asarray(p_fit_at_anchors, float) - np.asarray(p_data, float))
    rel = gap / np.abs(np.asarray(p_data, float))
    if not (np.isfinite(gap).all() and np.isfinite(rel).all()):
        raise SystemExit("\n[step_22] HALT: non-finite curve/scatter gap.\n")
    i = int(np.argmax(rel))
    if rel[i] > STEP22_MAX_REL_GAP_TOL:
        raise SystemExit(
            f"\n[step_22] HALT: the mean of fitted curves departs from the mean curve "
            f"value by {rel[i]:.1%} ({gap[i]:.3f} W/kg) at {t_data[i]:.0f} s, above "
            f"STEP22_MAX_REL_GAP_TOL={STEP22_MAX_REL_GAP_TOL:.0%}.\n")
    return float(gap.max()), float(rel[i]), float(t_data[i])


def free_fit_mask(ath: pl.DataFrame) -> np.ndarray:
    """Boolean mask over ok fits: no parameter at its limit AND identifiable. RAISES on
    an absent marker column or a null marker."""
    missing = [c for c in MARKER_COLS if c not in ath.columns]
    if missing:
        raise ValueError(f"[step_22] marker column(s) {missing} absent from the OmPD table")
    for c in MARKER_COLS:
        if ath[c].null_count():
            raise ValueError(f"[step_22] {ath[c].null_count()} null {c!r} on ok fits")
    any_lim = ath.select(pl.any_horizontal(list(LIMIT_COLS))).to_series().to_numpy()
    non_id = ath["non_identifiable"].to_numpy()
    return (~any_lim.astype(bool)) & (~non_id.astype(bool))


def kde_population_counts(ath: pl.DataFrame, free: np.ndarray) -> dict[str, int]:
    """Counts over the ok fits behind the KDE subset: n_ok, n_free, n_excluded,
    n_at_limit (any parameter), n_nonid_only, n_a_pinned, n_a_pos_excluded. RAISES
    unless n_excluded == n_at_limit + n_nonid_only."""
    any_lim = ath.select(pl.any_horizontal(list(LIMIT_COLS))).to_series().to_numpy().astype(bool)
    non_id = ath["non_identifiable"].to_numpy().astype(bool)
    a_pin = ath["A_at_limit"].to_numpy().astype(bool)
    free = np.asarray(free, dtype=bool)
    out = {
        "n_ok": int(ath.height),
        "n_free": int(free.sum()),
        "n_excluded": int((~free).sum()),
        "n_at_limit": int(any_lim.sum()),
        "n_nonid_only": int((non_id & ~any_lim).sum()),
        "n_a_pinned": int(a_pin.sum()),
        "n_a_pos_excluded": int((~free & ~a_pin).sum()),
    }
    if out["n_excluded"] != out["n_at_limit"] + out["n_nonid_only"]:
        raise ValueError(f"[step_22] KDE exclusion counts do not add up: {out}")
    return out


def check_against_descriptives(descr: pl.DataFrame, counts: dict[str, int]) -> None:
    """HALT unless the figure's counts equal stage 10's deposited pooled per_kg counts."""
    def cell(parameter: str, col: str) -> int:
        vals = (descr.filter((pl.col("stratum") == "pooled") & (pl.col("parameter") == parameter)
                             & (pl.col("unit") == "per_kg"))[col].unique().to_list())
        if len(vals) != 1 or vals[0] is None:
            raise SystemExit(f"[step_22] descriptives {parameter}/{col} is not one value: {vals}")
        return int(vals[0])
    pairs = {
        "n_ok": cell("Pmax", "n_athletes_used"),
        "n_failed": cell("Pmax", "n_fit_failed"),
        "n_at_limit": cell("Pmax", "n_any_at_limit"),
        "n_a_pinned": cell("A", "n_bound_pinned"),
        "n_ext": cell("Pmax", "n_pmax_above_mean_1s"),
    }
    bad = {k: (counts[k], v) for k, v in pairs.items() if counts[k] != v}
    if bad:
        raise SystemExit(f"\n[step_22] HALT: figure counts differ from stage 10's deposit "
                         f"(figure, deposit): {bad}\n")


def draw_fit_panel(ax, t_data, p_data, t_fit, p_fit, line_label: str) -> None:
    ax.scatter(t_data, p_data, color=COLOR_DATA, s=12, zorder=2,
               label="Cohort mean MMP")
    ax.plot(t_fit, p_fit, color=COLOR_FIT, linewidth=LINE_W_FIT, linestyle="-",
            label=line_label, zorder=3)
    ax.set_xscale("log")
    ax.set_xlim(t_data.min(), t_data.max())
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{int(x):,}"))
    ax.set_ylim(0, None)
    ax.set_xlabel("Duration (s)")
    ax.set_ylabel("Power (W·kg⁻¹)")
    ax.set_title("Population-mean MMP vs OmPD")
    ax.legend(fontsize=8, framealpha=0.7)
    ax.grid(True, which="both", linestyle=":", linewidth=0.4, alpha=0.5)


def kde_density(vals: np.ndarray, x_eval: np.ndarray, floor: float | None = None) -> np.ndarray:
    """Gaussian KDE (Scott bandwidth). With `floor`, reflected about it: f(x) +
    f(2*floor - x) for x >= floor, 0 below, so it integrates to 1 over [floor, inf)."""
    kde = gaussian_kde(vals, bw_method="scott")
    x_eval = np.asarray(x_eval, dtype=float)
    if floor is None:
        return kde(x_eval)
    y = kde(x_eval) + kde(2.0 * floor - x_eval)
    return np.where(x_eval >= floor, y, 0.0)


def draw_kde_panel(ax, vals: np.ndarray, xlabel: str, title: str, floor: float | None = None,
                   legend: str | None = None, spike_n: int | None = None,
                   spike_x: float = 0.0) -> None:
    """KDE over `vals` (the free fits); `spike_n` draws the pinned fits as a separate
    labelled spike at `spike_x`, never folded into the density."""
    n_raw = vals.size
    vals = vals[np.isfinite(vals)]
    n_dropped = n_raw - vals.size
    _log(f"[step_22] {title}: {n_dropped} non-finite value(s) dropped from the KDE")
    if n_dropped:
        ax.text(0.02, 0.97, f"{n_dropped:,} non-finite dropped", transform=ax.transAxes,
                ha="left", va="top", fontsize=6)
    if vals.size < 2:
        raise ValueError(f"[step_22] {title}: {vals.size} free fit(s); a KDE needs >= 2")
    x_min, x_max = vals.min(), vals.max()
    if spike_n:
        x_min = min(x_min, spike_x)
    pad = (x_max - x_min) * 0.08
    x_lo = x_min - pad
    if floor is not None and x_lo < floor:
        x_lo = floor
    x_eval = np.linspace(x_lo, x_max + pad, N_EVAL)
    y = kde_density(vals, x_eval, floor=floor)
    ax.plot(x_eval, y, color=COLOR_DATA, linewidth=LINE_W_DATA, label=legend if legend else None)
    ax.fill_between(x_eval, 0, y, color="0.70", alpha=0.4)
    y_top = float(y.max()) * 1.15
    if spike_n:
        # no key: the A = 0 bar is explained in the manuscript figure legend
        ax.vlines([spike_x], 0, y_top * 0.9, color="0.25", linewidth=3.0)
    ax.set_xlim(x_eval[0], x_eval[-1])
    ax.set_ylim(0, y_top)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Density")
    ax.set_title(title)
    if legend:
        ax.legend(fontsize=6, framealpha=0.7, loc="upper right")
    ax.grid(True, axis="y", linestyle=":", linewidth=0.4, alpha=0.5)


def _anchor_means(ath_mmp: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    pop = (ath_mmp.group_by("duration_s").agg(pl.col("mmp_wkg").mean().alias("m"))
           .sort("duration_s"))
    return pop["duration_s"].to_numpy().astype(float), pop["m"].to_numpy().astype(float)


def main() -> None:
    run = fig_io.FigureRun(CONTRACT)
    ath_mmp = (run.read("phase_a", ATH_MMP_PATH, columns=["athlete_id", "duration_s", "mmp_wkg"])
               .filter(pl.col("duration_s") <= MAX_DUR_FIT))
    t_data, _ = _anchor_means(ath_mmp)
    if len(t_data) != N_DATA_REGION_ANCHORS or float(t_data.max()) > MAX_DUR_FIT:
        raise SystemExit(f"\n[step_22] HALT: scatter grid is {len(t_data)} anchors up to "
                         f"{float(t_data.max()):.0f} s, expected {N_DATA_REGION_ANCHORS} "
                         f"data-region anchors <= {MAX_DUR_FIT} s.\n")

    fits_all = run.read("phase_b", ATH_FIT_PATH)
    check_same_population(ath_mmp["athlete_id"], fits_all["athlete_id"])
    ath = fits_all.filter(pl.col("fit_status") == "ok")
    n_failed = fits_all.height - ath.height
    _log(f"[step_22] per-athlete fits: {ath.height:,} ok, {n_failed:,} failed")
    if ath.height == 0:
        raise SystemExit("\n[step_22] HALT: no fit_status == 'ok' fit; neither the line nor "
                         "any density can be drawn.\n")
    ath_mmp = ath_mmp.filter(pl.col("athlete_id").is_in(ath["athlete_id"].to_list()))
    check_same_population(ath_mmp["athlete_id"], ath["athlete_id"])
    t_data, p_data = _anchor_means(ath_mmp)

    t_fit = np.logspace(np.log10(t_data.min()), np.log10(t_data.max()), N_EVAL)
    p_fit = mean_of_fitted_curves(ath, t_fit)
    max_gap, max_rel, t_gap = check_max_gap(mean_of_fitted_curves(ath, t_data), p_data, t_data)
    _log(f"[step_22] mean of fitted curves vs mean curve value: max |gap| {max_gap:.3f} W/kg; "
         f"max relative gap {max_rel:.1%} at {t_gap:.0f} s (tolerance "
         f"{STEP22_MAX_REL_GAP_TOL:.0%}); logged, not printed")

    free = free_fit_mask(ath)
    n_ext = int(ath["Pmax_above_mean_1s"].sum())
    over = pmax_above_mean_1s(ath, ath_mmp)
    if over.height != n_ext or set(over["athlete_id"].to_list()) != set(
            ath.filter(pl.col("Pmax_above_mean_1s"))["athlete_id"].to_list()):
        raise SystemExit(f"\n[step_22] HALT: stage 09's Pmax_above_mean_1s ({n_ext}) "
                         f"disagrees with the recomputation from the curves "
                         f"({over.height}).\n")
    cnt = kde_population_counts(ath, free)
    check_against_descriptives(run.read("phase_b", DESCR_PATH),
                               {**cnt, "n_failed": n_failed, "n_ext": n_ext})
    run.number("n_ok_fits", cnt["n_ok"])
    run.number("n_failed_fits", n_failed)
    run.number("n_free_fits", cnt["n_free"])
    run.number("n_any_at_limit", cnt["n_at_limit"])
    run.number("n_non_identifiable_only", cnt["n_nonid_only"])
    run.number("n_a_pinned", cnt["n_a_pinned"])
    run.number("n_a_pos_excluded", cnt["n_a_pos_excluded"])
    run.number("n_pmax_above_mean_1s", n_ext)
    _log(f"[step_22] KDEs on {cnt['n_free']}/{cnt['n_ok']} free fits (excluded "
         f"{cnt['n_excluded']}: {cnt['n_at_limit']} at a limit, {cnt['n_nonid_only']} "
         f"non-identifiable only); A-pinned spike n={cnt['n_a_pinned']}; "
         f"Pmax above the mean-curve 1 s value: {n_ext}")

    ath_free = ath.filter(pl.Series(free))
    fig = plt.figure(figsize=(FIG_W_INCHES, FIG_H_INCHES))
    gs = fig.add_gridspec(2, 4, wspace=0.55, hspace=0.45, height_ratios=[1.4, 1])
    ax_fit = fig.add_subplot(gs[0, :])
    ax_pmax, ax_wp, ax_cp, ax_a = (fig.add_subplot(gs[1, i]) for i in range(4))
    draw_fit_panel(ax_fit, t_data, p_data, t_fit, p_fit, line_label="OmPD fit")
    draw_kde_panel(ax_pmax, ath_free["Pmax_wkg"].to_numpy(), r"P$_\mathrm{max}$ (W·kg⁻¹)",
                   r"P$_\mathrm{max}$")
    draw_kde_panel(ax_wp, ath_free["Wprime_jkg"].to_numpy(), "W′ (J·kg⁻¹)",
                   "W′")
    draw_kde_panel(ax_cp, ath_free["CP_wkg"].to_numpy(), "CP (W·kg⁻¹)", "CP")
    draw_kde_panel(ax_a, ath_free["A_wkg"].to_numpy(), "A (W·kg⁻¹)", "A",
                   floor=0.0, spike_n=cnt["n_a_pinned"], spike_x=0.0)
    fig.suptitle("OmPD parameter distributions", fontsize=12)
    fig_io.typeset_text(fig)
    for path in run.save(fig):
        _log(f"[step_22] wrote {path.name}")
    plt.close(fig)


def present(frames: dict, out_dir: Path) -> None:
    """Draw this figure from `frames` ("<source>:outputs/<file>" -> DataFrame) into out_dir."""
    with fig_io.session(frames, out_dir, Path(__file__).resolve().parent / "contracts"):
        main()

if __name__ == "__main__":
    main()
