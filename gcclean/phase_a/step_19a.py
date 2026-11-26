"""Step 19a: the cohort-flow (CONSORT) funnel: AYs and athletes remaining after each screening
operation, in execution order, from the build's cut ledger."""
from __future__ import annotations

import polars as pl

from gcclean.phase_a.deposit_invariants import DepositInvariantError, check_cohort_flow_terminus


# Screening operations in execution order; the integer is the execution rank.
STAGE_ORDER: dict[str, int] = {
    "cut0_bodymass":     0,
    "cut1_ridecount":    1,
    "filt_unusable":     2,
    "filt_plausibility": 3,
    "cut2_floor":        4,
    "cut3_volatility":   5,
    "cut4_ceiling":      6,
    "cut5_highvol":      7,
    "filt_spike":        8,
    "hmm_gate":          9,
    "cut2_recheck":      10,
    "cut3_recheck":      11,
    "cut5_recheck":      12,
}


# Reader-facing labels (deposited data). "\u2014" is the label's separator dash.
STAGE_LABELS: list[tuple[str, str]] = [
    ("raw",               "Full GoldenCheetah OpenData corpus"),
    ("cut0_bodymass",     "Cut 0 \u2014 body mass present & plausible"),
    ("cut1_ridecount",    "Cut 1 \u2014 annual ride-volume minimum"),
    ("filt_unusable",     "Ride filter \u2014 unusable rides removed"),
    ("filt_plausibility", "Ride filter \u2014 MMP-shape plausibility"),
    ("cut2_floor",        "Cut 2 \u2014 low-power floor"),
    ("cut3_volatility",   "Cut 3 \u2014 leave-one-out volatility"),
    ("cut4_ceiling",      "Cut 4 \u2014 physiological-ceiling salvage"),
    ("cut5_highvol",      "Cut 5 \u2014 high-volatility salvage"),
    ("filt_spike",        "Ride filter \u2014 isolated-spike & flat-top recheck"),
    ("hmm_gate",          "Active-window mean-power floor gate"),
    ("cut2_recheck",      "Cut 2 — low-power floor re-applied to the final rides"),
    ("cut3_recheck",      "Cut 3 — leave-one-out volatility re-applied to the final rides"),
    ("cut5_recheck",      "Cut 5 — high volatility re-applied to the final rides"),
]


def _stage_expr() -> pl.Expr:
    """Derive the execution-ordered funnel stage from (status, cut_at, cut_reason).
    Ride-count re-enforcement removals all carry cut_at '1' and a distinct
    '..._after_<op>' reason, so they are routed by reason. Anything unrecognized maps
    to '__unknown__' and HALTs in transform."""
    cr = pl.col("cut_reason").fill_null("")
    return (
        pl.when(pl.col("status") == "surviving").then(pl.lit("surviving"))
        # ride-count re-enforcement after a filter / salvage (cut_at='1', distinct reason)
        .when(cr.str.contains("after_gcworking_dispositions")).then(pl.lit("filt_unusable"))
        .when(cr.str.contains("after_plausibility")).then(pl.lit("filt_plausibility"))
        .when(cr.str.contains("after_ceiling_salvage")).then(pl.lit("cut4_ceiling"))
        .when(cr.str.contains("after_volatility_salvage")).then(pl.lit("cut5_highvol"))
        .when(cr.str.contains("after_spike_recheck")).then(pl.lit("filt_spike"))
        .when(cr.str.contains("after_hmm_active_window")).then(pl.lit("hmm_gate"))
        # direct whole-AY cuts
        .when(cr.is_in(["missing_weight", "out_of_range"])).then(pl.lit("cut0_bodymass"))
        .when(cr == "insufficient_rides").then(pl.lit("cut1_ridecount"))
        .when(cr == "below_mad_floor").then(pl.lit("cut2_floor"))
        .when(cr == "below_mad_floor_final_rides").then(pl.lit("cut2_recheck"))
        .when(cr == "low_volatility_final_rides").then(pl.lit("cut3_recheck"))
        .when(cr == "high_volatility_final_rides").then(pl.lit("cut5_recheck"))
        .when(cr == "low_volatility").then(pl.lit("cut3_volatility"))
        .otherwise(pl.lit("__unknown__"))
    )


def remaining_after(tk: pl.DataFrame, stage: str) -> tuple[int, int]:
    """Return (n_ays, n_athletes) remaining after `stage` is applied."""
    if stage == "raw":
        return tk.height, tk["athlete_id"].n_unique()
    cutoff = STAGE_ORDER[stage]
    surviving = tk.filter(
        (pl.col("stage") == "surviving") |
        (pl.col("stage").replace_strict(STAGE_ORDER, default=999) > cutoff)
    )
    return surviving.height, surviving["athlete_id"].n_unique()


def run(tk_ay: pl.DataFrame, ay_meta: pl.DataFrame) -> pl.DataFrame:
    # The removal >= 0 guard below holds only if STAGE_LABELS runs in ascending rank.
    ranked = [STAGE_ORDER[s] for s, _ in STAGE_LABELS if s in STAGE_ORDER]
    if ranked != sorted(ranked) or len(ranked) != len(set(ranked)):
        raise SystemExit(
            f"\n[step_19a] HALT: STAGE_LABELS is not in strictly ascending STAGE_ORDER "
            f"rank order ({ranked}).\n")

    tk = tk_ay.with_columns(_stage_expr().alias("stage"))

    known_stages = set(STAGE_ORDER) | {"surviving"}
    unknown = tk.filter(~pl.col("stage").is_in(list(known_stages)))
    if unknown.height:
        bad = (unknown.select(["cut_at", "cut_reason"]).unique()
               .head(8).to_dicts())
        raise SystemExit(
            f"\n[step_19a] HALT: {unknown.height} AY(s) map to no known funnel stage. "
            f"Offending (cut_at, cut_reason) e.g. {bad}\n")

    rows = []
    prev_ays = prev_aths = None
    for stage, label in STAGE_LABELS:
        n_ays, n_aths = remaining_after(tk, stage)
        removed_ays  = (prev_ays  - n_ays)  if prev_ays  is not None else 0
        removed_aths = (prev_aths - n_aths) if prev_aths is not None else 0
        if removed_ays < 0 or removed_aths < 0:
            raise SystemExit(
                f"\n[step_19a] HALT: stage '{label}' shows removed_ays={removed_ays:+,}, "
                f"removed_athletes={removed_aths:+,}: the surviving count INCREASED.\n")
        rows.append({
            "stage":         stage,
            "label":         label,
            "n_ays":         n_ays,
            "removed_ays":   removed_ays,
            "n_athletes":    n_aths,
            "removed_athletes": removed_aths,
        })
        prev_ays, prev_aths = n_ays, n_aths

    # The terminal "remaining" SET must equal the delivered AY set; a count-only check
    # cannot catch a one-for-one substitution.
    delivered = ay_meta.select(["athlete_id", "year"]).unique()
    terminal_stage, _ = STAGE_LABELS[-1]
    terminal_cutoff = STAGE_ORDER[terminal_stage]
    terminal_set = tk.filter(
        (pl.col("stage") == "surviving") |
        (pl.col("stage").replace_strict(STAGE_ORDER, default=999) > terminal_cutoff)
    ).select(["athlete_id", "year"]).unique()
    only_in_ledger = terminal_set.join(delivered, on=["athlete_id", "year"], how="anti")
    only_in_delivered = delivered.join(terminal_set, on=["athlete_id", "year"], how="anti")
    if only_in_ledger.height or only_in_delivered.height:
        raise SystemExit(
            f"\n[step_19a] HALT: CONSORT funnel terminus AY set disagrees with the "
            f"delivered cohort (ay_meta): {only_in_ledger.height:,} only in the funnel, "
            f"{only_in_delivered.height:,} only in ay_meta.\n")

    df = pl.DataFrame(rows, schema={
        "stage":              pl.String,
        "label":              pl.String,
        "n_ays":              pl.Int64,
        "removed_ays":        pl.Int64,
        "n_athletes":         pl.Int64,
        "removed_athletes":   pl.Int64,
    })
    try:
        check_cohort_flow_terminus(df, [s for s, _ in STAGE_LABELS], delivered.height)
    except DepositInvariantError as exc:
        raise SystemExit(f"\n[step_19a] HALT: {exc}\n") from exc
    return df
