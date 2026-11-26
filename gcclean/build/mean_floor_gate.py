"""Step 20e, the mean-power floor gate on the rides the HMM kept. A ride is cut only if its active-
window mean (gap seconds left out, dead and coasting seconds kept) divided by the athlete-year's
body mass is below FLOOR_MEAN_WKG and its active-window MMP is below (1 -
FLOOR_MMP_PROTECT_FRAC) of the athlete-year's best at every anchor of DATA_REGION_ANCHORS_S. The
old percent-of-MMP_1200 gate is reported beside it and cuts nothing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
from gcclean.build.config import (
    DATA_REGION_ANCHORS_S,
    FLOOR_MEAN_WKG,
    HISTORICAL_MEAN_GATE_FRAC,
    MAX_WEIGHT_KG,
    MIN_WEIGHT_KG,
    MMP_REF_MIN_W,
    SCREENING_DURATIONS_S,
    DICT_DEFAULT_BODY_MASS_KG,
)
from gcclean.build.active_window import WINDOW_OK
from gcclean.build.floor_gate import (
    ANCHOR_COL,
    FLOOR_SKIP_REASON,
    SHORT_ANCHOR_MAX_S,
    anchor_protection,
    decision_violations,
    floor_gate_params,
    floor_gate_tag,
    spike_shape_expr,
)
from gcclean.build.hmm_variants import PRODUCTION_CONFIG, _build_feature, _runs, _viterbi
from gcclean.build.substrate_power import active_window_power, densify_and_crop


CFG = PRODUCTION_CONFIG
# The historical ratio's reference is the 20-minute screening MMP; the index must point at it.
MMP_REF_DURATION_S = 1200
if SCREENING_DURATIONS_S[CFG.mmp_ref_idx] != MMP_REF_DURATION_S:
    raise ImportError(
        f"[step_20e] CFG.mmp_ref_idx={CFG.mmp_ref_idx} selects "
        f"{SCREENING_DURATIONS_S[CFG.mmp_ref_idx]} s, not {MMP_REF_DURATION_S} s"
    )
# Named in merge_results' body-mass halt.
BODY_MASS_PATH = Path("ay_median_weights.parquet")
KEY = ["athlete_id", "year", "ride_idx"]
AY = ["athlete_id", "year"]
NEW_COLS = {
    "active_mean_wkg": pl.Float64,
    "active_measured_s": pl.Int64,
    "floor_mmp_protected": pl.Boolean,
    "floor_kept_by_protection": pl.Boolean,
    "floor_gate_pass": pl.Boolean,
    "live_mean_frac_mmp1200": pl.Float64,
    "historical_pct_gate_cut": pl.Boolean,
    "gate_tag": pl.Utf8,
}
RESULT_SCHEMA = {
    "athlete_id": pl.Utf8,
    "year": pl.Int64,
    "ride_idx": pl.Int64,
    "active_mean_w": pl.Float64,
    "live_mean_w": pl.Float64,
    "live_fallback": pl.Boolean,
    "mmp_anchor28_w": pl.List(pl.Float64),
    "status": pl.Utf8,
    "active_measured_s": pl.Int64,
}
STATUS_OK = "ok"
DONE_STATUSES = (STATUS_OK,)
WORKER_COLS = KEY + ["skipped", "active_start_s", "active_end_s"]
SPIKE_FEATURES = ["flat_run_s", "spike_iso", "exc_support", "n_ramp", "exc_len"]


def _config_tag() -> str:
    return floor_gate_tag(floor_gate_params())


def _ensure_new_cols(df: pl.DataFrame) -> pl.DataFrame:
    to_add = [pl.lit(None, dtype=dt).alias(c) for c, dt in NEW_COLS.items() if c not in df.columns]
    return df.with_columns(to_add) if to_add else df


def _reattach_skipped(df_in: pl.DataFrame, gated_kept: pl.DataFrame) -> pl.DataFrame:
    skipped = _ensure_new_cols(df_in.filter(pl.col("skipped")))
    full = pl.concat(
        [gated_kept, skipped.select(gated_kept.columns).cast(gated_kept.schema)], how="vertical"
    )
    assert full.height == df_in.height, (
        f"re-attach lost rows: {full.height} != input {df_in.height}"
    )
    assert full.select(KEY).unique().height == full.height, "re-attach produced duplicate keys"
    return full


def active_window_anchor_mmp(p_act: np.ndarray) -> list[float | None]:
    n = int(p_act.size)
    cs = np.concatenate(([0.0], np.cumsum(p_act, dtype=np.float64)))
    return [
        float((cs[d:] - cs[: n - d + 1]).max() / d) if d <= n else None
        for d in DATA_REGION_ANCHORS_S
    ]


def _evaluate_ride(
    ride_row: dict, secs, power, persisted_live_runs: list | None = None
) -> tuple[float | None, float | None, bool | None, list | None, str, int | None]:
    dr = densify_and_crop(secs, power)
    if dr is None or dr.p_crop.size == 0:
        return (None, None, None, None, "empty", None)
    p_crop = dr.p_crop
    p_act, gap_act, env_a, env_b, win_status = active_window_power(
        dr, ride_row.get("active_start_s"), ride_row.get("active_end_s")
    )
    if win_status != WINDOW_OK:
        return (None, None, None, None, win_status, None)
    measured = p_act[~gap_act]
    if measured.size == 0:
        return (None, None, None, None, "all_gap_window", None)
    active_mean_w = float(measured.mean())
    if not np.isfinite(active_mean_w):
        return (None, None, None, None, "nonfinite_mean", None)
    if persisted_live_runs is not None:
        all_live = [(int(a), int(b)) for a, b in persisted_live_runs]
    else:
        obs = _build_feature(p_crop, CFG)
        states = _viterbi(obs, CFG)
        all_live = [(a, b) for a, b, st in _runs(states) if st == 1]
    live_in_env = [(a, b) for a, b in all_live if a >= env_a and b <= env_b]
    live_fallback = not live_in_env
    live_power = (
        np.concatenate([p_crop[a:b] for a, b in live_in_env])
        if live_in_env
        else p_crop[env_a:env_b]
    )
    if live_power.size == 0:
        return (None, None, None, None, "no_live_runs", None)
    live_mean_w = float(live_power.mean())
    if not np.isfinite(live_mean_w):
        return (None, None, None, None, "nonfinite_mean", None)
    return (
        active_mean_w,
        live_mean_w,
        live_fallback,
        active_window_anchor_mmp(p_act),
        STATUS_OK,
        int(measured.size),
    )


class IncompleteGate(Exception):
    pass


def _check_results(kept: pl.DataFrame, results: pl.DataFrame) -> pl.DataFrame:
    j = kept.select(KEY).join(results, on=KEY, how="left")
    missing = j.filter(pl.col("status").is_null()).height
    if missing:
        raise IncompleteGate(f"{missing} of {kept.height} HMM-kept ride(s) not yet evaluated")
    bad = j.filter(~pl.col("status").is_in(DONE_STATUSES))
    if bad.height:
        by = dict(bad.group_by("status").len().sort("status").iter_rows())
        raise SystemExit(
            f"\n[step_20e] HALT (SF-8): {bad.height} ride(s) could not be evaluated by the floor gate {by}; they would ship as KEPT un-gated. Fix the cause and re-run (non-ok rides are re-evaluated on resume). e.g. {bad.head(3).to_dicts()}\n"
        )
    incomplete = j.filter(
        pl.col("active_mean_w").is_null()
        | pl.col("live_mean_w").is_null()
        | pl.col("live_fallback").is_null()
        | pl.col("active_measured_s").is_null()
        | (pl.col("active_measured_s") < 1)
        | ~pl.col("active_mean_w").is_finite()
        | ~pl.col("live_mean_w").is_finite()
    )
    if incomplete.height:
        raise SystemExit(
            f"\n[step_20e] HALT: {incomplete.height} `ok` result(s) with a null or non-finite mean or no measured-seconds count; e.g. {incomplete.head(3).to_dicts()}\n"
        )
    extra = results.join(kept.select(KEY), on=KEY, how="anti").height
    if extra:
        raise SystemExit(
            f"\n[step_20e] HALT: {extra} result(s) for rides that are not HMM-kept in the current input (run-state from another input).\n"
        )
    return j


def merge_results(
    df_in: pl.DataFrame,
    kept: pl.DataFrame,
    results: pl.DataFrame,
    *,
    mass: pl.DataFrame,
    mmp_ref: pl.DataFrame,
    spike: pl.DataFrame,
) -> tuple[pl.DataFrame, dict, pl.DataFrame]:
    kept = _ensure_new_cols(kept).sort(KEY)
    j = _check_results(kept, results)
    jm = j.join(mass, on=AY, how="left")
    bad_mass = jm.filter(
        pl.col("mass_kg").is_null()
        | ~pl.col("mass_kg").is_finite()
        | (pl.col("mass_kg") < MIN_WEIGHT_KG)
        | (pl.col("mass_kg") > MAX_WEIGHT_KG)
    )
    if bad_mass.height:
        ays = bad_mass.select(AY + ["mass_kg"]).unique().sort(AY)
        raise SystemExit(
            f"\n[step_20e] HALT: {ays.height} gated AY(s) lack a finite body mass in [{MIN_WEIGHT_KG}, {MAX_WEIGHT_KG}] kg in {BODY_MASS_PATH.name}; active_mean_wkg cannot be formed. e.g. {ays.head(5).to_dicts()}\n"
        )
    anchor = jm.select(KEY + [(pl.col("mmp_anchor28_w") / pl.col("mass_kg")).alias(ANCHOR_COL)])
    prot = anchor_protection(anchor, kept.select(KEY))
    ref = mmp_ref.filter(pl.col("mmp_ref_w") >= MMP_REF_MIN_W)
    res = (
        jm.join(prot, on=KEY, how="left")
        .join(ref, on=AY, how="left")
        .join(spike, on=KEY, how="left")
        .with_columns(
            (pl.col("active_mean_w") / pl.col("mass_kg")).alias("active_mean_wkg"),
            (pl.col("live_mean_w") / pl.col("mmp_ref_w")).alias("live_mean_frac_mmp1200"),
        )
        .with_columns((pl.col("active_mean_wkg") < FLOOR_MEAN_WKG).alias("_below"))
        .with_columns(
            (pl.col("_below") & ~pl.col("floor_mmp_protected")).alias("_cut"),
            (pl.col("_below") & pl.col("floor_mmp_protected")).alias("floor_kept_by_protection"),
            (pl.col("live_mean_frac_mmp1200") < HISTORICAL_MEAN_GATE_FRAC).alias(
                "historical_pct_gate_cut"
            ),
        )
        .with_columns((~pl.col("_cut")).alias("floor_gate_pass"))
    )
    nonfinite = res.filter(
        ~pl.col("active_mean_wkg").is_finite()
        | pl.col("live_mean_frac_mmp1200").is_not_null()
        & ~pl.col("live_mean_frac_mmp1200").is_finite()
    )
    if nonfinite.height:
        raise SystemExit(
            f"\n[step_20e] HALT: {nonfinite.height} non-finite active_mean_wkg / live_mean_frac_mmp1200; e.g. {nonfinite.head(3).to_dicts()}\n"
        )
    vals = res.select(
        KEY
        + [
            "active_mean_wkg",
            "active_measured_s",
            "floor_mmp_protected",
            "floor_kept_by_protection",
            "floor_gate_pass",
            "live_mean_frac_mmp1200",
            "historical_pct_gate_cut",
            "_cut",
        ]
    )
    cut = pl.col("_cut")
    floor_cols = [c for c in NEW_COLS if c != "gate_tag"]
    gated = (
        kept.drop(floor_cols)
        .join(vals, on=KEY, how="left", maintain_order="left")
        .with_columns(
            pl.lit(_config_tag(), dtype=NEW_COLS["gate_tag"]).alias("gate_tag"),
            pl.when(cut).then(True).otherwise(pl.col("skipped")).alias("skipped"),
            pl.when(cut)
            .then(pl.lit(FLOOR_SKIP_REASON))
            .otherwise(pl.col("skip_reason"))
            .alias("skip_reason"),
            pl.when(cut).then(None).otherwise(pl.col("active_start_s")).alias("active_start_s"),
            pl.when(cut).then(None).otherwise(pl.col("active_end_s")).alias("active_end_s"),
        )
        .select(kept.columns)
        .cast(kept.schema)
    )
    full = _reattach_skipped(df_in, gated)
    check_gate_tag(full, df_in)
    viol = decision_violations(full, floor_gate_params(), _config_tag())
    if viol:
        raise SystemExit(
            "\n[step_20e] HALT: the gated frame disagrees with the floor rule:\n  "
            + "\n  ".join(viol)
            + "\n"
        )
    non_spike = res.filter(~pl.col("spike_shape")).select(KEY)
    prot_ns = anchor_protection(anchor, kept.select(KEY), best_over=non_spike).select(
        KEY + [pl.col("floor_mmp_protected").alias("_prot_wo_spike_best")]
    )
    res = res.join(prot_ns, on=KEY, how="left")

    def n(expr) -> int:
        return int(res.filter(expr).height)

    kbp = pl.col("floor_kept_by_protection")
    no_ref = pl.col("live_mean_frac_mmp1200").is_null()
    mass_default = pl.col("mass_kg") == DICT_DEFAULT_BODY_MASS_KG
    summary = {
        "n_kept_gated": res.height,
        "n_floor_cut": n(cut),
        "n_floor_pass": n(~cut),
        "n_below_floor": n(pl.col("_below")),
        "n_kept_by_protection": n(kbp),
        "n_kept_by_protection_spike_shaped": n(kbp & pl.col("spike_shape")),
        "n_kept_by_protection_short_anchor_only": n(
            kbp & (pl.col("floor_protect_longest_anchor_s") <= SHORT_ANCHOR_MAX_S)
        ),
        "n_kept_by_protection_sole_reacher": n(kbp & pl.col("floor_protect_sole_reacher")),
        "n_floor_cut_protected_without_spike_best": n(cut & pl.col("_prot_wo_spike_best")),
        "n_live_fallback": n(pl.col("live_fallback")),
        "n_live_fallback_cut": n(pl.col("live_fallback") & cut),
        "n_no_mmp1200_ref": n(no_ref),
        "n_historical_pct_gate_cut": n(pl.col("historical_pct_gate_cut").fill_null(False)),
        "n_historical_pct_gate_cut_kept": n(
            pl.col("historical_pct_gate_cut").fill_null(False) & ~cut
        ),
        "n_floor_cut_historical_pass": n(cut & ~pl.col("historical_pct_gate_cut").fill_null(False)),
        "n_floor_cut_no_mmp1200_ref": n(cut & no_ref),
        "n_ay_gated_mass_default": int(res.filter(mass_default).select(AY).unique().height),
        "n_gated_mass_default": n(mass_default),
        "n_floor_cut_mass_default": n(cut & mass_default),
        "n_total_rows": full.height,
        "n_hmm_skipped_reattached": df_in.filter(pl.col("skipped")).height,
    }
    anchor_deposit = anchor.join(
        prot.select(KEY + ["floor_protect_longest_anchor_s"]), on=KEY, how="left"
    ).sort(KEY)
    return (full, summary, anchor_deposit)


# BC-1 in the halt messages labels this check: every gated row carries the current gate
# rule's tag, and no HMM-skipped (never gated) row carries one.
def check_gate_tag(full: pl.DataFrame, df_in: pl.DataFrame) -> None:
    skipped_keys = df_in.filter(pl.col("skipped")).select(KEY)
    gated_rows = full.join(skipped_keys, on=KEY, how="anti")
    ungated_rows = full.join(skipped_keys, on=KEY, how="semi")
    tags = gated_rows["gate_tag"].unique().to_list()
    if gated_rows.height and tags != [_config_tag()]:
        raise SystemExit(
            f"\n[step_20e] HALT (BC-1): gated rows carry gate_tag values {tags[:5]}; expected exactly [{_config_tag()!r}] (the current rule + parameters).\n"
        )
    if ungated_rows["gate_tag"].null_count() != ungated_rows.height:
        raise SystemExit(
            "\n[step_20e] HALT (BC-1): an HMM-skipped (never gated) row carries a gate_tag.\n"
        )


def build_summary(counts: dict) -> dict:
    return {
        **floor_gate_params(),
        "gate_tag": _config_tag(),
        "spike_shape_definition": "the plausibility screen's spike-shape tests, before its warp condition: (flat_run_s <= MAX_SPIKE_RUN_S and spike_iso >= SPIKE_ISOLATION_MIN) or (exc_support < EXC_SUPPORT_MAX and n_ramp == 0 and 1 <= exc_len <= EXC_MAX_S), from ride_mmp_9_parquet + artifact_thresholds.json; the features describe the whole ride's global peak (as the MMP audit computes them), not the active-window effort that protected the ride",
        "sole_reacher_definition": "a protected ride every one of whose protecting anchors is reached by no other HMM-kept ride of its athlete-year, so the ride is its own best there",
        "protected_without_spike_best_definition": "a floor-cut ride that would be protected if the athlete-year best at each anchor were taken over its non-spike-shaped HMM-kept rides only",
        "short_anchor_max_s": SHORT_ANCHOR_MAX_S,
        "mass_default_kg": DICT_DEFAULT_BODY_MASS_KG,
        **counts,
    }


def load_inputs(df_in: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """(df_in, kept) -- the annotation table and its HMM-kept rows sorted by key. Stops on a
    mixed config_tag, duplicate ride keys or a null `skipped`."""
    tags = df_in["config_tag"].unique().drop_nulls().to_list()
    if len(tags) > 1:
        raise SystemExit(f"[step_20e] HALT: {len(tags)} distinct HMM config_tags {tags[:4]}")
    if df_in.height - df_in.select(KEY).unique().height:
        raise SystemExit("[step_20e] HALT: duplicate ride keys in the HMM annotations")
    if df_in["skipped"].null_count():
        raise SystemExit("[step_20e] HALT: a null `skipped`; the ride is neither gated nor kept")
    return df_in, df_in.filter(~pl.col("skipped")).sort(KEY)


def load_mmp_ref(season: pl.DataFrame) -> pl.DataFrame:
    """AY -> mmp_ref_w, the AY's MMP_1200, for the historical ratio only. A null leaves the AY
    out (null ratio); a non-finite value or a list of the wrong length stops the build."""
    rows, bad, bad_len = [], [], []
    ref_idx = CFG.mmp_ref_idx
    for r in season.select(AY + ["mmp_9_w"]).iter_rows(named=True):
        mmp_w = r.get("mmp_9_w")
        if mmp_w is not None and len(mmp_w) != len(SCREENING_DURATIONS_S):
            bad_len.append((r["athlete_id"], int(r["year"]), len(mmp_w)))
            continue
        if mmp_w is not None and mmp_w[ref_idx] is not None:
            v = float(mmp_w[ref_idx])
            if not np.isfinite(v):
                bad.append((r["athlete_id"], int(r["year"]), v))
                continue
            rows.append({"athlete_id": r["athlete_id"], "year": int(r["year"]), "mmp_ref_w": v})
    if bad_len or bad:
        raise SystemExit(f"[step_20e] HALT: bad MMP_1200 references {bad_len[:5]} {bad[:5]}")
    return pl.DataFrame(
        rows, schema={"athlete_id": pl.Utf8, "year": pl.Int64, "mmp_ref_w": pl.Float64}
    )


def load_mass(out: Path) -> pl.DataFrame:
    """AY -> mass_kg (the durable median body mass of step 04)."""
    from gcclean.build.cut0_body_mass import load_body_mass

    m = load_body_mass(out).rename({"median_body_mass_kg": "mass_kg"})
    if m.height - m.select(AY).unique().height:
        raise SystemExit("[step_20e] HALT: duplicate athlete-year body-mass rows")
    return m


def load_spike_shape(out: Path, kept: pl.DataFrame, deposit: pl.DataFrame) -> pl.DataFrame:
    """KEY -> spike_shape for every kept ride (a reported count only). A kept ride with no
    deposit row or a null shape feature stops the build."""
    from gcclean.build.flattop import load_artifact_thresholds

    min_flat, iso_min = load_artifact_thresholds(out)
    j = kept.select(KEY).join(deposit.select(KEY + SPIKE_FEATURES), on=KEY, how="left")
    miss = j.filter(pl.any_horizontal([pl.col(c).is_null() for c in SPIKE_FEATURES]))
    if miss.height:
        raise SystemExit(f"[step_20e] HALT: {miss.height} kept ride(s) lack a shape feature")
    return j.select(KEY + [spike_shape_expr(min_flat, iso_min).alias("spike_shape")])


def _evaluate_athlete(task) -> pl.DataFrame:
    """One athlete's kept rides evaluated, in a worker process."""
    from gcclean.build.substrate import read_rides

    root, kept_rows = task
    info = {
        (r["athlete_id"], int(r["year"]), int(r["ride_idx"])): r
        for r in kept_rows.iter_rows(named=True)
    }
    results = []
    for (ath, yr, ri), g in read_rides(root, kept_rows.select(KEY), ["secs", "power"]):
        r = info[(ath, int(yr), int(ri))]
        am, lm, fb, anc, status, nm = _evaluate_ride(
            r, g["secs"].to_numpy(), g["power"].to_numpy(), persisted_live_runs=r["live_runs"]
        )
        results.append(
            {
                "athlete_id": ath,
                "year": int(yr),
                "ride_idx": int(ri),
                "active_mean_w": am,
                "live_mean_w": lm,
                "live_fallback": fb,
                "mmp_anchor28_w": anc,
                "status": status,
                "active_measured_s": nm,
            }
        )
    return pl.DataFrame(results, schema=RESULT_SCHEMA)


def mean_floor_gate(out: Path, annotations: pl.DataFrame, season: pl.DataFrame, deposit):
    """Step 20e. Writes hmm_annotations_gated (every screening survivor, the gate applied),
    ride_mmp_anchor28 and mean_floor_gate_summary.json."""
    from gcclean.build.ay_cuts import _write_json
    from gcclean.build.pool import map_athletes

    df_in, kept = load_inputs(annotations)
    cols = WORKER_COLS + ["live_runs"]
    tasks = [
        (out / "gcworking", k)
        for k in kept.select(cols).partition_by("athlete_id", maintain_order=True)
    ]
    results = pl.concat(map_athletes(_evaluate_athlete, tasks, "step 20e"))
    full, counts, anchor_deposit = merge_results(
        df_in,
        kept,
        results,
        mass=load_mass(out),
        mmp_ref=load_mmp_ref(season),
        spike=load_spike_shape(out, kept, deposit),
    )
    full.write_parquet(out / "hmm_annotations_gated.parquet")
    anchor_deposit.write_parquet(out / "ride_mmp_anchor28.parquet")
    _write_json(build_summary(counts), out / "mean_floor_gate_summary.json")
    print(
        f"step 20e: {counts['n_kept_gated']} rides gated; {counts['n_floor_cut']} cut by the "
        f"floor; {counts['n_kept_by_protection']} kept by protection"
    )
    return full
