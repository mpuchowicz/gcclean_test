"""The mean-power floor rule of step 20e: a ride is cut when its active-window mean power is below
FLOOR_MEAN_WKG, unless its active-window MMP is within FLOOR_MMP_PROTECT_FRAC of its athlete-
year's best at some anchor duration. Also the rule's parameter record and tag, and the step 06
spike-shape test used for a reported count."""

from __future__ import annotations

import hashlib
import json
import polars as pl
from gcclean.build.config import (
    DATA_REGION_ANCHORS_S,
    FLOOR_MEAN_WKG,
    FLOOR_MMP_PROTECT_FRAC,
    HISTORICAL_MEAN_GATE_FRAC,
    MMP_REF_MIN_W,
)
from gcclean.build.flattop import EXC_MAX_S, EXC_SUPPORT_MAX, MAX_SPIKE_RUN_S


KEY = ["athlete_id", "year", "ride_idx"]
AY = ["athlete_id", "year"]
FLOOR_RULE = "active_mean_wkg_below_floor_unless_anchor_mmp_within_frac_of_ay_best"
FLOOR_SKIP_REASON = "mean_floor_gate"
ANCHOR_COL = "mmp_anchor28_wkg"
SHORT_ANCHOR_MAX_S = 10


def floor_gate_params(
    *,
    floor_mean_wkg: float = FLOOR_MEAN_WKG,
    floor_mmp_protect_frac: float = FLOOR_MMP_PROTECT_FRAC,
    anchors_s=DATA_REGION_ANCHORS_S,
    historical_mean_gate_frac: float = HISTORICAL_MEAN_GATE_FRAC,
    mmp_ref_min_w: float = MMP_REF_MIN_W,
) -> dict:
    return {
        "rule": FLOOR_RULE,
        "floor_mean_wkg": float(floor_mean_wkg),
        "floor_mmp_protect_frac": float(floor_mmp_protect_frac),
        "data_region_anchors_s": [int(a) for a in anchors_s],
        "historical_mean_gate_frac": float(historical_mean_gate_frac),
        "mmp_ref_min_w": float(mmp_ref_min_w),
    }


def floor_gate_tag(params: dict | None = None) -> str:
    payload = json.dumps(params if params is not None else floor_gate_params(), sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def anchor_protection(
    anchor: pl.DataFrame,
    kept_keys: pl.DataFrame,
    *,
    frac: float = FLOOR_MMP_PROTECT_FRAC,
    anchors_s=DATA_REGION_ANCHORS_S,
    best_over: pl.DataFrame | None = None,
) -> pl.DataFrame:
    n_anchor = len(anchors_s)
    kept_keys = kept_keys.select(KEY).unique()
    rows = kept_keys.join(anchor.select(KEY + [ANCHOR_COL]), on=KEY, how="left")
    missing = rows.filter(pl.col(ANCHOR_COL).is_null())
    if missing.height:
        raise SystemExit(
            f"\n[floor_gate] HALT: {missing.height} gated ride(s) have no active-window anchor MMP values; e.g. {missing.select(KEY).head(3).to_dicts()}\n"
        )
    bad_len = rows.filter(pl.col(ANCHOR_COL).list.len() != n_anchor)
    if bad_len.height:
        raise SystemExit(
            f"\n[floor_gate] HALT: {bad_len.height} anchor MMP list(s) are not {n_anchor} long (anchor tuple and computed lists disagree); e.g. {bad_len.select(KEY).head(3).to_dicts()}\n"
        )
    rows = (
        rows.sort(KEY)
        .with_row_index("_r")
        .with_columns(pl.struct(AY).rank("dense").cast(pl.Int64).alias("_ay"))
    )
    long = (
        rows.select("_r", "_ay", ANCHOR_COL, pl.int_ranges(0, n_anchor).alias("_i"))
        .explode([ANCHOR_COL, "_i"])
        .rename({ANCHOR_COL: "_v"})
    )
    nonfinite = long.filter(pl.col("_v").is_not_null() & ~pl.col("_v").is_finite())
    if nonfinite.height:
        raise SystemExit(
            f"\n[floor_gate] HALT: {nonfinite.height} non-finite anchor MMP value(s); e.g. {rows.join(nonfinite.head(3), on='_r').select(KEY + ['_i', '_v']).to_dicts()}\n"
        )
    no_first = long.filter((pl.col("_i") == 0) & pl.col("_v").is_null())
    if no_first.height:
        raise SystemExit(
            f"\n[floor_gate] HALT: {no_first.height} gated ride(s) have no {anchors_s[0]} s MMP (no usable power); e.g. {rows.join(no_first.head(3), on='_r').select(KEY).to_dicts()}\n"
        )
    anchor_s = pl.DataFrame(
        {"_i": list(range(n_anchor)), "_d": [int(a) for a in anchors_s]},
        schema={"_i": pl.Int64, "_d": pl.Int64},
    )
    long = long.with_columns(pl.col("_i").cast(pl.Int64))
    if best_over is None:
        best = pl.col("_v").max().over(["_ay", "_i"])
    else:
        ref_r = rows.join(best_over.select(KEY).unique(), on=KEY, how="semi").select("_r")
        long = long.with_columns(pl.col("_r").is_in(ref_r["_r"].implode()).alias("_ref"))
        best = pl.when(pl.col("_ref")).then(pl.col("_v")).max().over(["_ay", "_i"])
    long = (
        long.with_columns(best.alias("_best"))
        .join(anchor_s, on="_i", how="left")
        .with_columns((pl.col("_v") >= (1.0 - frac) * pl.col("_best")).fill_null(False).alias("_p"))
        # Rides of the athlete-year that reach this anchor (sole reacher: no other ride does).
        .with_columns(pl.col("_p").sum().over(["_ay", "_i"]).alias("_n"))
    )
    per_ride = long.group_by("_r").agg(
        pl.col("_p").any().alias("floor_mmp_protected"),
        pl.col("_d")
        .filter(pl.col("_p"))
        .max()
        .cast(pl.Int64)
        .alias("floor_protect_longest_anchor_s"),
        (pl.col("_p").any() & ~(pl.col("_p") & (pl.col("_n") > 1)).any()).alias(
            "floor_protect_sole_reacher"
        ),
    )
    return rows.select("_r", *KEY).join(per_ride, on="_r", how="left").drop("_r").sort(KEY)


def spike_shape_expr(min_flat_run_s: int, spike_isolation_min: float) -> pl.Expr:
    del min_flat_run_s
    return (pl.col("flat_run_s") <= MAX_SPIKE_RUN_S) & (
        pl.col("spike_iso") >= spike_isolation_min
    ) | (pl.col("exc_support") < EXC_SUPPORT_MAX) & (pl.col("n_ramp") == 0) & (
        pl.col("exc_len") >= 1
    ) & (pl.col("exc_len") <= EXC_MAX_S)


FLOOR_COLUMNS = (
    "active_mean_wkg",
    "floor_mmp_protected",
    "floor_kept_by_protection",
    "floor_gate_pass",
    "live_mean_frac_mmp1200",
    "historical_pct_gate_cut",
    "gate_tag",
)


def decision_violations(
    gated: pl.DataFrame, params: dict | None = None, tag: str | None = None
) -> list[str]:
    p = params if params is not None else floor_gate_params()
    tag = tag if tag is not None else floor_gate_tag(p)
    v: list[str] = []
    missing = [
        c
        for c in FLOOR_COLUMNS + ("skipped", "skip_reason", "active_start_s", "active_end_s")
        if c not in gated.columns
    ]
    if missing:
        return [f"hmm_annotations_gated lacks column(s) {missing}"]
    g = gated.filter(pl.col("gate_tag").is_not_null())
    u = gated.filter(pl.col("gate_tag").is_null())
    tags = g["gate_tag"].unique().to_list()
    if g.height and tags != [tag]:
        v.append(
            f"gated rows carry gate_tag {sorted(tags)[:5]}; the current rule and parameters give {tag!r}"
        )
    nn = [c for c in FLOOR_COLUMNS[:-1] if u[c].null_count() != u.height]
    if nn:
        v.append(f"{u.height} un-gated (HMM-skipped) row(s): floor column(s) {nn} not null")
    if u.filter(~pl.col("skipped").fill_null(False)).height:
        v.append("a non-skipped row carries no gate_tag (kept un-gated)")
    for c in (
        "active_mean_wkg",
        "floor_mmp_protected",
        "floor_kept_by_protection",
        "floor_gate_pass",
    ):
        if g[c].null_count():
            v.append(f"{g[c].null_count()} gated row(s) with a null {c}")
    if g.filter(
        pl.col("floor_gate_pass").fill_null(False) & pl.col("skipped").fill_null(True)
    ).height:
        v.append("a passing gated row (floor_gate_pass true) is skipped")
    if g.filter(
        pl.col("active_mean_wkg").is_not_null() & ~pl.col("active_mean_wkg").is_finite()
    ).height:
        v.append("gated row(s) with a non-finite active_mean_wkg")
    below = pl.col("active_mean_wkg") < p["floor_mean_wkg"]
    prot = pl.col("floor_mmp_protected")
    want_pass = ~(below & ~prot)
    checks = {
        "floor_gate_pass != NOT(mean < floor AND NOT protected)": pl.col("floor_gate_pass")
        != want_pass,
        "floor_kept_by_protection != (mean < floor AND protected)": pl.col(
            "floor_kept_by_protection"
        )
        != below & prot,
        "a cut row (floor_gate_pass false) not skipped as mean_floor_gate with a cleared window": ~pl.col(
            "floor_gate_pass"
        )
        & ~(
            pl.col("skipped")
            & (pl.col("skip_reason") == FLOOR_SKIP_REASON)
            & pl.col("active_start_s").is_null()
            & pl.col("active_end_s").is_null()
        ),
        "a passing row skipped as mean_floor_gate": pl.col("floor_gate_pass")
        & (pl.col("skip_reason") == FLOOR_SKIP_REASON).fill_null(False),
        "historical_pct_gate_cut null-ness differs from live_mean_frac_mmp1200": pl.col(
            "historical_pct_gate_cut"
        ).is_null()
        != pl.col("live_mean_frac_mmp1200").is_null(),
        "historical_pct_gate_cut != (live_mean_frac_mmp1200 < HISTORICAL_MEAN_GATE_FRAC)": pl.col(
            "historical_pct_gate_cut"
        )
        != (pl.col("live_mean_frac_mmp1200") < p["historical_mean_gate_frac"]),
    }
    for name, expr in checks.items():
        n = g.filter(expr.fill_null(False)).height
        if n:
            v.append(f"{n} gated row(s): {name}")
    if u.filter(pl.col("skip_reason") == FLOOR_SKIP_REASON).height:
        v.append("an un-gated row carries skip_reason mean_floor_gate")
    return v
