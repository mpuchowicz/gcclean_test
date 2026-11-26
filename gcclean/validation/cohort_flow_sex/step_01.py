"""
Step 01 -- whether female and male athlete-years are removed at equal rates, stage by stage.

For each screening stage of the GCclean build, in execution order: the athlete-years at
risk are those remaining before the stage, and the stage removes some of them. Each stage
gets a 2x2 table (removed vs kept, female vs male), the conditional maximum-likelihood
odds ratio of removal (female vs male) with its exact confidence interval, and the central
exact p that interval inverts. Holm adjusts the ten stage p values as one family. The
whole pipeline (removed at any stage vs delivered) is tested on its own line, outside that
family.

An athlete's seasons are not independent. Each row therefore also carries an
athlete-clustered permutation test of the same estimand, the female-minus-male removal
rate per athlete-year: sex is reshuffled among the athletes at risk, each athlete keeping
all their seasons, N_PERMUTATIONS times from a fixed seed. The
permutation p values get their own Holm family. The athletes at risk per sex are reported
and reconciled with phase A's n_athletes.

Sex is the build's athlete_json_metadata.gender, the field the build's own sex-specific
cuts read. It is checked against the deposit's athletes.sex for every delivered
athlete. Disclosed limit: the build records every athlete as F or M; whether "M" includes
GoldenCheetah profiles where sex was never set is not recorded (a birth-year-2000 spike
suggests some defaults; excluding those athletes leaves the whole-pipeline result standing).

Inputs (READS): tk_ay (build cut ledger), build_sex (athlete_json_metadata), ay_meta and
athlete_meta (the deposit's athlete_years and athletes tables), phase_a_flow (phase A's
cohort_flow_table).

Output cohort_flow_sex_tests: one row per stage (10) plus the whole pipeline.

# Failure modes this code guards against (each would otherwise give a plausible-looking wrong value):
# - An AY with no sex, or a sex code outside SEX_CODES, dropped or folded into a sex.
#   Handling: every ledger athlete must have exactly one metadata row with a code in
#   SEX_CODES; anything else HALTs.
# - A duplicated (athlete_id, year) counted twice.
#   Handling: HALT on any duplicated ledger key.
# - The build's sex disagreeing with the deliverable's, or an athlete present on one side
#   only.
#   Handling: the surviving athletes must equal the athletes table's athletes both ways, and
#   every one's two sex codes must agree; HALT otherwise.
# - The stage taxonomy drifting from phase A's.
#   Handling: every stage's remaining and removed AYs, and its athletes at risk, must equal
#   phase A's deposit; HALT otherwise.
# - The funnel terminus disagreeing with the delivered cohort.
#   Handling: the surviving AY set is anti-joined both ways against the athlete_years table; HALT.
# - Clustered athlete-years read as independent.
#   Handling: every row carries the athlete-clustered permutation p beside the exact p.
"""
from __future__ import annotations

import polars as pl

from gcclean.validation.cohort_flow_sex.config import (
    CI_LEVEL,
    N_PERMUTATIONS,
    PERM_SEED,
    PERM_TOL,
    SEX_CODES,
    SEX_LABELS,
    SEX_SPECIFIC_THRESHOLD_STAGES,
)
from gcclean.validation.cohort_flow_sex.sex_flow import (
    PIPELINE_LABEL,
    PIPELINE_STAGE,
    STAGE_LABELS,
    STAGE_ORDER,
    cluster_permutation_p,
    holm,
    stage_expr,
    stage_rank_expr,
    two_by_two_test,
)

KEY = ["athlete_id", "year"]
READS = {
    "tk_ay": ["athlete_id", "year", "status", "cut_at", "cut_reason"],
    "build_sex": ["athlete_id", "gender"],
    "ay_meta": ["athlete_id", "year"],
    "athlete_meta": ["athlete_id", "sex"],
    "phase_a_flow": ["stage", "n_ays", "removed_ays", "n_athletes"],
}
OUTPUTS = {"cohort_flow_sex_tests": "outputs/cohort_flow_sex_tests.parquet"}

SCHEMA = {
    "stage": pl.String, "label": pl.String, "rank": pl.Int64, "family": pl.String,
    "sex_specific_threshold": pl.Boolean,
    "f_at_risk": pl.Int64, "f_removed": pl.Int64, "m_at_risk": pl.Int64, "m_removed": pl.Int64,
    "f_removed_pct": pl.Float64, "m_removed_pct": pl.Float64,
    "odds_ratio": pl.Float64, "ci_low": pl.Float64, "ci_high": pl.Float64,
    "ci_level": pl.Float64, "or_status": pl.String, "ci_note": pl.String,
    "p_value": pl.Float64, "p_holm": pl.Float64,
    "f_athletes_at_risk": pl.Int64, "m_athletes_at_risk": pl.Int64,
    "removal_rate_diff_pp": pl.Float64,
    "perm_p_value": pl.Float64, "perm_p_holm": pl.Float64, "n_permutations": pl.Int64,
    "n_tests_in_family": pl.Int64,
}


def _halt(msg: str) -> None:
    raise SystemExit(f"\n[step_01] HALT: {msg}\n")


def ledger_with_sex(tk: pl.DataFrame, build_sex: pl.DataFrame) -> pl.DataFrame:
    """The ledger with each AY's stage, rank and sex; HALTs on a duplicated AY, an AY
    without a valid sex, or an unknown stage."""
    if tk.select(KEY).is_duplicated().any():
        _halt(f"{int(tk.select(KEY).is_duplicated().sum())} ledger rows repeat an "
              f"(athlete_id, year)")
    dup = build_sex.group_by("athlete_id").len().filter(pl.col("len") > 1)
    if dup.height:
        _halt(f"{dup.height} athlete(s) carry more than one build metadata row")
    out = (tk.with_columns(stage_expr().alias("stage"))
           .join(build_sex, on="athlete_id", how="left"))
    bad_sex = out.filter(pl.col("gender").is_null() | ~pl.col("gender").is_in(list(SEX_CODES)))
    if bad_sex.height:
        _halt(f"{bad_sex.height} athlete-year(s) have no sex or a code outside {SEX_CODES}: "
              f"{bad_sex.select('gender').unique().to_series().to_list()}")
    unknown = out.filter(pl.col("stage") == "__unknown__")
    if unknown.height:
        _halt(f"{unknown.height} athlete-year(s) map to no known stage, e.g. "
              f"{unknown.select(['cut_at', 'cut_reason']).unique().head(5).to_dicts()}")
    return out.with_columns(stage_rank_expr().alias("rank"))


def check_sex_against_deliverable(ledger: pl.DataFrame, athlete_meta: pl.DataFrame) -> None:
    want = {v: k for k, v in SEX_LABELS.items()}
    delivered = athlete_meta.with_columns(
        pl.col("sex").replace_strict(want, default=None).alias("code"))
    if delivered["code"].null_count():
        _halt(f"athlete_meta.sex holds values outside {list(want)}")
    surviving = (ledger.filter(pl.col("stage") == "surviving")
                 .select(["athlete_id", "gender"]).unique())
    only_ledger = surviving.join(delivered, on="athlete_id", how="anti").height
    only_meta = delivered.join(surviving, on="athlete_id", how="anti").height
    if only_ledger or only_meta:
        _halt(f"surviving athletes and athlete_meta differ: {only_ledger} only surviving, "
              f"{only_meta} only in athlete_meta")
    differ = (surviving.join(delivered, on="athlete_id", how="inner")
              .filter(pl.col("gender") != pl.col("code")))
    if differ.height:
        _halt(f"{differ.height} delivered athlete(s) have a build sex that differs from "
              f"athlete_meta.sex")


def check_terminus(ledger: pl.DataFrame, ay_meta: pl.DataFrame) -> None:
    kept = ledger.filter(pl.col("stage") == "surviving").select(KEY)
    delivered = ay_meta.select(KEY).unique()
    a = kept.join(delivered, on=KEY, how="anti").height
    b = delivered.join(kept, on=KEY, how="anti").height
    if a or b:
        _halt(f"surviving AYs disagree with ay_meta: {a} only in the ledger, {b} only "
              f"delivered")


def _row_tests(at_risk: pl.DataFrame, removed: pl.Expr, seed: int) -> dict:
    """The exact 2x2 test and the athlete-clustered permutation test over `at_risk`."""
    per_ay = at_risk.with_columns(removed.alias("removed"))
    counts = {}
    for code in SEX_CODES:
        s = per_ay.filter(pl.col("gender") == code)
        counts[code] = (s.height, int(s["removed"].sum()))
    (f_n, f_rem), (m_n, m_rem) = counts["F"], counts["M"]
    if f_n + m_n != at_risk.height:
        _halt(f"female + male at risk {f_n + m_n} != {at_risk.height}")
    exact = two_by_two_test(f_rem, f_n - f_rem, m_rem, m_n - m_rem, CI_LEVEL)
    ath = (per_ay.group_by(["athlete_id", "gender"])
           .agg(pl.len().alias("n"), pl.col("removed").sum().alias("r"))
           .sort("athlete_id"))
    female = (ath["gender"] == "F").to_numpy()
    diff, perm_p = cluster_permutation_p(ath["r"].to_numpy().astype(float),
                                         ath["n"].to_numpy().astype(float), female,
                                         N_PERMUTATIONS, seed, PERM_TOL)
    return {"f_at_risk": f_n, "f_removed": f_rem, "m_at_risk": m_n, "m_removed": m_rem,
            **exact, "f_athletes_at_risk": int(female.sum()),
            "m_athletes_at_risk": int((~female).sum()),
            "removal_rate_diff_pp": 100.0 * diff, "perm_p_value": perm_p}


def stage_rows(ledger: pl.DataFrame) -> list[dict]:
    rows = []
    for stage, label in STAGE_LABELS:
        r = STAGE_ORDER[stage]
        rows.append({"stage": stage, "label": label, "rank": r, "family": "stage",
                     "sex_specific_threshold": stage in SEX_SPECIFIC_THRESHOLD_STAGES,
                     **_row_tests(ledger.filter(pl.col("rank") >= r), pl.col("rank") == r,
                                  PERM_SEED + r)})
    return rows


def pipeline_row(ledger: pl.DataFrame) -> dict:
    r = len(STAGE_ORDER)
    return {"stage": PIPELINE_STAGE, "label": PIPELINE_LABEL, "rank": r,
            "family": "pipeline", "sex_specific_threshold": False,
            **_row_tests(ledger, pl.col("stage") != "surviving", PERM_SEED + r)}


def check_against_phase_a(rows: list[dict], flow: pl.DataFrame) -> None:
    """Each stage's (remaining, removed) AYs equal phase A's row; its athletes at risk equal
    phase A's athletes remaining after the previous stage (raw for the first)."""
    want = {r["stage"]: r for r in flow.iter_rows(named=True)}
    order = ["raw", *(s for s, _ in STAGE_LABELS)]
    if [s for s in order if s not in want]:
        _halt(f"phase A's table lacks stages {[s for s in order if s not in want]}")
    for prev, r in zip(order, rows):
        removed = r["f_removed"] + r["m_removed"]
        remaining = r["f_at_risk"] + r["m_at_risk"] - removed
        athletes = r["f_athletes_at_risk"] + r["m_athletes_at_risk"]
        w = want[r["stage"]]
        if (remaining, removed, athletes) != (w["n_ays"], w["removed_ays"],
                                              want[prev]["n_athletes"]):
            _halt(f"{r['stage']}: (remaining AYs, removed AYs, athletes at risk) "
                  f"{(remaining, removed, athletes)} != phase A "
                  f"{(w['n_ays'], w['removed_ays'], want[prev]['n_athletes'])}")


def transform(inputs: dict) -> dict:
    ledger = ledger_with_sex(inputs["tk_ay"].collect(), inputs["build_sex"].collect())
    check_sex_against_deliverable(ledger, inputs["athlete_meta"].collect())
    check_terminus(ledger, inputs["ay_meta"].collect())
    rows = stage_rows(ledger)
    check_against_phase_a(rows, inputs["phase_a_flow"].collect())
    for col in ("p", "perm_p"):
        for r, a in zip(rows, holm([r[f"{col}_value"] for r in rows])):
            r[f"{col}_holm"] = a
    for r in rows:
        r["n_tests_in_family"] = len(rows)
    last = pipeline_row(ledger)
    last.update(p_holm=None, perm_p_holm=None, n_tests_in_family=1)
    rows.append(last)
    for r in rows:
        r["f_removed_pct"] = 100.0 * r["f_removed"] / r["f_at_risk"]
        r["m_removed_pct"] = 100.0 * r["m_removed"] / r["m_at_risk"]
        r["ci_level"] = CI_LEVEL
        r["n_permutations"] = N_PERMUTATIONS
    return {"cohort_flow_sex_tests": pl.DataFrame(rows, schema=SCHEMA).select(list(SCHEMA))}
