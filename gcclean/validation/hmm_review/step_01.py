"""
Step 01 -- the human review of the HMM active-window labels, reported descriptively.

The HMM that marks each ride's active window was tuned against a hand-marked sample and
then checked by human review after its setting was frozen (fixed before the review and not
changed after it; the post-freeze review is that check). Those reviews ran on an earlier build of
the dataset in April 2026; their files ship byte for byte in inputs/ and are pinned by sha256
(config.PINNED_INPUT_SHA256). Results only: no threshold,
pass mark or gate.

  hmm_calibration       one row: the calibration summary as recorded, with the setting it
                        scored (calibrated_config_tag) beside the setting that labelled the
                        corpus (production_config_tag, from the corpus build summary) and
                        whether they are the same; the post-processing of the hand marks
                        it scored against (starts snapped to 0, bounds moved, skips added
                        after the fact), counted against the raw first-pass marks.
  hmm_annotator_icc     the annotator's agreement with their own re-labelling: ICC(A,1)
                        with its own interval, recomputed here from the pinned annotations,
                        for the start and end of the window, on every ride live in both
                        passes and on the subset whose two pass starts already agree within
                        START_AGREEMENT_S (conditioned on the agreement it measures).
  hmm_review_verdicts   the post-freeze review by stratum and the separate random review,
                        each with and without the rides that were in an earlier tuning or
                        review set (calibration, eval_500, eval_1000, work audit): rides,
                        pass / fail / indeterminate, the failed share with indeterminate
                        counted as pass (low) and as fail (high), re-decided rides, rides
                        whose decision changed, and decision-gap quantiles.

A ride decided more than once keeps its latest decision (ties on decided_at HALT). The
reviews record a verdict per ride, not a window, so no window-overlap measure exists.

# Failure modes this code guards against (each would otherwise give a plausible-looking wrong value):
# - Inputs read without verification.
#   Handling: the runner reads each input only if its bytes match config's pin.
# - A calibration of one HMM setting presented as the calibration of another.
#   Handling: both tags are deposited with calibrated_setting_is_production.
# - Hand marks rewritten by post-processing read as raw human judgement.
#   Handling: snapped, moved and post-hoc-skipped counts are deposited; the raw first-pass
#   ride set must equal the post-processed one, else HALT.
# - A copied statistic the pinned rows do not reproduce.
#   Handling: the ICC is recomputed from the pinned annotations, not copied.
# - A subset chosen by its own outcome read as a property of the rides.
#   Handling: the subset is named by its rule (sample_rule) beside the unconditional row.
# - Summary fields missing, or counts that do not add up.
#   Handling: every field is required; both-live + both-skip + disagree = n_paired = the
#   first-pass rides; containment_rate x n_both_live must be a whole number; n_both_live
#   and n_paired must be positive; HALT otherwise.
# - A verdict, stratum or null outside the declared sets counted in another.
#   Handling: HALT on any decision outside DECISIONS, selection reason outside the strata,
#   ride in two strata, null decision or decided_at, or a decided_at tie within a ride.
# - Indeterminate verdicts read as passes in a failure rate.
#   Handling: the failed share is deposited as a low and a high bound.
"""
from __future__ import annotations

import json

import polars as pl

from gcclean.validation.hmm_review.config import (
    BOUND_MOVED_S,
    CALIBRATION_PASS,
    DECISION_GAP_QUANTILES,
    DECISIONS,
    FLAG_PREFIX,
    ICC_CI_LEVEL,
    ICC_ENDPOINTS,
    RELABEL_PASS,
    START_AGREEMENT_S,
    STRATA,
)
from gcclean.validation.hmm_review.icc import icc_a1

RIDE = ["athlete_id", "year", "ride_idx"]
_ANN = [*RIDE, "annotation_pass", "annotator_id", "active_start_s", "active_end_s", "skipped"]
READS = {
    "calibration_summary": ["json"],
    "corpus_summary": ["json"],
    "human_annotations": _ANN,
    "annotations_raw": _ANN,
    "validation_verdicts": [*RIDE, "selection_reason", "decision", "reviewer_id",
                            "decided_at"],
    "random_verdicts": [*RIDE, "decision", "reviewer_id", "decided_at", "sample_seed",
                        "sample_n"],
    "eval_500": RIDE,
    "eval_1000": RIDE,
    "work_audit": RIDE,
}
OUTPUTS = {
    "hmm_calibration": "outputs/hmm_calibration.parquet",
    "hmm_annotator_icc": "outputs/hmm_annotator_icc.parquet",
    "hmm_review_verdicts": "outputs/hmm_review_verdicts.parquet",
}
SUMMARY_FIELDS = {
    "n_paired": pl.Int64, "n_both_live": pl.Int64, "n_both_skip": pl.Int64,
    "n_disagree": pl.Int64, "skip_agreement_rate": pl.Float64,
    "containment_rate": pl.Float64, "containment_slack_s": pl.Float64,
    "head_slack_p05": pl.Float64, "head_slack_p50": pl.Float64, "head_slack_p95": pl.Float64,
    "tail_slack_p05": pl.Float64, "tail_slack_p50": pl.Float64, "tail_slack_p95": pl.Float64,
    "annotator_id": pl.String, "written_at": pl.String,
}
CALIBRATION_SCHEMA = {
    "calibrated_config_tag": pl.String, "production_config_tag": pl.String,
    "calibrated_setting_is_production": pl.Boolean,
    "n_calibration_rides": pl.Int64, **SUMMARY_FIELDS,
    "n_human_skips": pl.Int64, "n_human_skips_added_after_marking": pl.Int64,
    "n_starts_snapped_to_zero": pl.Int64, "n_starts_moved": pl.Int64,
    "n_ends_moved": pl.Int64,
}
ICC_SCHEMA = {"sample": pl.String, "sample_rule": pl.String, "endpoint": pl.String,
              "estimator": pl.String, "n_relabelled": pl.Int64, "n_rides": pl.Int64,
              "n_start_zero_in_both": pl.Int64, "icc": pl.Float64, "ci_low": pl.Float64,
              "ci_high": pl.Float64, "ci_level": pl.Float64}
VERDICT_SCHEMA = {
    "review": pl.String, "stratum": pl.String, "design_set_rides": pl.String,
    "n_rides": pl.Int64, "n_pass": pl.Int64, "n_fail": pl.Int64, "n_indeterminate": pl.Int64,
    "fail_pct_low": pl.Float64, "fail_pct_high": pl.Float64,
    "n_in_design_sets": pl.Int64, "n_redecided": pl.Int64, "n_decision_changed": pl.Int64,
    "gap_s_p05": pl.Float64, "gap_s_p50": pl.Float64, "gap_s_p95": pl.Float64,
    "sample_seed": pl.Int64, "reviewer_ids": pl.String,
    "first_decided_at": pl.Datetime("us"), "last_decided_at": pl.Datetime("us"),
}


def _halt(msg: str) -> None:
    raise SystemExit(f"\n[step_01] HALT: {msg}\n")


def _json(frame: pl.DataFrame) -> dict:
    return json.loads(frame["json"][0])


def calibration_table(summary: dict, corpus: dict, annotations: pl.DataFrame,
                      raw: pl.DataFrame) -> pl.DataFrame:
    missing = [k for k in [*SUMMARY_FIELDS, "config_tag"] if k not in summary]
    if missing or "config_tag_hmm" not in corpus:
        _halt(f"summary lacks {missing} or the corpus summary lacks config_tag_hmm")
    s = summary
    first = annotations.filter(pl.col("annotation_pass") == CALIBRATION_PASS)
    raw1 = raw.filter(pl.col("annotation_pass") == CALIBRATION_PASS)
    if first.select(RIDE).n_unique() != first.height or raw1.height != first.height:
        _halt("first-pass annotations repeat a ride, or raw and post-processed differ in size")
    for col in ("skipped", "annotator_id"):
        if first[col].null_count() or raw1[col].null_count():
            _halt(f"null {col} in the annotations")
    if set(first["annotator_id"].unique()) != {s["annotator_id"]}:
        _halt("first-pass annotator differs from the summary's annotator_id")
    both = first.join(raw1, on=RIDE, how="inner", suffix="_raw")
    if both.height != first.height:
        _halt("raw and post-processed first-pass ride sets differ")
    n_rides = first.height
    if s["n_both_live"] + s["n_both_skip"] + s["n_disagree"] != s["n_paired"]:
        _halt("both-live + both-skip + disagree != n_paired")
    if s["n_paired"] != n_rides or s["n_both_live"] <= 0:
        _halt(f"n_paired {s['n_paired']} != first-pass rides {n_rides}, or no both-live ride")
    if abs(s["skip_agreement_rate"] - (s["n_both_live"] + s["n_both_skip"]) / s["n_paired"]) > 1e-12:
        _halt("skip_agreement_rate != (both-live + both-skip) / n_paired")
    contained = s["containment_rate"] * s["n_both_live"]
    if abs(contained - round(contained)) > 1e-9:
        _halt(f"containment_rate x n_both_live = {contained} is not a whole number")
    live = both.filter(~pl.col("skipped"))
    moved = lambda c: (pl.col(c) - pl.col(f"{c}_raw")).abs() > BOUND_MOVED_S  # noqa: E731
    calibrated, production = s["config_tag"], corpus["config_tag_hmm"]
    row = {"calibrated_config_tag": calibrated, "production_config_tag": production,
           "calibrated_setting_is_production": calibrated.startswith(production)
           or production.startswith(calibrated),
           "n_calibration_rides": n_rides, **{k: s[k] for k in SUMMARY_FIELDS},
           "n_human_skips": int(first["skipped"].sum()),
           "n_human_skips_added_after_marking": both.filter(
               pl.col("skipped") & ~pl.col("skipped_raw")).height,
           "n_starts_snapped_to_zero": live.filter(
               (pl.col("active_start_s") == 0) & (pl.col("active_start_s_raw") != 0)).height,
           "n_starts_moved": live.filter(moved("active_start_s")).height,
           "n_ends_moved": live.filter(moved("active_end_s")).height}
    return pl.DataFrame([row], schema=CALIBRATION_SCHEMA)


def icc_table(annotations: pl.DataFrame) -> pl.DataFrame:
    def live(p):
        return (annotations.filter((pl.col("annotation_pass") == p) & ~pl.col("skipped"))
                .select([*RIDE, *ICC_ENDPOINTS]))
    n_relabelled = annotations.filter(pl.col("annotation_pass") == RELABEL_PASS).height
    pairs = live(CALIBRATION_PASS).join(live(RELABEL_PASS), on=RIDE, suffix="_2").sort(RIDE)
    within = pairs.filter((pl.col("active_start_s") - pl.col("active_start_s_2")).abs()
                          <= START_AGREEMENT_S)
    samples = [("all_live_both_passes", "every ride live in both passes", pairs),
               ("start_within_300s", f"rides whose two pass starts differ by at most "
                f"{START_AGREEMENT_S:g} s; conditioned on the agreement it measures", within)]
    rows = []
    for name, rule, frame in samples:
        zero = frame.filter((pl.col("active_start_s") == 0)
                            & (pl.col("active_start_s_2") == 0)).height
        for e in ICC_ENDPOINTS:
            r = icc_a1(frame.select(e, f"{e}_2").to_numpy(), ICC_CI_LEVEL)
            rows.append({"sample": name, "sample_rule": rule, "endpoint": e,
                         "estimator": "ICC(A,1)", "n_relabelled": n_relabelled,
                         "n_rides": r["n"], "n_start_zero_in_both": zero, "icc": r["icc"],
                         "ci_low": r["ci_low"], "ci_high": r["ci_high"],
                         "ci_level": ICC_CI_LEVEL})
    return pl.DataFrame(rows, schema=ICC_SCHEMA)


def _checked(verdicts: pl.DataFrame) -> pl.DataFrame:
    if verdicts["decision"].null_count() or verdicts["decided_at"].null_count():
        _halt("null decision or decided_at")
    bad = verdicts.filter(~pl.col("decision").is_in(list(DECISIONS)))
    if bad.height:
        _halt(f"decisions outside {DECISIONS}: {bad['decision'].unique().to_list()}")
    if verdicts.select([*RIDE, "decided_at"]).is_duplicated().any():
        _halt("a ride has two decisions at the same decided_at")
    gaps = (verdicts.sort("decided_at")
            .with_columns(pl.col("decided_at").diff().dt.total_microseconds()
                          .truediv(1e6).alias("gap_s")))
    return gaps


def _summary(review, stratum, design, rows_all: pl.DataFrame, design_set: pl.DataFrame,
             seed) -> dict:
    latest = rows_all.sort([*RIDE, "decided_at"]).group_by(RIDE, maintain_order=True).last()
    per_ride = rows_all.group_by(RIDE).agg(pl.len().alias("n"),
                                           pl.col("decision").n_unique().alias("k"))
    c = {d: latest.filter(pl.col("decision") == d).height for d in DECISIONS}
    n = latest.height
    if n == 0:
        _halt(f"{review}/{stratum}/{design}: no rides")
    q = rows_all["gap_s"].drop_nulls().quantile
    return {"review": review, "stratum": stratum, "design_set_rides": design, "n_rides": n,
            "n_pass": c["pass"], "n_fail": c["fail"], "n_indeterminate": c["indeterminate"],
            "fail_pct_low": 100.0 * c["fail"] / n,
            "fail_pct_high": 100.0 * (c["fail"] + c["indeterminate"]) / n,
            "n_in_design_sets": latest.join(design_set, on=RIDE, how="semi").height,
            "n_redecided": per_ride.filter(pl.col("n") > 1).height,
            "n_decision_changed": per_ride.filter(pl.col("k") > 1).height,
            **{f"gap_s_p{int(p * 100):02d}": q(p, "linear") for p in DECISION_GAP_QUANTILES},
            "sample_seed": seed,
            "reviewer_ids": ",".join(sorted(rows_all["reviewer_id"].unique().to_list())),
            "first_decided_at": rows_all["decided_at"].min(),
            "last_decided_at": rows_all["decided_at"].max()}


def _both_ways(review, stratum, rows: pl.DataFrame, design_set: pl.DataFrame, seed) -> list:
    out = [_summary(review, stratum, "included", rows, design_set, seed)]
    kept = rows.join(design_set, on=RIDE, how="anti")
    out.append(_summary(review, stratum, "excluded", kept, design_set, seed))
    return out


def verdict_table(validation, random, annotations, eval_500, eval_1000, work_audit):
    design_set = pl.concat([
        annotations.filter(pl.col("annotation_pass") == CALIBRATION_PASS).select(RIDE),
        eval_500.select(RIDE), eval_1000.select(RIDE), work_audit.select(RIDE)]).unique()
    v = _checked(validation.with_columns(
        pl.when(pl.col("selection_reason").str.starts_with(FLAG_PREFIX))
        .then(pl.lit("work_flagged")).otherwise(pl.col("selection_reason")).alias("stratum")))
    bad = v.filter(~pl.col("stratum").is_in(list(STRATA)))
    if bad.height:
        _halt(f"selection reasons outside the strata: "
              f"{bad['selection_reason'].unique().to_list()}")
    if v.group_by(RIDE).agg(pl.col("stratum").n_unique().alias("k")).filter(
            pl.col("k") > 1).height:
        _halt("a ride appears in more than one stratum")
    rows = []
    for stratum in STRATA:
        rows += _both_ways("stratified_review", stratum, v.filter(pl.col("stratum") == stratum),
                           design_set, None)
    r = _checked(random)
    seeds = r["sample_seed"].unique().to_list()
    if len(seeds) != 1 or r["sample_n"].unique().to_list() != [r.select(RIDE).n_unique()]:
        _halt(f"random review: seed {seeds}, sample_n {r['sample_n'].unique().to_list()} vs "
              f"{r.select(RIDE).n_unique()} rides")
    rows += _both_ways("random_review", "random", r, design_set, int(seeds[0]))
    return pl.DataFrame(rows, schema=VERDICT_SCHEMA)


def transform(inputs: dict) -> dict:
    ann = inputs["human_annotations"].collect()
    return {
        "hmm_calibration": calibration_table(_json(inputs["calibration_summary"].collect()),
                                             _json(inputs["corpus_summary"].collect()), ann,
                                             inputs["annotations_raw"].collect()),
        "hmm_annotator_icc": icc_table(ann),
        "hmm_review_verdicts": verdict_table(
            inputs["validation_verdicts"].collect(), inputs["random_verdicts"].collect(), ann,
            inputs["eval_500"].collect(), inputs["eval_1000"].collect(),
            inputs["work_audit"].collect()),
    }
