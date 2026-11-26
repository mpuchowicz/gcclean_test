"""The HMM calibration of the deposited configuration: the annotator's own hand marks against
the active window the deposited HMM marks on each ride (the calibration the
paper reports is of the deposited HMM).

hmm_calibration (step_01) keeps the calibration summary recorded in April 2026
(inputs/hmm_calibration_summary.json) as a record. That summary scored an earlier HMM
configuration, one without min_total_live_s 600, the sprint rescue (sprint_min_dur_s 60,
sprint_peak_mmp_mult 2.0, sprint_max_gap_s 7200) and edge_extend_gap_s 1800, so it does not
describe the deposited HMM. This module scores the deposited HMM itself.

Inputs:
- the hand marks: inputs/human_annotations_pre_postprocess.parquet (the annotator's own marks
  before post-processing), read only at its sha256 pin, of which annotation pass 1 is scored
  (the calibration pass; pass 2 is the annotator's re-labelling of a subset); the April
  eval windows (eval_500, eval_1000) at their pins, for the B1 flag only;
- each hand-marked ride's identity today: <out>/reader_copies/hmm_review/
  human_annotations_pre_postprocess.parquet (activity_id, match_status, in_deposit);
- the deposited HMM window: <out>/build/hmm_annotations_surviving.parquet. A matched ride cut
  after the HMM stage is run through the build's own annotate_one on its substrate rows
  (<out>/build/gcworking), with its athlete-year's 1200 s reference when one exists
  (hmm_source = substrate_rerun);
- each ride's raw GCOD CSV (--gcod), for the April crop start (below);
- the corpus build summary (inputs/step_20g_summary.json, pinned) for the configuration tag.

Clocks. Before the HMM runs, a ride's 1 Hz power is cropped (the pass-1 crop): the crop starts
at 0 for every ride under 24 h and at the best-work 24 h window otherwise. The hand marks count
from the start of the crop as the April 2026 build computed it (april_crop.py, that build's crop
code), recomputed from the raw CSV. The deposited window counts from today's crop start
(hmm_annotations_surviving.pass1_start_s). Both are shifted to raw-CSV seconds.

Agreement: contained() is the containment rule the April 2026 calibration summary was scored
with: head slack = HMM start - human start, tail slack = human end - HMM end,
contained when both are <= 60 s, on rides both mark live; skip agreement = both skip or both
live. Containment favours wider HMM windows: a window that starts early and ends late passes.

Outputs (<out>/validation/hmm_review/, beside step_01's):
- hmm_calibration_deposited: one row per scope, `in_deposit` (matched rides whose activity is
  in the deposit) and `all_matched` (every matched ride with a deposited-configuration window);
- hmm_calibration_deposited_rides: one row per matched ride, keyed on activity_id;
- hmm_calibration_unmatched: rides hand-marked in annotation pass 1 with no window today, with
  the reason.

# Failure modes this code guards against (each would otherwise give a plausible-looking wrong value):
# - Inputs read without verification. Handling: every shipped input is read only at
#   its sha256 pin; the reader copy must have the pinned hand marks' row count, else HALT.
# - A calibration of one HMM setting read as another's. Handling: this table scores
#   the deposited window only and records the corpus configuration tag.
# - Two clocks compared as one. Handling: both windows are shifted to raw-CSV seconds
#   from their own crop starts; a ride without power in its raw CSV HALTs.
# - Rides dropped from the denominator silently. Handling: every ride hand-marked in annotation
#   pass 1 is scored or listed in hmm_calibration_unmatched with its reason; scored + unmatched
#   must equal the pass-1 rides, else HALT.
"""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import polars as pl

from gcclean.build.gcod_csv_read import read_csv_from_zip
from gcclean.build.hmm_annotate import annotate_one, load_mmp_ref
from gcclean.common import halt
from gcclean.validation.hmm_review import config as hmm_config
from gcclean.validation.hmm_review.april_crop import crop_dead_signal, resample_to_1hz

HMM_CONTAINMENT_SLACK_S = 60.0
HAND_MARKS = "human_annotations_pre_postprocess"   # pin name "annotations_raw"
ANNOTATION_PASS = 1
KEY = ["athlete_id", "year", "ride_idx"]
EVAL_FILES = {"eval_500": "eval_500_verdicts", "eval_1000": "eval_1000_verdicts"}
SLACK_QUANTILES = (0.05, 0.5, 0.95)
INPUTS = Path(hmm_config.__file__).resolve().parent / "inputs"
SUMMARY_SCHEMA = {
    "scope": pl.String, "hand_marks": pl.String, "annotation_pass": pl.Int64,
    "production_config_tag": pl.String, "n_hand_marked": pl.Int64, "n_unmatched": pl.Int64,
    "n_paired": pl.Int64, "n_both_live": pl.Int64, "n_both_skip": pl.Int64,
    "n_disagree": pl.Int64, "skip_agreement_rate": pl.Float64, "n_contained": pl.Int64,
    "containment_rate": pl.Float64, "containment_slack_s": pl.Float64,
    "head_slack_p05": pl.Float64, "head_slack_p50": pl.Float64, "head_slack_p95": pl.Float64,
    "tail_slack_p05": pl.Float64, "tail_slack_p50": pl.Float64, "tail_slack_p95": pl.Float64,
    "n_substrate_rerun": pl.Int64, "n_b1_window_moved": pl.Int64,
}


def contained(paired: pl.DataFrame) -> pl.DataFrame:
    """The containment rule the April 2026 calibration summary was scored with."""
    both_live = paired.filter(~pl.col("hmm_skipped") & ~pl.col("human_skipped"))
    both_live = both_live.with_columns([
        (pl.col("hmm_active_start_s") - pl.col("human_start_s")).alias("head_slack_s"),
        (pl.col("human_end_s") - pl.col("hmm_active_end_s")).alias("tail_slack_s"),
    ]).with_columns([
        ((pl.col("head_slack_s") <= HMM_CONTAINMENT_SLACK_S) &
         (pl.col("tail_slack_s") <= HMM_CONTAINMENT_SLACK_S))
        .alias("contained"),
    ])
    return both_live


def _pinned_bytes(pin: str) -> bytes:
    raw = (INPUTS / hmm_config.INPUT_FILES[pin]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != hmm_config.PINNED_INPUT_SHA256[pin]:
        halt(f"{hmm_config.INPUT_FILES[pin]} is not the pinned file")
    return raw


def _pinned(pin: str) -> pl.DataFrame:
    return pl.read_parquet(io.BytesIO(_pinned_bytes(pin)))


def _todays_hmm(out: Path, rides: pl.DataFrame) -> tuple[pl.DataFrame, list[dict]]:
    """The deposited configuration's window for every ride: the build's annotation, or the
    build's annotate_one on the substrate for a ride cut after the HMM stage. Rides with no
    substrate rows are returned apart."""
    cols = [*KEY, "pass1_start_s", "active_start_s", "active_end_s", "skipped"]
    today = (pl.read_parquet(out / "build" / "hmm_annotations_surviving.parquet", columns=cols)
             .join(rides.select(KEY), on=KEY, how="semi")
             .with_columns(pl.lit("hmm_annotations_surviving").alias("hmm_source")))
    refs = load_mmp_ref(pl.read_parquet(out / "build" / "season_mmp_9_postrecheck.parquet"))
    rerun, absent = [], []
    for r in rides.join(today, on=KEY, how="anti").iter_rows(named=True):
        p = out / "build" / "gcworking" / f"athlete_id={r['athlete_id']}" / "part.parquet"
        g = (pl.read_parquet(p, columns=["year", "ride_idx", "secs", "power"])
             .filter((pl.col("year") == r["year"]) & (pl.col("ride_idx") == r["ride_idx"]))
             if p.exists() else None)
        if g is None or g.height == 0:
            absent.append({**{k: r[k] for k in KEY}, "reason": "not_in_todays_substrate"})
            continue
        row = annotate_one(dict(r), g["secs"].to_numpy(), g["power"].to_numpy(),
                           refs.get((r["athlete_id"], int(r["year"]))))
        rerun.append({k: row[k] for k in cols})
    sub = pl.DataFrame(rerun, schema={c: today.schema[c] for c in cols}).with_columns(
        pl.lit("substrate_rerun").alias("hmm_source"))
    return pl.concat([today, sub], how="vertical"), absent


def _summary(scope: str, sub: pl.DataFrame, n_marked: int, n_unmatched: int, tag: str) -> dict:
    if sub.height == 0:
        halt(f"hmm calibration ({scope}): no paired ride")
    lv = sub.filter(~pl.col("human_skipped") & ~pl.col("hmm_skipped"))
    if lv.height == 0:
        halt(f"hmm calibration ({scope}): no ride both mark live")
    both_skip = sub.filter(pl.col("human_skipped") & pl.col("hmm_skipped")).height
    n_cont = int(lv["contained"].sum())
    q = {f"{e}_slack_p{int(p * 100):02d}": float(lv[f"{e}_slack_s"].quantile(p, "linear"))
         for e in ("head", "tail") for p in SLACK_QUANTILES}
    return {"scope": scope, "hand_marks": HAND_MARKS, "annotation_pass": ANNOTATION_PASS,
            "production_config_tag": tag, "n_hand_marked": n_marked, "n_unmatched": n_unmatched,
            "n_paired": sub.height, "n_both_live": lv.height, "n_both_skip": both_skip,
            "n_disagree": sub.height - lv.height - both_skip,
            "skip_agreement_rate": float(sub["skip_agree"].mean()), "n_contained": n_cont,
            "containment_rate": n_cont / lv.height,
            "containment_slack_s": HMM_CONTAINMENT_SLACK_S, **q,
            "n_substrate_rerun": sub.filter(pl.col("hmm_source") == "substrate_rerun").height,
            "n_b1_window_moved": int(sub["b1_window_moved"].fill_null(False).sum())}


def run(out: Path, gcod: Path | None) -> None:
    if gcod is None:
        halt("hmm-review needs --gcod (the raw CSVs give April's crop start)")
    dest = out / "validation" / "hmm_review"
    if not dest.is_dir():
        halt(f"{dest} is missing: step_01 writes it first")

    marks = _pinned("annotations_raw")
    ident = pl.read_parquet(out / "reader_copies" / "hmm_review" / f"{HAND_MARKS}.parquet")
    if ident.height != marks.height:
        halt("the reader copy and the pinned hand marks differ in rows")
    marks = (marks.with_columns(ident.select("activity_id", "match_status", "in_deposit"))
             .filter(pl.col("annotation_pass") == ANNOTATION_PASS))
    n_marked = marks.height
    matched = marks.filter(pl.col("activity_id").is_not_null())
    unmatched = [{**{k: r[k] for k in KEY}, "reason": r["match_status"]}
                 for r in marks.filter(pl.col("activity_id").is_null()).iter_rows(named=True)]

    rides = matched.select(*KEY, "activity_id", "match_status", "in_deposit").unique().sort(KEY)
    if rides.height != matched.height:
        halt("a ride carries more than one pass-1 mark")
    hmm, absent = _todays_hmm(out, rides)
    unmatched += absent

    zips = dict(pl.read_parquet(out / "build" / "original_key.parquet",
                                columns=["athlete_id", "filename"]).iter_rows())
    csv = pl.read_parquet(out / "build" / "ride_csv_filename_map.parquet",
                          columns=[*KEY, "csv_filename"])
    crops = []
    for r in hmm.join(csv, on=KEY).sort(KEY).iter_rows(named=True):
        df = read_csv_from_zip(gcod / zips[r["athlete_id"]], r["csv_filename"])
        if "power" not in df.columns or df.height == 0:
            halt(f"{r['csv_filename']}: no power in the raw CSV")
        secs = df["secs"].to_list() if "secs" in df.columns else list(range(df.height))
        p = resample_to_1hz(secs, df["power"].to_list())
        crops.append({**{k: r[k] for k in KEY},
                      "april_crop_start_s": int(crop_dead_signal(p).start_idx)})
    crop = pl.DataFrame(crops)
    if crop.height != hmm.height:
        halt("a ride with a window has no raw CSV in the filename map")

    paired = (matched.join(hmm, on=KEY, suffix="_hmm").join(crop, on=KEY)
              .select(*KEY, "activity_id", "match_status", "in_deposit",
                      (pl.col("active_start_s") + pl.col("april_crop_start_s")).alias("human_start_s"),
                      (pl.col("active_end_s") + pl.col("april_crop_start_s")).alias("human_end_s"),
                      pl.col("skipped").alias("human_skipped"),
                      (pl.col("active_start_s_hmm") + pl.col("pass1_start_s"))
                      .cast(pl.Float64).alias("hmm_active_start_s"),
                      (pl.col("active_end_s_hmm") + pl.col("pass1_start_s"))
                      .cast(pl.Float64).alias("hmm_active_end_s"),
                      pl.col("skipped_hmm").alias("hmm_skipped"), "hmm_source",
                      "april_crop_start_s", pl.col("pass1_start_s").alias("today_crop_start_s")))
    if paired.height + len(unmatched) != n_marked:
        halt(f"scored {paired.height} + unmatched {len(unmatched)} != pass-1 rides {n_marked}")
    live = contained(paired).select(*KEY, "head_slack_s", "tail_slack_s", "contained")
    res = (paired.join(live, on=KEY, how="left")
           .with_columns((pl.col("human_skipped") == pl.col("hmm_skipped")).alias("skip_agree")))

    # April eval windows for hand-marked rides in an eval sample (pass-1 crop seconds -> raw).
    evals = []
    for name in EVAL_FILES:
        e = _pinned(name).select(*KEY, "hmm_skipped", "hmm_active_start_s", "hmm_active_end_s")
        evals.append(e.with_columns(pl.lit(name).alias("april_eval_sample")))
    ev = (pl.concat(evals).unique(KEY, keep="first").join(crop, on=KEY)
          .select(*KEY, "april_eval_sample",
                  (pl.col("hmm_active_start_s") + pl.col("april_crop_start_s")).alias("april_eval_start_s"),
                  (pl.col("hmm_active_end_s") + pl.col("april_crop_start_s")).alias("april_eval_end_s"),
                  pl.col("hmm_skipped").alias("april_eval_skipped")))
    res = res.join(ev, on=KEY, how="left").with_columns(
        pl.when(pl.col("april_eval_sample").is_null()).then(None)
        .otherwise((pl.col("april_eval_skipped") != pl.col("hmm_skipped"))
                   | ((pl.col("april_eval_start_s") - pl.col("hmm_active_start_s")).abs() > 0.5)
                   | ((pl.col("april_eval_end_s") - pl.col("hmm_active_end_s")).abs() > 0.5))
        .alias("b1_window_moved")).sort(KEY)

    tag = json.loads(_pinned_bytes("corpus_summary").decode("utf-8"))["config_tag_hmm"]
    n_un = len(unmatched)
    summary = pl.DataFrame(
        [_summary("in_deposit", res.filter(pl.col("in_deposit")), n_marked, n_un, tag),
         _summary("all_matched", res, n_marked, n_un, tag)], schema=SUMMARY_SCHEMA)
    summary.write_parquet(dest / "hmm_calibration_deposited.parquet")
    res.drop("ride_idx").write_parquet(dest / "hmm_calibration_deposited_rides.parquet")
    pl.DataFrame(unmatched, schema={"athlete_id": pl.String, "year": pl.Int64,
                                    "ride_idx": pl.Int64, "reason": pl.String}).sort(KEY) \
        .write_parquet(dest / "hmm_calibration_unmatched.parquet")
    print("validation hmm-review: hmm_calibration_deposited "
          + json.dumps(summary.select("scope", "n_paired", "n_both_live", "skip_agreement_rate",
                                      "containment_rate").to_dicts()), flush=True)
