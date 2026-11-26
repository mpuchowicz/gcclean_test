"""Reader copies of the HMM review's hand-marked files, keyed on (athlete_id, activity_id).

The hmm_review analysis reads nine hand-marked files, kept unchanged at their sha256 pins in
gcclean/validation/hmm_review/inputs. They were made against the 2026-04-24 build and identify
rides by (athlete_id, year, ride_idx). The deposit identifies rides by activity_id (the CSV file
name without ".csv") and carries no ride_idx. These copies add activity_id. A key is accepted only
when the ride's identity is established for that key; nothing is inferred from ride_idx alone:

1. April manifest (exact). The April annotation, eval_500 and eval_1000 manifests (shipped in
   inputs/ at their pins) record each sampled ride's csv_filename.
   activity_id is that file name. Where today's build pairs the same key, its csv_filename must
   be the same file, or the copy halts.
2. Work, exact. For a work-audit ride, the cropped total work is recomputed from today's
   substrate (<out>/build/gcworking) with the build's shared densify-and-crop helper
   (gcclean.build.substrate_power), the path the recorded totals were computed with. It must
   equal the recorded total_work_j to a relative 1e-9 (float summation order only).
3. Work, within 5 %. As 2, with the recomputed work within 5 % of the recorded total. Today's
   substrate differs from the 2026-04-24 build's (the spike and flat-top filter removes power),
   so a same-ride difference is a small loss of work. It is reported as its own status so a reader
   can keep exact matches only.

A key established in any file holds in every file: the nine files share one build. Every row
gets match_status (matched_<how> or unmatched_<reason>) and in_deposit (whether the activity is
in the deposit's activities table). activity_id is null for unmatched rows. The two JSON summaries
carry no ride keys and are copied unchanged.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import polars as pl

from gcclean.build.substrate_power import densify_and_crop
from gcclean.common import deposit_table, halt
from gcclean.validation.hmm_review import config as hmm_config

HERE = Path(__file__).resolve().parent
HMM_INPUTS = HERE.parent / "validation" / "hmm_review" / "inputs"
KEY = ["athlete_id", "year", "ride_idx"]
APRIL_MANIFESTS = {
    "april_annotation_manifest.parquet":
        "ae265eb9ea4faf52cb85b639ece7d795bbf1c623cee52e50ba3f07e8682f1bb7",
    "april_eval_500_manifest.parquet":
        "aab6a2238302d99778bf20fd35ab906e846919b81c7e15662a4831461e7a9a06",
    "april_eval_1000_manifest.parquet":
        "9574bd2da09d33826c210d71e7adf421a39f577fc4c9e5204ce1c82f81f8c2ee",
}
WORK_EXACT_REL = 1e-9
WORK_NEAR_REL = 0.05
RIDE_FILES = ("human_annotations", "annotations_raw", "validation_verdicts",
              "random_verdicts", "eval_500", "eval_1000", "work_audit")
JSON_FILES = ("calibration_summary", "corpus_summary")


def _pinned(path: Path, sha: str) -> bytes:
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha:
        halt(f"{path} is not the pinned file")
    return raw


def _read_pinned_parquet(path: Path, sha: str) -> pl.DataFrame:
    import io
    return pl.read_parquet(io.BytesIO(_pinned(path, sha)))


def april_keys() -> pl.DataFrame:
    m = pl.concat([_read_pinned_parquet(HERE / "inputs" / f, s).select(*KEY, "csv_filename")
                   for f, s in APRIL_MANIFESTS.items()]).unique()
    if m.select(KEY).is_duplicated().any() or m.select("athlete_id", "csv_filename").is_duplicated().any():
        halt("the April manifests disagree: one key or one file name maps two ways")
    return m.select(*KEY, pl.col("csv_filename").str.strip_suffix(".csv").alias("activity_id"))


def work_keys(work: pl.DataFrame, substrate: Path, today: pl.DataFrame) -> pl.DataFrame:
    """(key, activity_id, how) for the work-audit rides whose recorded total work today's
    substrate reproduces; how is work_exact or work_within_5pct."""
    rows = []
    for (aid,), g in work.group_by(["athlete_id"], maintain_order=True):
        p = substrate / f"athlete_id={aid}" / "part.parquet"
        if not p.is_file():
            continue
        sub = (pl.read_parquet(p, columns=["year", "ride_idx", "secs", "power"])
               .filter(pl.col("ride_idx").is_in(g["ride_idx"].to_list())))
        for r in g.iter_rows(named=True):
            s = sub.filter((pl.col("year") == r["year"]) & (pl.col("ride_idx") == r["ride_idx"]))
            if s.height == 0 or r["total_work_j"] is None:
                continue
            s = s.sort("secs")
            dr = densify_and_crop(s["secs"].to_numpy(), s["power"].to_numpy())
            if dr is None or dr.p_crop.size == 0:
                continue
            now = float(np.nansum(dr.p_crop))
            rel = abs(now - r["total_work_j"]) / max(abs(r["total_work_j"]), 1.0)
            how = ("work_exact" if rel <= WORK_EXACT_REL
                   else "work_within_5pct" if rel <= WORK_NEAR_REL else None)
            if how:
                rows.append({"athlete_id": aid, "year": r["year"], "ride_idx": r["ride_idx"],
                             "how": how})
    k = pl.DataFrame(rows, schema={"athlete_id": pl.String, "year": pl.Int64,
                                   "ride_idx": pl.Int64, "how": pl.String})
    k = k.join(today, on=KEY, how="left")
    if k["activity_id"].null_count():
        halt("a substrate ride has no activity in today's ride -> activity map")
    return k


def run(out: Path) -> None:
    dest = out / "reader_copies" / "hmm_review"
    dest.mkdir(parents=True, exist_ok=False)
    today = pl.read_parquet(out / "build" / "ride_csv_filename_map.parquet").select(
        *KEY, pl.col("csv_filename").str.strip_suffix(".csv").alias("activity_id"))
    deposited = pl.read_parquet(deposit_table(out / "data", "activities"),
                                columns=["athlete_id", "activity_id"]).with_columns(
        pl.lit(True).alias("in_deposit"))

    files = {name: _read_pinned_parquet(HMM_INPUTS / hmm_config.INPUT_FILES[name],
                                        hmm_config.PINNED_INPUT_SHA256[name])
             for name in RIDE_FILES}

    april = april_keys()
    clash = april.join(today, on=KEY, how="inner").filter(
        pl.col("activity_id") != pl.col("activity_id_right"))
    if clash.height:
        halt(f"{clash.height} April manifest keys pair with another file today")
    work = work_keys(files["work_audit"], out / "build" / "gcworking", today)
    # Precedence: the April manifest, then exact work, then work within 5 %.
    verified = pl.concat([
        april.with_columns(pl.lit("april_manifest").alias("how")),
        work.filter(pl.col("how") == "work_exact").select(*KEY, "activity_id", "how"),
        work.filter(pl.col("how") == "work_within_5pct").select(*KEY, "activity_id", "how"),
    ]).unique(subset=KEY, keep="first", maintain_order=True)

    counts = {}
    for name, df in files.items():
        cols = [c for c in df.columns if c not in KEY]
        x = (df.join(verified, on=KEY, how="left", maintain_order="left")
             .join(today.select(*KEY, pl.lit(True).alias("_today")), on=KEY, how="left",
                   maintain_order="left"))
        x = x.with_columns(
            pl.when(pl.col("how").is_not_null()).then(pl.lit("matched_") + pl.col("how"))
            .when(pl.col("_today").is_not_null()).then(pl.lit("unmatched_no_identity_check"))
            .otherwise(pl.lit("unmatched_not_in_current_build"))
            .alias("match_status"))
        x = (x.join(deposited, on=["athlete_id", "activity_id"], how="left", maintain_order="left")
             .with_columns(pl.col("in_deposit").fill_null(False)))
        out_df = x.select("athlete_id", "activity_id", "year", *cols, "match_status", "in_deposit")
        if out_df.height != df.height:
            halt(f"{name}: the copy changed the row count")
        fname = hmm_config.INPUT_FILES[name]
        out_df.write_parquet(dest / fname)
        counts[fname] = {k: int(v) for k, v in
                         out_df["match_status"].value_counts().sort("match_status").iter_rows()}
        counts[fname]["rows"] = df.height
        counts[fname]["in_deposit"] = int(out_df["in_deposit"].sum())
    for name in JSON_FILES:
        src = HMM_INPUTS / hmm_config.INPUT_FILES[name]
        _pinned(src, hmm_config.PINNED_INPUT_SHA256[name])
        shutil.copyfile(src, dest / hmm_config.INPUT_FILES[name])
    (dest / "match_counts.json").write_text(json.dumps(counts, indent=1) + "\n", "utf-8")
    (dest / "README.md").write_text(readme(counts), "utf-8")
    for f, c in counts.items():
        print(f"reader copies {f}: {c}", flush=True)


def readme(counts: dict) -> str:
    lines = [
        "# HMM review hand-marked files, keyed on activity_id",
        "",
        "Copies of the nine hand-marked files the HMM review analysis reads (the originals ship",
        "unchanged in `gcclean/validation/hmm_review/inputs`). The originals identify rides by",
        "`(athlete_id, year, ride_idx)` in the build the sample was drawn from (April 2026).",
        "These copies replace `ride_idx`",
        "with `activity_id`, the deposit's ride key (the CSV file name without `.csv`), wherever the",
        "ride's identity is established, and add two columns:",
        "",
        "- `match_status`: how the ride was identified, or why it was not.",
        "  - `matched_april_manifest`: the sample manifest (April 2026) records the ride's CSV",
        "    file name.",
        "  - `matched_work_exact`: the ride's recorded total work is reproduced to a relative 1e-9",
        "    from this build's 1 Hz substrate by the same densify-and-crop path.",
        "  - `matched_work_within_5pct`: reproduced within 5 %. This build's spike filter removes",
        "    power the sample's build kept, so these are a small loss of work on the same ride.",
        "    Keep `matched_april_manifest` and `matched_work_exact` for exact identity.",
        "  - `unmatched_no_identity_check`: the key exists in this build, but nothing in these",
        "    files identifies the ride by content. `activity_id` is null.",
        "  - `unmatched_not_in_current_build`: this build has no ride with this key (an",
        "    unpaired or excluded ride). `activity_id` is null.",
        "- `in_deposit`: the activity is in the deposit's `activities` table.",
        "",
        "An identity established in one file holds in all of them (one build). "
        "`hmm_calibration_summary.json` and `step_20g_summary.json` carry no ride keys and are "
        "copied unchanged. The validation and random review samples record neither a file name "
        "nor any per-ride measurement, so their rides are identified only where another file "
        "identifies the same ride; the rest are `unmatched_no_identity_check`.",
        "",
        "| file | rows | status | count | in deposit |",
        "|---|---|---|---|---|",
    ]
    for f, c in counts.items():
        statuses = [k for k in c if k not in ("rows", "in_deposit")]
        for i, k in enumerate(statuses):
            lines.append(f"| {f if i == 0 else ''} | {c['rows'] if i == 0 else ''} | {k} | {c[k]} | "
                         f"{c['in_deposit'] if i == 0 else ''} |")
    return "\n".join(lines) + "\n"
