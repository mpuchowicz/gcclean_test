"""Steps 03d and 03b: the first two ride exclusions, non-cycling labels and duplicates. Each
writes its rows to the excluded-rides ledger (excl/), a manifest, and its counts to the cut
log."""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl

from gcclean.build import dedup, noncycling as nc
from gcclean.build.config import (
    CYCLING_LABELS_REVIEWED,
    LABEL_REVIEW_MIN_RIDES,
    NON_CYCLING_LABELS,
)
from gcclean.common import halt

KEY = ["athlete_id", "year", "ride_idx"]


def _write_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), "utf-8")


def cut_noncycling(out: Path) -> pl.DataFrame:
    """Step 03d. Returns the ledger (the non-cycling rides)."""
    full = pl.read_parquet(out / "ride_json_metrics.parquet").select(
        nc.RIDE_KEY + ["sport_type", "gc_data_flags", "has_json_mmp"]
    )
    rides = full.select(nc.RIDE_KEY + ["sport_type"])
    tally = nc.label_tally(rides, NON_CYCLING_LABELS, CYCLING_LABELS_REVIEWED)
    gate = nc.unreviewed_labels(tally, LABEL_REVIEW_MIN_RIDES)
    if gate.height:
        listing = ", ".join(f"{r['label']!r} ({r['n_rides']})" for r in gate.iter_rows(named=True))
        halt(
            f"{gate.height} sport label(s) with >= {LABEL_REVIEW_MIN_RIDES} rides are on neither "
            f"NON_CYCLING_LABELS nor CYCLING_LABELS_REVIEWED: {listing}"
        )
    flagged = nc.identify_noncycling(rides, NON_CYCLING_LABELS)
    status_rides = {
        s: int(n)
        for s, n in tally.group_by("review_status").agg(pl.col("n_rides").sum()).iter_rows()
    }
    (out / "excl").mkdir(exist_ok=True)
    flagged.write_parquet(out / "excl" / "01_noncycling.parquet")
    flagged.select(nc.RIDE_KEY).join(rides, on=nc.RIDE_KEY, how="left").write_parquet(
        out / "manifest_cut_noncycling.parquet"
    )
    tally.write_parquet(out / "sport_type_label_tally.parquet")
    by_label = {
        str(r["label"]): int(r["n_rides"])
        for r in tally.filter(pl.col("cut")).iter_rows(named=True)
    }
    _write_json(
        [
            {
                "cut_noncycling": {
                    "rides_dropped": int(flagged.height),
                    "athletes_affected": int(flagged["athlete_id"].n_unique()),
                    "rides_dropped_by_label": by_label,
                    "n_blank_sport": int((rides["sport_type"] == "").sum()),
                    "n_blank_or_whitespace_sport": status_rides.get(nc.STATUS_BLANK, 0),
                    "n_null_sport": int(rides["sport_type"].null_count()),
                    "n_unreviewed_labels": int(
                        tally.filter(pl.col("review_status") == nc.STATUS_UNREVIEWED).height
                    ),
                    "n_unreviewed_rides": status_rides.get(nc.STATUS_UNREVIEWED, 0),
                    "label_review_min_rides": LABEL_REVIEW_MIN_RIDES,
                    "reviewed_keep_disclosure": nc.keep_label_disclosure(full),
                    "r_flag_removed_runs": nc.r_flag_rate(
                        full.join(flagged.select(nc.RIDE_KEY), on=nc.RIDE_KEY, how="semi")
                    ),
                }
            }
        ],
        out / "cut_log" / "03d.json",
    )
    print(f"step 03d: {flagged.height} non-cycling rides excluded")
    return flagged


CURVE_SUMMARY_BATCH_ROWS = 20_000


def curve_summaries(mmp_path: Path) -> pl.DataFrame:
    """Per ride of ride_json_power_mmp, a summary of its power curve, read in batches so the full
    curves (about 1.2 billion values) are never held at once: _n (length; null when the curve is
    null), _max and _min, _smax (max rounded to 4 places) and _sum (sum rounded to 2), _head (the
    first dedup.FINGERPRINT_MMP_HEAD_N values) and _ch (dedup.curve_hash of the full curve, where
    the curve is eligible for curve fingerprints: at least CURVE_FP_MIN_LEN values, not flat)."""
    import pyarrow.parquet as pq

    parts = []
    for batch in pq.ParquetFile(mmp_path).iter_batches(
        batch_size=CURVE_SUMMARY_BATCH_ROWS, columns=KEY + ["power_mmp_w"]
    ):
        g = pl.from_arrow(batch)
        c = pl.col("power_mmp_w")
        g = g.with_columns(
            c.list.len().alias("_n"),
            c.list.max().alias("_max"),
            c.list.min().alias("_min"),
            c.list.max().round(4).alias("_smax"),
            c.list.sum().round(2).alias("_sum"),
            c.list.head(dedup.FINGERPRINT_MMP_HEAD_N).alias("_head"),
        )
        elig = (
            (g["_n"].is_not_null() & (g["_n"] >= dedup.CURVE_FP_MIN_LEN) & (g["_max"] != g["_min"]))
            .fill_null(False)
            .to_list()
        )
        curves = g["power_mmp_w"].to_list()
        g = g.drop("power_mmp_w").with_columns(
            pl.Series(
                "_ch",
                [dedup.curve_hash(v) if e else None for v, e in zip(curves, elig)],
                dtype=pl.Utf8,
            )
        )
        del curves
        parts.append(g)
    return pl.concat(parts, how="vertical")


def _label_conflicts(
    metrics_path: Path, summaries: pl.DataFrame, prior: pl.DataFrame, kept: pl.DataFrame
) -> tuple[pl.DataFrame, int]:
    """Kept rides whose full power curve also appears on a ride excluded as non-cycling: the
    same recording filed under two labels. Recorded for disclosure; nothing is excluded."""
    eligible = pl.col("_ch").is_not_null()

    def curves(keys: pl.DataFrame) -> pl.DataFrame:
        return summaries.join(keys.select(KEY), on=KEY, how="semi").filter(eligible)

    def hashed(d: pl.DataFrame) -> pl.DataFrame:
        return d.select(KEY + [pl.col("_ch").alias("curve")])

    ncv = curves(prior.filter(pl.col("flag") == nc.NON_CYCLING_FLAG))
    n_nc_eligible = ncv.height
    nc_sig = ncv.select(["_n", "_smax", "_sum"]).unique()
    nc_h = hashed(ncv)
    del ncv
    cand = curves(kept).join(nc_sig, on=["_n", "_smax", "_sum"], how="semi")
    cyc_h = hashed(cand)
    labels = pl.scan_parquet(metrics_path).select(KEY + ["sport_type"])
    out = cyc_h.join(nc_h, on="curve", how="inner", suffix="_noncycling")
    lab = labels.join(
        pl.concat(
            [
                out.select(KEY),
                out.select([pl.col(f"{k}_noncycling").alias(k) for k in KEY]),
            ]
        ).lazy(),
        on=KEY,
        how="semi",
    ).collect()
    return (
        out.join(lab.rename({"sport_type": "sport_type_kept"}), on=KEY, how="left")
        .join(
            lab.rename(
                {k: f"{k}_noncycling" for k in KEY} | {"sport_type": "sport_type_noncycling"}
            ),
            on=[f"{k}_noncycling" for k in KEY],
            how="left",
        )
        .sort(KEY),
        n_nc_eligible,
    )


def cut_duplicates(out: Path, prior: pl.DataFrame) -> pl.DataFrame:
    """Step 03b. Returns the ledger with the duplicate rows added."""
    metrics_path = out / "ride_json_metrics.parquet"
    mmp_path = out / "ride_json_power_mmp.parquet"
    # Memory: the full curves (about 1.2 billion values) would take over 16 GB here; the rides
    # carry a per-ride curve summary instead (curve_summaries), read in batches.
    summaries = curve_summaries(mmp_path)
    live = pl.read_parquet(
        metrics_path, columns=["athlete_id", "year", "ride_idx", "date", "sport_type", "workout_time_s"]
    ).join(prior.select(KEY), on=KEY, how="anti", maintain_order="left")
    rides = live.join(
        summaries.select(KEY + ["_n", "_max", "_min", "_head", "_ch"]),
        on=KEY,
        how="inner",
        maintain_order="left",
    )
    del live
    r = dedup.apply_dedup(rides, prior)
    # Clusters are visited in arbitrary order, so the ledger and manifest are sorted for a
    # fixed order.
    ledger = r.excluded_rides.sort(KEY)
    if ledger.select(KEY).is_duplicated().any():
        halt("the duplicate pass excluded a ride that was already excluded")
    ledger.write_parquet(out / "excl" / "01b_dupes.parquet")
    r.manifest.sort(["athlete_id", "year", "ride_idx"]).write_parquet(
        out / "manifest_cut_duplicates.parquet"
    )
    kept = rides.select(KEY).join(
        r.excluded_rides.filter(pl.col("excluded_at") == dedup.STEP_LABEL).select(KEY),
        on=KEY,
        how="anti",
    )
    del rides
    conflicts, n_nc_eligible = _label_conflicts(metrics_path, summaries, prior, kept)
    del summaries
    conflicts.write_parquet(out / "label_conflict_duplicates.parquet")
    by_label = (
        conflicts.select(nc.normalize_sport_label(pl.col("sport_type_noncycling")).alias("l"))
        .group_by("l")
        .len()
        .sort(["len", "l"], descending=[True, False])
    )
    _write_json(
        [
            {
                "cut_duplicates": {
                    "duplicated_fingerprints": int(r.duplicated_fingerprints),
                    "rides_dropped": int(r.rides_dropped),
                    "primaries_kept_n_gcods": int(r.primaries_kept_n_gcods),
                    "nonprimary_n_gcods_with_any_drop": int(r.nonprimary_n_gcods_with_any_drop),
                    "curve_clusters": int(r.curve_clusters),
                    "curve_rides_dropped": int(r.curve_rides_dropped),
                    "curve_nonprimary_n_gcods": int(r.curve_nonprimary_n_gcods),
                    "timestamp_clusters": int(r.timestamp_clusters),
                    "timestamp_rides_dropped": int(r.timestamp_rides_dropped),
                    "timestamp_n_gcods": int(r.timestamp_n_gcods),
                    "curve_within_clusters": int(r.curve_within_clusters),
                    "curve_within_rides_dropped": int(r.curve_within_rides_dropped),
                    "curve_within_n_gcods": int(r.curve_within_n_gcods),
                }
            },
            {
                "label_conflict_duplicates": {
                    "record": "label_conflict_duplicates.parquet",
                    "eligibility": f"full power curves of >= {dedup.CURVE_FP_MIN_LEN} points that are "
                    f"not constant, on both sides (dedup pass-2 rule); shorter or flat "
                    f"curves are never compared",
                    "n_noncycling_ledger_rows": int(
                        prior.filter(pl.col("flag") == nc.NON_CYCLING_FLAG).height
                    ),
                    "n_noncycling_curves_eligible": int(n_nc_eligible),
                    "n_rows": int(conflicts.height),
                    "n_kept_rides": int(conflicts.select(KEY).unique().height),
                    "n_within_athlete": int(
                        conflicts.filter(
                            pl.col("athlete_id") == pl.col("athlete_id_noncycling")
                        ).height
                    ),
                    "rows_by_noncycling_label": {str(l): int(n) for l, n in by_label.iter_rows()},
                }
            },
        ],
        out / "cut_log" / "03b.json",
    )
    print(f"step 03b: {r.rides_dropped} duplicate rides excluded")
    return ledger


def pair_rides(gcod: Path, out: Path, ledger: pl.DataFrame) -> dict:
    """Step 03c. Non-cycling rides take part in pairing (they can claim a CSV), then leave the
    outputs. Writes ride_csv_filename_map, ride_unpaired and pairing_unconfirmed."""
    from gcclean.build import pairing
    from gcclean.build.config import SCREENING_DURATIONS_S

    metrics_path = out / "ride_json_metrics.parquet"
    mmp_path = out / "ride_json_power_mmp.parquet"
    if ledger["flag"].null_count():
        halt("the excluded-rides ledger has rows with a null flag")
    noncyc = ledger.filter(pl.col("flag") == nc.NON_CYCLING_FLAG).select(KEY)
    other = ledger.filter(pl.col("flag") != nc.NON_CYCLING_FLAG).select(KEY)
    rides = pl.read_parquet(metrics_path).select(KEY + ["date"]).join(other, on=KEY, how="anti")
    n_noncyc_claim = rides.join(noncyc, on=KEY, how="semi").height
    paired, unpaired, stats = pairing.pair_all_athletes(rides, gcod)
    claim_keys = pairing.contested_claims(paired).select(KEY).unique()
    metrics_c = (
        pl.scan_parquet(metrics_path)
        .select(KEY + ["workout_time_s"])
        .join(claim_keys.lazy(), on=KEY, how="semi")
        .collect()
    )
    wt_map = {
        (r["athlete_id"], r["year"], r["ride_idx"]): r["workout_time_s"]
        for r in metrics_c.iter_rows(named=True)
    }
    raw_mmp = (
        pl.scan_parquet(mmp_path)
        .select(KEY + ["power_mmp_w", "power_mmp_durations_s"])
        .join(claim_keys.lazy(), on=KEY, how="semi")
        .collect()
    )
    gc_mmp_map = pairing.gc_mmp_9_map(metrics_c, raw_mmp, SCREENING_DURATIONS_S)
    paired, cut, unconfirmed = pairing.resolve_collisions(
        paired, wt_map, gc_mmp_map, gcod, SCREENING_DURATIONS_S
    )
    if cut.height:
        unpaired = pl.concat([unpaired, cut], how="vertical")
    pairing.check_pairing_uniqueness(paired)
    frames = {"map": paired, "unpaired": unpaired, "unconfirmed": unconfirmed}
    dropped = pl.concat(
        [frames[k].select(KEY).join(noncyc, on=KEY, how="semi") for k in ("map", "unpaired")]
    ).unique()
    if dropped.height != n_noncyc_claim:
        halt(
            f"{n_noncyc_claim} non-cycling rides took part in pairing but {dropped.height} "
            f"left the outputs"
        )
    # Rows are sorted by ride for a fixed order.
    frames = {k: v.join(noncyc, on=KEY, how="anti").sort(KEY) for k, v in frames.items()}
    frames["map"].write_parquet(out / "ride_csv_filename_map.parquet")
    frames["unpaired"].write_parquet(out / "ride_unpaired.parquet")
    frames["unconfirmed"].write_parquet(out / "pairing_unconfirmed.parquet")
    print(
        f"step 03c: paired {frames['map'].height}, unpaired {frames['unpaired'].height} "
        f"({stats['n_unparseable_csv_names']} CSV names and {stats['n_date_unparseable']} "
        f"JSON dates unreadable)"
    )
    return frames
