"""Post-clean audit, read-only: per surviving athlete-year, its rides and how many each exclusion
removed (scope, quality before and after the substrate, salvage), and a summary with the ledger
breakdown and three checks: the cut log and the athlete-year table agree, every ledger flag is a
known one, and no excluded ride belongs to an athlete-year outside the table."""

from __future__ import annotations

import polars as pl
from gcclean.build.substrate import DISPOSITION_TO_FLAG
from gcclean.build.noncycling import NON_CYCLING_FLAG


PHASE1_FLAGS = {
    "duration_too_short",
    "mmp_empty",
    "timestamp_span_over_cap",
    "mmp_suspect_spike",
    "mmp_suspect_shape",
    "mmp_suspect_virtual",
    "mmp_suspect_spike_iso",
    "mmp_suspect_flattop",
    "mmp_suspect_cluster",
    "duplicate_ride_nonprimary",
    "duplicate_ride_nonprimary_curve",
    "duplicate_ride_nonprimary_curve_within",
    "duplicate_ride_nonprimary_timestamp",
}
SCOPE_FLAGS = {NON_CYCLING_FLAG}
PHASE2_FLAGS = set(DISPOSITION_TO_FLAG.values()) | {
    "mmp_fingerprint_mismatch",
    "ceiling_artifact",
    "high_volatility_driver",
    "mmp_suspect_spike_ratio",
    "ay_recut_post_hmm",
    "ay_recut_post_spike_ratio",
    "hmm_below_total_floor",
    "hmm_no_live_run",
    "mean_floor_gate",
    "mmp_suspect_spike_iso_recheck",
    "mmp_suspect_flattop_recheck",
    "mmp_suspect_cluster_recheck",
}
SALVAGE_FLAGS = {"ceiling_artifact", "high_volatility_driver"}
ALL_FLAGS = sorted(SCOPE_FLAGS | PHASE1_FLAGS | PHASE2_FLAGS)


def build_per_ay_report(surviving_ay, excluded, metrics):
    ay_metrics = metrics.join(surviving_ay, on=["athlete_id", "year"], how="inner")
    n_json = ay_metrics.group_by(["athlete_id", "year"]).agg(pl.len().alias("n_json_rides"))
    ay_excl = excluded.join(surviving_ay, on=["athlete_id", "year"], how="inner")
    report = n_json
    for flag in ALL_FLAGS:
        counts = (
            ay_excl.filter(pl.col("flag") == flag)
            .group_by(["athlete_id", "year"])
            .agg(pl.col("ride_idx").n_unique().alias(f"n_{flag}"))
        )
        report = report.join(counts, on=["athlete_id", "year"], how="left")
    fill_cols = [f"n_{flag}" for flag in ALL_FLAGS]
    report = report.with_columns([pl.col(c).fill_null(0).cast(pl.Int64) for c in fill_cols])
    scope_cut = sum((pl.col(f"n_{f}") for f in sorted(SCOPE_FLAGS)))
    phase1_cut = sum((pl.col(f"n_{f}") for f in sorted(PHASE1_FLAGS)))
    phase2_cut = sum((pl.col(f"n_{f}") for f in sorted(PHASE2_FLAGS)))
    salvage_cut = sum((pl.col(f"n_{f}") for f in sorted(SALVAGE_FLAGS)))
    report = (
        report.with_columns(
            [
                scope_cut.alias("n_scope_excluded"),
                phase1_cut.alias("n_phase1_excluded"),
                phase2_cut.alias("n_phase2_excluded"),
                salvage_cut.alias("n_salvage_excluded"),
            ]
        )
        .with_columns(
            (
                pl.col("n_json_rides") - pl.col("n_scope_excluded") - pl.col("n_phase1_excluded")
            ).alias("n_phase1_survivors")
        )
        .with_columns(
            (pl.col("n_phase1_survivors") - pl.col("n_phase2_excluded")).alias("n_phase2_survivors")
        )
        .with_columns(
            [
                pl.when(pl.col("n_phase1_survivors") > 0)
                .then(pl.col("n_phase2_excluded") / pl.col("n_phase1_survivors"))
                .otherwise(None)
                .alias("phase2_ride_cut_fraction"),
                pl.when(pl.col("n_phase1_survivors") > 0)
                .then(pl.col("n_salvage_excluded") / pl.col("n_phase1_survivors"))
                .otherwise(None)
                .alias("salvage_ride_cut_fraction"),
            ]
        )
    )
    ordered = [
        "athlete_id",
        "year",
        "n_json_rides",
        "n_scope_excluded",
        "n_phase1_excluded",
        "n_phase1_survivors",
        "n_phase2_excluded",
        "n_phase2_survivors",
        "n_salvage_excluded",
        "phase2_ride_cut_fraction",
        "salvage_ride_cut_fraction",
    ] + fill_cols
    return report.select(ordered)


def describe_distribution(col, label):
    lines = [f"### {label}"]
    if len(col) == 0 or col.is_null().all():
        lines.append("  (no data)")
        return lines
    lines.append("  | q | value |")
    lines.append("  |---|-------|")
    for q in [0.0, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0]:
        v = col.quantile(q)
        lines.append(f"  | q{int(q * 100):02d} | {(f'{v:.4f}' if v is not None else 'null')} |")
    lines.append("")
    lines.append("  | threshold | AYs with fraction > threshold |")
    lines.append("  |-----------|------------------------------|")
    for t in [0.05, 0.1, 0.2, 0.3]:
        lines.append(f"  | > {int(t * 100)}% | {(col > t).sum()} |")
    return lines


def run_integrity_checks(ay_tk, excluded, cut_log_keys):
    lines = []
    all_ay = ay_tk.select(["athlete_id", "year"]).unique()
    dangling = excluded.join(all_ay, on=["athlete_id", "year"], how="anti")
    lines.append(f"- Dangling ledger rows (AY not in tracking key): {dangling.height}")
    cut_ay = ay_tk.filter(pl.col("status") == "cut").select(["athlete_id", "year"]).unique()
    cut_not_logged = cut_ay.join(cut_log_keys, on=["athlete_id", "year"], how="anti")
    logged_not_cut = cut_log_keys.join(cut_ay, on=["athlete_id", "year"], how="anti")
    lines.append(f"- cut_log.json AY events: {cut_log_keys.height}")
    lines.append(f"- Cut AYs with no cut_log entry: {cut_not_logged.height}")
    lines.append(f"- cut_log AYs not cut in tier: {logged_not_cut.height}")
    if cut_not_logged.height or logged_not_cut.height:
        raise SystemExit(
            f"\n[step_16] HALT: cut_log.json and the tier disagree: {cut_not_logged.height} cut AY(s) with no cut_log entry (e.g. {cut_not_logged.head(3).to_dicts()}), {logged_not_cut.height} logged AY(s) not cut (e.g. {logged_not_cut.head(3).to_dicts()})."
        )
    unknown = excluded.filter(~pl.col("flag").is_in(ALL_FLAGS))
    lines.append(f"- Ledger rows with unknown flag: {unknown.height}")
    if unknown.height > 0:
        bad = unknown.group_by("flag").agg(pl.len().alias("n")).sort("n", descending=True)
        for r in bad.iter_rows(named=True):
            lines.append(f"    - {r['flag']}: {r['n']}")
        raise SystemExit(
            f"\n[step_16] HALT: {unknown.height} ledger row(s) carry a flag not in ALL_FLAGS: {sorted(bad['flag'].to_list())}. Add each to SCOPE_FLAGS / PHASE1_FLAGS / PHASE2_FLAGS (SALVAGE_FLAGS if salvage) so the attrition table is complete."
        )
    if dangling.height > 0:
        raise SystemExit(
            f"\n[step_16] HALT: {dangling.height} dangling ledger row(s) -- an excluded ride whose AY is absent from the tracking key; e.g. {dangling.select(['athlete_id', 'year', 'ride_idx']).head(5).to_dicts()}"
        )
    return lines


def build_summary(ay_tk, excluded, report, cut_log_keys):
    n_surviving = ay_tk.filter(pl.col("status") == "surviving").height
    n_cut = ay_tk.filter(pl.col("status") == "cut").height
    flag_counts = excluded.group_by("flag").agg(pl.len().alias("n")).sort("n", descending=True)
    step_counts = (
        excluded.group_by("excluded_at").agg(pl.len().alias("n")).sort("n", descending=True)
    )
    lines = [
        "# Post-clean integrity report",
        "",
        f"- Athletes in corpus: {ay_tk['athlete_id'].n_unique()}",
        f"- Total AYs ever observed: {ay_tk.height}",
        f"- Surviving AYs: {n_surviving}",
        f"- Cut AYs: {n_cut}",
        f"- Ledger total rows: {excluded.height}",
        "",
        "## Ledger flag breakdown",
        "",
        "| flag | n |",
        "|------|---|",
    ]
    for r in flag_counts.iter_rows(named=True):
        lines.append(f"| {r['flag']} | {r['n']} |")
    lines += ["", "## Ledger step breakdown", "", "| excluded_at | n |", "|-------------|---|"]
    for r in step_counts.iter_rows(named=True):
        lines.append(f"| {r['excluded_at']} | {r['n']} |")
    lines += ["", "## Ride cut fraction distributions (surviving AYs)", ""]
    lines += describe_distribution(
        report["phase2_ride_cut_fraction"],
        "phase2_ride_cut_fraction (all Phase-2 exclusions / Phase-1 survivors)",
    )
    lines.append("")
    lines += describe_distribution(
        report["salvage_ride_cut_fraction"],
        "salvage_ride_cut_fraction (ceiling_artifact + high_volatility_driver / Phase-1 survivors)",
    )
    lines += ["", "## Integrity checks", ""]
    lines += run_integrity_checks(ay_tk, excluded, cut_log_keys)
    return "\n".join(lines) + "\n"


CUT_LOG_FRAGMENTS = ["03d", "03b", "04", "05", "10b", "06", "08", "09", "13", "14", "15", "15b"]


def post_clean_audit(out, ay_tk, ledger):
    """The merged cut log (cut_log.json, every cut step's fragment in cascade order) and step 16:
    post_clean_audit_report and post_clean_integrity_report.md, both written only after the
    summary's checks pass."""
    import json

    merged = []
    for name in CUT_LOG_FRAGMENTS:
        merged.extend(json.loads((out / "cut_log" / f"{name}.json").read_text(encoding="utf-8")))
    (out / "cut_log.json").write_text(json.dumps(merged, indent=2), encoding="utf-8")
    metrics = pl.read_parquet(out / "ride_json_metrics.parquet").select(
        ["athlete_id", "year", "ride_idx"]
    )
    cut_log_keys = pl.DataFrame(
        [
            {"athlete_id": r["athlete_id"], "year": int(r["year"])}
            for r in merged
            if isinstance(r, dict) and "athlete_id" in r
        ],
        schema={"athlete_id": pl.Utf8, "year": pl.Int64},
    ).unique()
    surviving = ay_tk.filter(pl.col("status") == "surviving").select(["athlete_id", "year"])
    # Rows follow group_by order; sorted for a fixed order.
    report = build_per_ay_report(surviving, ledger, metrics).sort(["athlete_id", "year"])
    summary = build_summary(ay_tk, ledger, report, cut_log_keys)
    report.write_parquet(out / "post_clean_audit_report.parquet")
    (out / "post_clean_integrity_report.md").write_text(summary, encoding="utf-8")
    print(
        f"step 16: cut log of {len(merged)} events; {surviving.height} surviving athlete-years; "
        f"{ledger.height} excluded rides"
    )


def final_integrity_check(out, ay_tk, ledger):
    """The step 16 checks again on the final state after 20f and the final recheck (tk_ay/12,
    excl/07), with the 20f and 20f2 cut-log fragments included. Writes nothing; build_summary stops the build on a failed check."""
    import json

    merged = []
    for name in [*CUT_LOG_FRAGMENTS, "20f", "20f2"]:
        merged.extend(json.loads((out / "cut_log" / f"{name}.json").read_text(encoding="utf-8")))
    metrics = pl.read_parquet(out / "ride_json_metrics.parquet").select(
        ["athlete_id", "year", "ride_idx"]
    )
    cut_log_keys = pl.DataFrame(
        [
            {"athlete_id": r["athlete_id"], "year": int(r["year"])}
            for r in merged
            if isinstance(r, dict) and "athlete_id" in r
        ],
        schema={"athlete_id": pl.Utf8, "year": pl.Int64},
    ).unique()
    surviving = ay_tk.filter(pl.col("status") == "surviving").select(["athlete_id", "year"])
    report = build_per_ay_report(surviving, ledger, metrics).sort(["athlete_id", "year"])
    build_summary(ay_tk, ledger, report, cut_log_keys)
    print(f"step 20f: final integrity checks pass on {surviving.height} athlete-years")
