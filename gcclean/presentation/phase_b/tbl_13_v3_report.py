"""tbl_13_v3_report.py -- the V3 validation report (v3_validation_report.md).

Reports step 13's deposits and makes no number: every value comes from
v3_param_range_check, v3_published_reference_values or v3_report_values and is only
selected, filtered and formatted here. The FPC interpretation sentences are presentation
prose; each P&S row's source status comes from verified_against in
v3_published_reference_values.

`present(frames, out_dir)` reads through TableRun (gcclean.presentation.table_io) and writes
v3_validation_report.md into out_dir.

# Failure modes this code guards against (each would otherwise give a plausible-looking wrong value):
# - Caveat prose claiming a verification status the rows do not carry.
#   Handling: the unverified sources are listed from verified_against; no prose says a
#   value was read from its source.
# - A literature number typed into the prose.
#   Handling: the P&S training partition size comes from the deposit's n column; other
#   source numbers appear only in the deposited rows and their notes.
# - Several rows for one FPC component, the last silently kept.
#   Handling: fpc_interpretation_rows RAISES on a repeated component.
"""
from __future__ import annotations

import io
from pathlib import Path

import polars as pl

from gcclean.presentation import table_io
from gcclean.presentation.table_io import TableRun

PROJECT = Path(__file__).resolve().parents[2]
TABLE = "tbl_13"
OUT_NAME = "v3_validation_report.md"
SOURCES = {
    "gcclean_table": "outputs/v3_param_range_check.parquet",
    "published": "outputs/v3_published_reference_values.parquet",
    "values": "outputs/v3_report_values.parquet",
}
DASH = "\u2014"   # the report's placeholder for a value that does not apply

# GCclean side: stage 07's sign-convention reading, enforced by step 07's zero-crossing
# guard. P&S side: the interpretation P&S 2025 report.
GCCLEAN_FPC_INTERPRETATION: dict[str, str] = {
    "FPC1": "raises the whole curve (no interior zero-crossing)",
    "FPC2": "raises sprint-duration power (one zero-crossing)",
    "FPC3": "raises middle-distance power (two zero-crossings)",
    "FPC4": "diagnostic only",
}
PS2025_FPC_INTERPRETATION: dict[str, str] = {
    "FPC1": "gain function",
    "FPC2": "sprint-versus-endurance bias",
    "FPC3": "middle-distance bias",
    "FPC4": "no clear interpretation",
}


def _fmt(x, spec: str = ".0f") -> str:
    return DASH if x is None else format(x, spec)


def fpc_interpretation_rows(published: pl.DataFrame) -> list[tuple[str, str, str, str]]:
    """(component, GCclean interpretation, P&S interpretation, P&S source status) per
    FPC. Status is 'verified' only where the published FPC row carries verified_against."""
    fpc_rows = published.filter(pl.col("construct") == "published_fpca_variance")
    status: dict[str, str] = {}
    for r in fpc_rows.iter_rows(named=True):
        if r["parameter"] in status:
            raise ValueError(f"v3_published_reference_values carries more than one "
                             f"published_fpca_variance row for {r['parameter']}")
        status[r["parameter"]] = "verified" if r["verified_against"] else "UNVERIFIED"
    return [(c, GCCLEAN_FPC_INTERPRETATION[c], PS2025_FPC_INTERPRETATION[c], status[c])
            for c in sorted(GCCLEAN_FPC_INTERPRETATION)]


def cum_var_line(values: pl.DataFrame) -> str:
    r = values.row(0, named=True)
    k = r["k_fpc_model"]
    side = "at or above" if r["at_or_above_common_threshold"] else "below"
    return (f"Cumulative variance at K = {k}: {r['cumulative_pct_at_k']:.2f}% from "
            f"{r['n_curves_fit']} athlete mean curves, {side} the common "
            f"{r['common_threshold_pct']:.0f}% threshold. K is fixed at {k}; this is a "
            f"comparison, not a gate.")


def render(gcclean_table: pl.DataFrame, published: pl.DataFrame,
           values: pl.DataFrame) -> str:
    lines = []
    lines.append("# GCclean Derived-Model Summaries vs Published Literature (V3 tables)")
    lines.append("")
    lines.append(
        "Presents GCclean's per-athlete OmPD parameter distributions (Pmax, "
        "W', CP, A) and its pooled FPCA variance-explained profile (FPC1-4) "
        "alongside published values from multiple independent studies, for "
        "descriptive comparison. This is a reported credibility check, not "
        "a gate -- there is no pass/fail test."
    )
    lines.append("")
    unverified = [f"{r['source_label']} ({r['parameter']})"
                  for r in published.iter_rows(named=True) if not r["verified_against"]]
    lines.append(
        "**Reference-source caveat (OmPD).** Only A is unique to Puchowicz, "
        "Baker & Clarke (2020) *Journal of Sports Sciences* "
        "doi:10.1080/02640414.2020.1735609 -- Pmax, W', and CP each draw on "
        "several independent studies. A value marked Verified: yes below was "
        "checked against the source text named under it. These values were not: "
        + ("; ".join(unverified) if unverified else "none")
        + ". Each one's note says what was and was not reached; an unverified value "
        "is listed for context and is never compared with GCclean."
    )
    lines.append("")
    lines.append(
        "**Construct caveat (Pmax).** Only PBC 2020 (the 4-parameter OmPD) and "
        "Vinetti et al. (2023, a 3-parameter CP model) report a fitted Pmax "
        "(the model's short-duration asymptote); Vinetti's own paper flags this as its "
        "least-precise parameter (its standard error is quoted in the verified "
        "source text under its Pmax row below). The "
        "remaining Pmax-adjacent sources report a different construct -- a "
        "fresh, isolated maximal sprint burst, or raw field maximal-mean-"
        "power (MMP) percentiles -- and are labeled as such below rather "
        "than treated as equivalent. Peak power output from an incremental "
        "ramp test to exhaustion is excluded entirely as a Pmax comparator: "
        "it is measured under fatigue accumulated during the ramp, not a "
        "fresh maximal effort, so it is not a meaningful proxy for Pmax."
    )
    lines.append("")
    fpc_n = sorted({r["n"] for r in published.iter_rows(named=True)
                    if r["construct"] == "published_fpca_variance"})
    lines.append(
        "**Reference-source caveat (FPCA).** Puchowicz & Skiba (2025) "
        "*Int J Sports Physiol Perform* doi:10.1123/ijspp.2024-0548 report "
        "FPC1-4 variance-explained directly (a point percentage, no SD), "
        "fit on a GoldenCheetah OpenData training partition of "
        + (", ".join(str(n) for n in fpc_n) if fpc_n else DASH)
        + " athletes spanning recreational through professional riders. The "
        "Verified column below says which FPC rows were reached in the source text."
    )
    lines.append("")
    lines.append("## Qualitative comparison to Puchowicz & Skiba 2025")
    lines.append("")
    lines.append(
        "**Curve shape: not compared.** P&S 2025 publish their mean function only "
        "as a figure (no per-duration table), so no quantitative or checked "
        "curve-shape comparison was made; this report makes no claim that the two "
        "mean curves share a shape."
    )
    lines.append("")
    rows = fpc_interpretation_rows(published)
    verified = [c for c, _, _, st in rows if st == "verified"]
    lines.append(
        "**FPC interpretation.** GCclean's own sign-convention interpretation "
        "(stage 07, derived from each eigenfunction's zero-crossing shape and "
        "enforced by step 07's crossing-count guard) beside the interpretation "
        "P&S 2025 report. Only the P&S row(s) marked verified were reached in the "
        "source text; a correspondence is stated for "
        + (", ".join(verified) if verified else "no component")
        + " only. UNVERIFIED rows are listed for reference, not as a match."
    )
    lines.append("")
    lines.append("| Component | GCclean interpretation | P&S 2025 interpretation "
                 "| P&S source status |")
    lines.append("|---|---|---|---|")
    for comp, ours, theirs, st in rows:
        lines.append(f"| {comp} | {ours} | {theirs} | {st} |")
    lines.append("")
    lines.append("## GCclean's own distribution")
    lines.append("")
    lines.append("| Parameter | Unit | Value type | n | n fit failed | p1 | p50 | p99 | center "
                 "| n own-param pinned | n any param pinned | n non-identifiable "
                 "| n Pmax > mean-curve 1 s value (structural: t->0 asymptote) |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for row in gcclean_table.iter_rows(named=True):
        lines.append(
            f"| **{row['parameter']}** | {row['unit']} | {row['value_type']} "
            f"| {row['n_gcclean']} | {_fmt(row['n_fit_failed'], 'd')} "
            f"| {_fmt(row['gcclean_p01'])} | {_fmt(row['gcclean_p50'])} "
            f"| {_fmt(row['gcclean_p99'])} | {_fmt(row['gcclean_center'])} "
            f"| {_fmt(row['n_bound_pinned'], 'd')} "
            f"| {_fmt(row['n_any_at_limit'], 'd')} "
            f"| {_fmt(row['n_non_identifiable'], 'd')} "
            f"| {_fmt(row['n_pmax_above_mean_1s'], 'd')} |"
        )
    lines.append("")
    lines.append(cum_var_line(values))
    lines.append("")
    lines.append(
        "FPC1-4 rows are a population-level point estimate (one number "
        "characterizing the whole cohort's fit, not a per-athlete "
        "distribution) -- p1/p99 and the pinned/identifiability/extrapolation "
        "counts are "
        f"not applicable and left blank ({DASH}) rather than backfilled. GCclean's "
        "absolute-unit OmPD values are W/kg parameters fitted to the athlete "
        "mean curve, multiplied by the athlete's mean body mass across seasons "
        "-- derived, not fitted to watts. The athlete mean curve averages the "
        "athlete's seasons, while a published fit is usually to one curve per "
        "athlete; the comparisons below are context, and no OmPD difference is "
        "computed unless a source is verified against its publication."
    )
    lines.append("")
    lines.append("## Published comparison values")
    lines.append("")
    for parameter in gcclean_table["parameter"].to_list():
        sources = published.filter(pl.col("parameter") == parameter)
        if sources.height == 0:
            continue
        lines.append(f"### {parameter}")
        lines.append("")
        lines.append("| Source | Construct | Model | Population | n | Center | Spread "
                     "| Verified | GCclean comparator (n; any pinned; non-identifiable) "
                     "| vs GCclean |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|")
        for row in sources.iter_rows(named=True):
            spread = (f"{_fmt(row['spread_lo'])}-{_fmt(row['spread_hi'])} "
                      f"({row['spread_label']})" if row['spread_lo'] is not None
                      else row['spread_label'])
            if row["pct_diff_from_gcclean_center"] is None:
                vs = "n/a"
            else:
                vs = (f"{row['pct_diff_from_gcclean_center']:+.1f}% "
                      f"(vs GCclean {row['gcclean_comparator_stratum']} "
                      f"{row['gcclean_comparator_statistic']})")
            cmp_txt = (f"{row['gcclean_comparator_stratum']} "
                       f"{row['gcclean_comparator_statistic']} "
                       f"{_fmt(row['gcclean_comparator_value'], '.1f')} "
                       f"(n={_fmt(row['gcclean_comparator_n'], 'd')}; "
                       f"{_fmt(row['gcclean_comparator_n_any_at_limit'], 'd')}; "
                       f"{_fmt(row['gcclean_comparator_n_non_identifiable'], 'd')})")
            lines.append(
                f"| {row['source_label']} | {row['construct']} | {row['model']} "
                f"| {row['population']} | {row['n']} "
                f"| {row['center']:.1f} {row['unit']} ({row['center_statistic']}) "
                f"| {spread} "
                f"| {'yes' if row['verified_against'] else 'no'} "
                f"| {cmp_txt} "
                f"| {vs} |"
            )
            if row["verified_against"]:
                lines.append(f"  - *Verified: {row['verified_against']}*")
            if row["note"]:
                lines.append(f"  - *{row['note']}*")
            if row["pct_diff_null_reason"]:
                lines.append(f"  - *Not compared: {row['pct_diff_null_reason']}*")
        lines.append("")
    lines.append(
        "**vs GCclean** is `100 · (GCclean statistic \u2212 source center) / "
        "source center`, computed only like-for-like: the source must report "
        "a fitted OmPD asymptote (model = ompd; other CP models are different "
        "estimands), its value must be verified against the source text, the "
        "GCclean comparator must rest on at least PERCENTILE_MIN_N_USED fits, "
        "and GCclean's SAME statistic is "
        "used (its mean against a source mean ± SD/SE, its median against a "
        "source median) in the matching sex stratum (pooled when the source "
        "row is not sex-specific). Rows of a different construct or model, FPC "
        "variance fractions (grid-, cohort- and basis-dependent), and "
        "reference values that could not be verified are shown without a "
        "difference (n/a) with the reason beneath. Positive values indicate "
        "GCclean is higher; this is descriptive context, not an agreement "
        "test."
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    run = TableRun(PROJECT, TABLE)
    frames = {name: pl.read_parquet(io.BytesIO(run.read(rel)))
              for name, rel in SOURCES.items()}
    run.write(OUT_NAME, render(**frames))


def present(frames: dict, out_dir: Path) -> None:
    """Write this table from `frames` ("<source>:outputs/<file>" -> DataFrame) into out_dir."""
    with table_io.session(frames, out_dir, Path(__file__).resolve().parent / "contracts",
                          "phase_b"):
        main()

if __name__ == "__main__":
    main()
