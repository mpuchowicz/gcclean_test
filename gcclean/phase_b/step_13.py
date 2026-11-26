"""
Step 13 -- V3 reported credibility check: GCclean's derived-model summaries (OmPD
parameters and FPCA variance explained) beside published literature. "V3" names this
comparison of derived-model summaries with published values; its tables carry the v3_ prefix.

A descriptive comparison, not a gate: nothing here passes or fails. GCclean's
per-athlete OmPD parameter distributions (Pmax, W', CP, A; the absolute-unit columns,
W/kg parameters times mean body mass) and its pooled FPC1-4 variance fractions are set
beside published values from independent studies.

Only A is unique to Puchowicz, Baker & Clarke (2020); Pmax, W' and CP draw on several
studies. PBC 2020's values are digitized from its Figure 4 at about 10% precision. Only
PBC 2020 and Vinetti et al. (2023) report a fitted Pmax; the other Pmax-adjacent rows are a
fresh sprint burst or field MMP percentiles, each labelled with its construct. Puchowicz &
Skiba (2025) publish FPC1-4 variance explained as point percentages; only FPC1's
interpretation was verified against the source text. No curve-shape comparison is made
(the paper publishes its mean curve only as a figure).

Outputs:
    v3_param_range_check: one row per parameter (Pmax, Wprime, CP, A, FPC1-4):
        parameter, unit, value_type, n_gcclean, n_fit_failed, n_bound_pinned, n_any_at_limit,
        n_non_identifiable, n_pmax_above_mean_1s, gcclean_p01/p05/p50/p95/p99,
        gcclean_min, gcclean_max, gcclean_center. value_type is
        "per_athlete_percentile" for the OmPD rows and "population_point_estimate" for
        FPC rows, whose percentile, min/max and per-fit counts are null; n_fit_failed counts
        the athletes whose OmPD fit is not ok or whose value is not finite; n_gcclean on FPC
        rows is the basis curve count. gcclean_center is the p50 (OmPD) or the point
        value (FPC).
    v3_published_reference_values: one row per (parameter, published source), with the
        source's construct, model, sex, n, center, spread, center_statistic and
        verified_against, the like-for-like GCclean comparator (stratum, statistic,
        value, n and the disclosure counts behind it), pct_diff_from_gcclean_center and
        pct_diff_null_reason. A difference is computed only for a verified
        fitted-asymptote OmPD row whose GCclean comparator (same statistic, matching sex
        stratum) rests on >= PERCENTILE_MIN_N_USED fits; otherwise it is null with every
        applicable reason.
    v3_report_values: one row, the numbers the V3 report states about truncation:
        k_fpc_model, cumulative_pct_at_k (100 x cumulative_fraction at K), n_curves_fit,
        common_threshold_pct (100 x common_threshold), at_or_above_common_threshold.

The V3 report (gcclean/presentation/phase_b/tbl_13_v3_report.py) and the overlay figure
(gcclean/presentation/phase_b/fig_13_v3_param_range_overlay.py) are drawn from these deposits.

Inputs (READS): ompd_params (step 09), fpca_variance and fpc_scores (step 07),
athlete_meta (the deposit's athletes table; sex).

# Failure modes this code guards against (each would otherwise give a plausible-looking wrong value):
# - Unlike quantities compared (pooled vs sex-specific, mean vs median, different
#   constructs or models, grid-dependent FPC fractions).
#   Handling: PublishedSource has required center_statistic, sex and model fields;
#   compare_source matches GCclean's statistic and sex stratum and computes a difference
#   only for a verified fitted-asymptote OmPD row; every other row gets a null difference
#   and its reasons. validate_sources RAISES at import on a mis-stated row.
# - Verification by default.
#   Handling: verified_against is required; None means unverified.
# - PBC 2020 centre / spread hand-typed beside the digitized values.
#   Handling: pbc2020_source derives n, centre and spread from the digitized values.
# - Bound-pinned or non-identifiable fits behind the GCclean summary.
#   Handling: n_bound_pinned, n_any_at_limit, n_non_identifiable (and
#   n_pmax_above_mean_1s on Pmax) per row and per comparator; a missing marker column or
#   a null marker on an ok fit RAISES.
# - A population point estimate rendered as a distribution.
#   Handling: value_type marks FPC rows; their percentile columns stay null.
# - Basis curve count disagreeing with the scored athletes.
#   Handling: HALT unless fpca_variance_explained n_curves_fit equals the number of
#   scored athletes.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

from gcclean.phase_b.config import K_FPC_MODEL, PERCENTILE_MIN_N_USED
from gcclean.phase_b.athlete_meta import require_unique_athlete_ids

READS = {
    "ompd_params": [
        "athlete_id", "mean_season_body_mass_kg", "n_seasons",
        "Pmax_wkg", "Pmax_w", "Wprime_jkg", "Wprime_j", "CP_wkg", "CP_w", "A_wkg", "A_w",
        "rmse", "mape_pct", "n_points", "fit_status",
        "Pmax_at_limit", "Wprime_at_limit", "CP_at_limit", "A_at_limit",
        "Pmax_minus_CP_se", "Wprime_se", "CP_se", "A_se",
        "Pmax_minus_CP_rel_se", "Wprime_rel_se", "CP_rel_se", "A_rel_se",
        "jac_cond", "jac_min_rel_sensitivity", "jac_rank_free", "n_free_params",
        "non_identifiable", "non_identifiable_reasons",
        "Pmax_above_mean_1s", "Pmax_excess_over_mean_1s_wkg",
        "n_fit_anchors_with_gap", "max_gap_share_fit"],
    "fpca_variance": ["component_idx", "n_curves_fit", "eigenvalue", "variance_fraction",
                      "cumulative_fraction", "common_threshold",
                      "at_or_above_common_threshold"],
    "fpc_scores": ["athlete_id", "component_idx", "score", "score_status",
                   "monotone_constraint_bound", "solved_at_k", "n_seasons"],
    "athlete_meta": ["athlete_id", "sex", "yob"],
}
OUTPUTS = {
    "v3_param_range_check": "outputs/v3_param_range_check.parquet",
    "v3_published_reference_values": "outputs/v3_published_reference_values.parquet",
    "v3_report_values": "outputs/v3_report_values.parquet",
}


# ---------------------------------------------------------------------------
# PBC 2020 visually-digitized individual values (Figure 4, OmPD column).
# n=9 cyclists. Precision ~10%. Kept as raw per-cyclist values (rather than
# collapsed to mean/SD) because the figure overlay plots them as a rug.
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DigitizedValues:
    parameter:   str
    unit:        str
    gcclean_col: str
    values:      tuple[float, ...]

    @property
    def n(self) -> int:        return len(self.values)
    @property
    def min(self) -> float:    return float(min(self.values))
    @property
    def max(self) -> float:    return float(max(self.values))
    @property
    def median(self) -> float: return float(np.median(self.values))


PUCHOWICZ_2020_PARAM_RANGES: tuple[DigitizedValues, ...] = (
    DigitizedValues(
        "Pmax", "W", "Pmax_w",
        (1300.0, 1230.0, 1180.0, 1130.0, 1080.0, 1050.0, 1010.0, 610.0, 540.0),
    ),
    DigitizedValues(
        "Wprime", "J", "Wprime_j",
        (26000.0, 19000.0, 17500.0, 16000.0, 14000.0, 13000.0, 12500.0,
         10000.0, 8500.0),
    ),
    DigitizedValues(
        "CP", "W", "CP_w",
        (415.0, 380.0, 330.0, 315.0, 295.0, 280.0, 265.0, 245.0, 235.0),
    ),
    DigitizedValues(
        "A", "W", "A_w",
        (75.0, 70.0, 65.0, 55.0, 50.0, 45.0, 40.0, 35.0, 22.0),
    ),
)

GCCLEAN_COL_BY_PARAM: dict[str, str] = {
    ref.parameter: ref.gcclean_col for ref in PUCHOWICZ_2020_PARAM_RANGES
}
UNIT_BY_PARAM: dict[str, str] = {
    ref.parameter: ref.unit for ref in PUCHOWICZ_2020_PARAM_RANGES
}


# ---------------------------------------------------------------------------
# Published comparison sources, one row per (parameter, source). Every
# non-PBC-2020 source names, in verified_against, where its values were checked.
# `spread_label` documents what [spread_lo, spread_hi] actually means, since
# it differs by source (SD vs percentile band vs individual-values range).
#
# Every like-for-like field is REQUIRED (no defaults):
#   center_statistic -- "mean" (+/-SD or +/-SE sources), "median" (percentile
#       bands, or the median of PBC 2020's digitized values), "point" (FPC %).
#   sex -- "male" / "female" / "mixed" / "unspecified", as the source row states
#       it (never inferred). Only male/female rows compare against a GCclean sex
#       stratum; every other row against pooled.
#   model -- the model / method that produced the value. pct_diff is computed
#       only when model == OMPD_MODEL ("ompd"): GCclean's parameters are OmPD
#       fits, and CP / W' / Pmax from a different model (3-parameter
#       hyperbolic, Morton 3-p, 3-min all-out, field test) are different
#       estimands (Mattioni Maturana 2017: CP and W' are model-dependent).
#   verified_against -- OPT-IN verification: an evidence string naming where
#       the value was checked against source text and quoting it; None means
#       UNVERIFIED (pct_diff null, reason stated). Never a default.
# ---------------------------------------------------------------------------

OMPD_MODEL = "ompd"
SOURCE_CONSTRUCTS = ("fitted_asymptote", "fresh_max_sprint", "field_mmp_percentile",
                     "published_fpca_variance")
SOURCE_CENTER_STATISTICS = ("mean", "median", "point")
SOURCE_SEXES = ("male", "female", "mixed", "unspecified")


@dataclass(frozen=True)
class PublishedSource:
    key:              str    # citation key
    label:            str    # short display label
    parameter:        str    # "Pmax" | "Wprime" | "CP" | "A" | "FPC1".."FPC4"
    construct:        str    # one of SOURCE_CONSTRUCTS
    population:       str
    n:                int
    center:           float
    spread_lo:        float | None
    spread_hi:        float | None
    spread_label:     str
    center_statistic: str          # REQUIRED, one of SOURCE_CENTER_STATISTICS
    sex:              str          # REQUIRED, one of SOURCE_SEXES (never inferred)
    model:            str          # REQUIRED; OMPD_MODEL for an OmPD fit
    verified_against: str | None   # REQUIRED; None = unverified (opt-in)
    note:             str = ""


def validate_sources(sources) -> None:
    """RAISE (ValueError) at import if any row lacks / mis-states a required
    like-for-like field."""
    for s in sources:
        tag = f"{s.key} / {s.parameter} ({s.label})"
        if s.construct not in SOURCE_CONSTRUCTS:
            raise ValueError(f"[step_13] {tag}: construct {s.construct!r} not in {SOURCE_CONSTRUCTS}")
        if s.center_statistic not in SOURCE_CENTER_STATISTICS:
            raise ValueError(f"[step_13] {tag}: center_statistic {s.center_statistic!r} "
                             f"not in {SOURCE_CENTER_STATISTICS}")
        if (s.center_statistic == "point") != (s.construct == "published_fpca_variance"):
            raise ValueError(f"[step_13] {tag}: center_statistic 'point' is reserved for "
                             f"(and required by) published_fpca_variance rows")
        if s.sex not in SOURCE_SEXES:
            raise ValueError(f"[step_13] {tag}: sex {s.sex!r} not in {SOURCE_SEXES}")
        if not isinstance(s.model, str) or not s.model.strip():
            raise ValueError(f"[step_13] {tag}: model must be a non-empty string")
        if s.verified_against is not None and (
                not isinstance(s.verified_against, str) or not s.verified_against.strip()):
            raise ValueError(f"[step_13] {tag}: verified_against must be None (unverified) "
                             f"or a non-empty evidence string")


PUCHOWICZ_2020_BY_PARAM: dict[str, DigitizedValues] = {
    ref.parameter: ref for ref in PUCHOWICZ_2020_PARAM_RANGES}
PBC2020_SPREAD_LABEL = ("min-max of 9 individual values (visually digitized, "
                        "~10% precision)")
PBC2020_UNVERIFIED_NOTE = (
    "Values visually digitized from Figure 4 (no parameter table was found in the "
    "paper); the digitization has not been re-checked against the figure, so the "
    "row is unverified.")


def pbc2020_source(parameter: str, note: str = "") -> PublishedSource:
    """PBC 2020 row derived from the digitized values: n, centre (median) and spread (min-max) are computed from
    PUCHOWICZ_2020_PARAM_RANGES, never hand-typed."""
    ref = PUCHOWICZ_2020_BY_PARAM[parameter]
    return PublishedSource(
        "puchowiczDevelopmentFieldValidation2020", "Puchowicz/Baker/Clarke 2020",
        parameter, "fitted_asymptote", "cyclists (case series, TT-validated)", ref.n,
        center=ref.median, spread_lo=ref.min, spread_hi=ref.max,
        spread_label=PBC2020_SPREAD_LABEL,
        center_statistic="median", sex="unspecified", model=OMPD_MODEL,
        verified_against=None,
        note=" ".join(x for x in (note, PBC2020_UNVERIFIED_NOTE) if x),
    )


_VINETTI_EVIDENCE = (
    "Vinetti et al. 2023, doi:10.1519/JSC.0000000000004350, abstract and Table 1 "
    "Mean/SD rows (open-access author manuscript): '3-p yielded CP 357 ± 29 W, "
    "W' 13.3 ± 4.2 kJ, and P0 1,330 ± 251 W with a SEE of 10 ± 5 W, 3.0 ± 1.7 kJ, and "
    "507 ± 528 W'; 9 male professional cyclists; Morton 3-parameter model")
_MATTIONI_EVIDENCE = (
    "Mattioni Maturana et al. 2017, doi:10.1016/j.jsams.2017.11.015, Table 2 "
    "(open-access author manuscript, Kent Academic Repository 64941), CP3-hyp over the "
    "five trials: CP 252 ± 44 W, W' 23.1 ± 7.6 kJ; Methods: 9 men, 4 women")

PUBLISHED_SOURCES: tuple[PublishedSource, ...] = (
    # --- Pmax ---
    pbc2020_source("Pmax"),
    PublishedSource(
        "vinettiModelingPowerDurationRelationship2023", "Vinetti et al. 2023",
        "Pmax", "fitted_asymptote", "elite pro (Giro d'Italia), male", 9,
        center=1330.0, spread_lo=1079.0, spread_hi=1581.0,
        spread_label="+/-1 SD",
        center_statistic="mean", sex="male", model="cp_3param_morton",
        verified_against=_VINETTI_EVIDENCE,
        note="P0 of the Morton 3-parameter model. Source paper flags it as carrying "
             "much higher SEE (507+/-528 W) than its own CP or W' estimates -- the "
             "least-precise parameter in that model.",
    ),
    PublishedSource(
        "weyandSprintPerformancedurationRelationships2006", "Weyand et al. 2006 (male)",
        "Pmax", "fresh_max_sprint", "recreational-trained (male)", 4,
        center=1127.0, spread_lo=984.0, spread_hi=1270.0,
        spread_label="+/-1 SE",
        center_statistic="mean", sex="male", model="measured_peak_3s_power",
        verified_against=None,
        note="Peak power over a dedicated, separately-scheduled 3 s all-out "
             "burst, not preceded by a fatiguing protocol -- a fresh sprint "
             "effort, not a fitted asymptote. Small sample (n=4). Not verified against "
             "the full text; the abstract gives n = 4 male, 3 female.",
    ),
    PublishedSource(
        "weyandSprintPerformancedurationRelationships2006", "Weyand et al. 2006 (female)",
        "Pmax", "fresh_max_sprint", "recreational-trained (female)", 3,
        center=639.0, spread_lo=583.0, spread_hi=695.0,
        spread_label="+/-1 SE",
        center_statistic="mean", sex="female", model="measured_peak_3s_power",
        verified_against=None,
        note="Peak power over a dedicated, separately-scheduled 3 s all-out "
             "burst, not preceded by a fatiguing protocol -- a fresh sprint "
             "effort, not a fitted asymptote. Small sample (n=3). Not verified against "
             "the full text.",
    ),
    PublishedSource(
        "valenzuelaRecordPowerProfile2022", "Valenzuela et al. 2022 (male RPP)",
        "Pmax", "field_mmp_percentile", "male pro (record power profile)", 144,
        center=1202.0, spread_lo=995.0, spread_hi=1529.0,
        spread_label="p10-p90 (5 s maximal mean power)",
        center_statistic="median", sex="male", model="measured_field_mmp_5s",
        verified_against=None,
        note="Raw empirically-measured field MMP at 5 s -- not a fitted Pmax "
             "asymptote. Not verified against the full text.",
    ),
    PublishedSource(
        "mateo-marchRecordPowerProfile2022", "Mateo-March et al. 2022 (female RPP)",
        "Pmax", "field_mmp_percentile", "female pro (record power profile)", 44,
        center=854.0, spread_lo=712.0, spread_hi=996.0,
        spread_label="+/-1 SD (5 s maximal mean power)",
        center_statistic="mean", sex="female", model="measured_field_mmp_5s",
        verified_against=None,
        note="Raw empirically-measured field MMP at 5 s -- not a fitted Pmax "
             "asymptote. Not verified against the full text: the abstract gives 5 s MMP "
             "only in W/kg (15.3 (1.8)).",
    ),
    # --- CP ---
    PublishedSource(
        "vinettiModelingPowerDurationRelationship2023", "Vinetti et al. 2023",
        "CP", "fitted_asymptote", "elite pro (Giro d'Italia), male", 9,
        center=357.0, spread_lo=328.0, spread_hi=386.0, spread_label="+/-1 SD",
        center_statistic="mean", sex="male", model="cp_3param_morton",
        verified_against=_VINETTI_EVIDENCE,
    ),
    PublishedSource(
        "spraggImprovedMethodologyEstimating2023", "Spragg/Leo/Swart 2023",
        "CP", "fitted_asymptote", "U23 pro (field CP test)", 13,
        center=374.0, spread_lo=348.0, spread_hi=400.0, spread_label="+/-1 SD",
        center_statistic="mean", sex="unspecified", model="cp_field_test_model_unreported",
        verified_against=None,
        note="Not verified against the full text: the abstract gives CP only in "
             "W/kg (5.7 ± 0.3) and names no CP model.",
    ),
    PublishedSource(
        "volpatorossiArePeakPower2023", "Volpato Rossi et al. 2023",
        "CP", "fitted_asymptote", "recreational (3-min all-out test)", 19,
        center=297.7, spread_lo=265.0, spread_hi=330.4, spread_label="+/-1 SD",
        center_statistic="mean", sex="unspecified", model="cp_3min_all_out_end_power",
        verified_against=None,
        note="CP = mean power over the final 30 s of a 3-min all-out test. Not "
             "verified against the full text (the 297.7 W value).",
    ),
    PublishedSource(
        "valenzuelaRelationshipCriticalPower2021", "Valenzuela et al. 2021",
        "CP", "fitted_asymptote", "recreational", 17,
        center=252.0, spread_lo=208.0, spread_hi=296.0, spread_label="+/-1 SD",
        center_statistic="mean", sex="unspecified", model="cp_time_trials_1_5_20min",
        verified_against=(
            "Valenzuela et al. 2021, doi:10.3389/fphys.2021.676484, Results: 'The "
            "resultant CP was 252 ± 44 W (78.3 ± 6.2% of PPO).'"),
        note="CP from three time trials of 1, 5 and 20 min; the CP model is not "
             "named in the passages checked.",
    ),
    PublishedSource(
        "mattionimaturanaCriticalPowerHow2017", "Mattioni Maturana et al. 2017",
        "CP", "fitted_asymptote", "recreational/competitive (mixed sex)", 13,
        center=252.0, spread_lo=208.0, spread_hi=296.0, spread_label="+/-1 SD",
        center_statistic="mean", sex="mixed", model="cp_3param_hyperbolic",
        verified_against=_MATTIONI_EVIDENCE,
        note="Criterion method (3-parameter hyperbolic, 5 trials). Paper's core "
             "finding: CP/W' are protocol- and model-dependent, overestimated "
             "(CP) / underestimated (W') when only short trials are used. "
             "Its CP equals Valenzuela et al. 2021's (252+/-44 W); the two "
             "papers report it independently (checked against both).",
    ),
    # --- Wprime (source values in kJ, converted to J to match GCclean's Wprime_j) ---
    PublishedSource(
        "vinettiModelingPowerDurationRelationship2023", "Vinetti et al. 2023",
        "Wprime", "fitted_asymptote", "elite pro (Giro d'Italia), male", 9,
        center=13300.0, spread_lo=9100.0, spread_hi=17500.0, spread_label="+/-1 SD",
        center_statistic="mean", sex="male", model="cp_3param_morton",
        verified_against=_VINETTI_EVIDENCE,
    ),
    PublishedSource(
        "spraggImprovedMethodologyEstimating2023", "Spragg/Leo/Swart 2023",
        "Wprime", "fitted_asymptote", "U23 pro (field CP test)", 13,
        center=18060.0, spread_lo=13930.0, spread_hi=22190.0, spread_label="+/-1 SD",
        center_statistic="mean", sex="unspecified", model="cp_field_test_model_unreported",
        verified_against=None,
        note="Not verified against the full text: the abstract gives no absolute "
             "W'.",
    ),
    PublishedSource(
        "mattionimaturanaCriticalPowerHow2017", "Mattioni Maturana et al. 2017",
        "Wprime", "fitted_asymptote", "recreational/competitive (mixed sex)", 13,
        center=23100.0, spread_lo=15500.0, spread_hi=30700.0, spread_label="+/-1 SD",
        center_statistic="mean", sex="mixed", model="cp_3param_hyperbolic",
        verified_against=_MATTIONI_EVIDENCE,
    ),
    # --- A: no independent literature; PBC 2020 remains the sole comparator ---
    pbc2020_source(
        "A", note="No independent published comparator exists for A (the OmPD "
                  "curvature term is unique to this model)."),
)

# ---------------------------------------------------------------------------
# Puchowicz & Skiba 2025 FPCA variance-explained -- published percentages,
# not a replication. No per-athlete spread is reported, so spread_lo/spread_hi
# are null and the point estimate carries the whole comparison.
# ---------------------------------------------------------------------------

_PS2025_FPC_UNVERIFIED = (
    " Not verified against the full text: the abstract states only that the first "
    "3 FPCs account for 97% of the variation.")

PS2025_FPC_SOURCES: tuple[PublishedSource, ...] = (
    PublishedSource(
        "puchowiczFunctionalDataAnalysis2025", "Puchowicz & Skiba 2025",
        "FPC1", "published_fpca_variance",
        "GoldenCheetah OpenData training partition (recreational-professional)", 2000,
        center=79.0, spread_lo=None, spread_hi=None,
        spread_label="point estimate (no SD reported)",
        center_statistic="point", sex="unspecified", model="fpca",
        verified_against=(
            "Puchowicz & Skiba 2025, doi:10.1123/ijspp.2024-0548: 'FPC1 accounted for "
            "79% of the variance and was interpreted as a gain function'"),
        note="Interpreted as a gain function (shifts the whole curve) -- "
             "matches GCclean's own FPC1 interpretation.",
    ),
    PublishedSource(
        "puchowiczFunctionalDataAnalysis2025", "Puchowicz & Skiba 2025",
        "FPC2", "published_fpca_variance",
        "GoldenCheetah OpenData training partition (recreational-professional)", 2000,
        center=15.0, spread_lo=None, spread_hi=None,
        spread_label="point estimate (no SD reported)",
        center_statistic="point", sex="unspecified", model="fpca",
        verified_against=None,
        note="Reported (unverified) as a sprint-versus-endurance bias; no "
             "correspondence with GCclean's FPC2 is claimed." + _PS2025_FPC_UNVERIFIED,
    ),
    PublishedSource(
        "puchowiczFunctionalDataAnalysis2025", "Puchowicz & Skiba 2025",
        "FPC3", "published_fpca_variance",
        "GoldenCheetah OpenData training partition (recreational-professional)", 2000,
        center=3.0, spread_lo=None, spread_hi=None,
        spread_label="point estimate (no SD reported)",
        center_statistic="point", sex="unspecified", model="fpca",
        verified_against=None,
        note="Reported (unverified) as a middle-distance bias; no "
             "correspondence with GCclean's FPC3 is claimed." + _PS2025_FPC_UNVERIFIED,
    ),
    PublishedSource(
        "puchowiczFunctionalDataAnalysis2025", "Puchowicz & Skiba 2025",
        "FPC4", "published_fpca_variance",
        "GoldenCheetah OpenData training partition (recreational-professional)", 2000,
        center=1.0, spread_lo=None, spread_hi=None,
        spread_label="point estimate (no SD reported)",
        center_statistic="point", sex="unspecified", model="fpca",
        verified_against=None,
        note="Reported (unverified) as having no clear interpretation; GCclean "
             "retains FPC4 for diagnostic figures only." + _PS2025_FPC_UNVERIFIED,
    ),
)

# Import-time contract check: a row lacking / mis-stating a required
# like-for-like field RAISES here, before anything is computed.
validate_sources((*PUBLISHED_SOURCES, *PS2025_FPC_SOURCES))

FPC_UNIT = "% variance explained"

# Reason strings for a null pct_diff_from_gcclean_center. A row can carry several,
# joined with "; ".
PCT_DIFF_NULL_FPC = (
    "FPC variance fractions depend on the evaluation grid, the curve cohort, the "
    "basis and the curve unit; GCclean's grid/cohort differ from P&S 2025's, and "
    "GCclean's basis is fit on one curve per athlete, the mean of that athlete's "
    "seasons, so between-season variation within an athlete is not in its "
    "fractions; the two percentages are shown side by side without a computed "
    "difference")
PCT_DIFF_NULL_CONSTRUCT = (
    "construct differs from GCclean's fitted OmPD parameter ({construct}); "
    "shown for context, not compared")
PCT_DIFF_NULL_MODEL = (
    "different model: the source value comes from {model}, GCclean's from an OmPD "
    "fit -- different estimands, shown for context, not compared")
PCT_DIFF_NULL_UNVERIFIED = (
    "reference value not verified against the source text (verified_against is "
    "empty); shown for context, not compared")
PCT_DIFF_NULL_NO_FITS = "no GCclean fits in the {stratum} stratum"
PCT_DIFF_NULL_MIN_N = (
    "GCclean {stratum} comparator rests on n={n} fits < PERCENTILE_MIN_N_USED "
    "({min_n}); comparator value withheld")

PERCENTILES_FOR_SUMMARY = (1.0, 5.0, 50.0, 95.0, 99.0)

LIMIT_COLS = ("Pmax_at_limit", "Wprime_at_limit", "CP_at_limit", "A_at_limit")
# Marker columns read from step 09; a missing one RAISES rather than silently
# defaulting a disclosure count to 0.
REQUIRED_MARKER_COLS = (*LIMIT_COLS, "non_identifiable", "Pmax_above_mean_1s")
COMPARATOR_STRATA = ("pooled", "male", "female")


def _require_markers(fits: pl.DataFrame) -> None:
    missing = [c for c in REQUIRED_MARKER_COLS if c not in fits.columns]
    if missing:
        raise ValueError(f"[step_13] per_athlete_ompd_params lacks {missing}; "
                         f"disclosure counts must not silently default to 0")


def _flag(fits: pl.DataFrame, col_or_expr) -> np.ndarray:
    """Boolean marker as a numpy bool array; a null marker on an ok fit RAISES
    (step 09 writes null only for failed fits, which are filtered out)."""
    s = (fits.select(col_or_expr).to_series() if not isinstance(col_or_expr, str)
         else fits[col_or_expr])
    if s.null_count():
        raise ValueError(f"[step_13] {s.null_count()} null value(s) in marker "
                         f"{s.name!r} on fit_status=='ok' rows")
    return s.to_numpy().astype(bool)


# ---------------------------------------------------------------------------
# Pure functions
# ---------------------------------------------------------------------------

def gcclean_param_descriptives(fits_ok: pl.DataFrame, parameter: str,
                               n_not_ok: int) -> dict:
    """Per-parameter percentile summary on the OmPD-fit cohort. ``n_not_ok`` is the number
    of athletes whose fit is not ok; n_fit_failed adds the ok fits with a non-finite value."""
    _require_markers(fits_ok)
    col = GCCLEAN_COL_BY_PARAM[parameter]
    raw = fits_ok[col].to_numpy().astype(float)
    finite = np.isfinite(raw)
    vals = raw[finite]
    # Disclosure parity with step 10: n_bound_pinned counts fits whose OWN
    # parameter sits on its limit; n_any_at_limit any parameter (a pinned sibling
    # distorts this one); n_non_identifiable step 09's marker;
    # n_pmax_above_mean_1s (Pmax row only) fits whose Pmax exceeds the athlete mean
    # curve's 1 s value, the mean of the seasons' 1 s maxima.
    bound = _flag(fits_ok, f"{parameter}_at_limit")[finite]
    any_lim = _flag(fits_ok, pl.any_horizontal(list(LIMIT_COLS)).alias("any_at_limit"))[finite]
    non_id = _flag(fits_ok, "non_identifiable")[finite]
    n_ext = (int(_flag(fits_ok, "Pmax_above_mean_1s")[finite].sum())
             if parameter == "Pmax" else None)
    pcts = np.quantile(vals, np.asarray(PERCENTILES_FOR_SUMMARY) / 100.0,
                       method="linear")
    return {
        "parameter": parameter,
        "unit":      UNIT_BY_PARAM[parameter],
        "value_type": "per_athlete_percentile",
        "n_gcclean": int(vals.size),
        "n_fit_failed": int(n_not_ok + (~finite).sum()),
        "n_bound_pinned": int(bound.sum()),
        "n_any_at_limit": int(any_lim.sum()),
        "n_non_identifiable": int(non_id.sum()),
        "n_pmax_above_mean_1s": n_ext,
        "gcclean_p01": float(pcts[0]),
        "gcclean_p05": float(pcts[1]),
        "gcclean_p50": float(pcts[2]),
        "gcclean_p95": float(pcts[3]),
        "gcclean_p99": float(pcts[4]),
        "gcclean_min": float(vals.min()),
        "gcclean_max": float(vals.max()),
        "gcclean_center": float(pcts[2]),
    }


def gcclean_fpc_descriptives(variance_df: pl.DataFrame, n_curves: int) -> list[dict]:
    """FPC1-4 variance-explained as population-level point estimates -- no
    per-athlete distribution exists for a basis-level eigenvalue fraction,
    so the percentile/min/max columns AND the per-fit disclosure counts are null
    rather than backfilled with the point value.
    """
    rows = []
    for row in variance_df.sort("component_idx").iter_rows(named=True):
        parameter = f"FPC{row['component_idx'] + 1}"
        pct = float(row["variance_fraction"]) * 100.0
        rows.append({
            "parameter": parameter,
            "unit":      FPC_UNIT,
            "value_type": "population_point_estimate",
            "n_gcclean": n_curves,
            "n_fit_failed": None,
            "n_bound_pinned": None,
            "n_any_at_limit": None,
            "n_non_identifiable": None,
            "n_pmax_above_mean_1s": None,
            "gcclean_p01": None,
            "gcclean_p05": None,
            "gcclean_p50": None,
            "gcclean_p95": None,
            "gcclean_p99": None,
            "gcclean_min": None,
            "gcclean_max": None,
            "gcclean_center": pct,
        })
    return rows


GCCLEAN_TABLE_SCHEMA: dict[str, pl.DataType] = {
    "parameter":      pl.String,
    "unit":           pl.String,
    "value_type":     pl.String,
    "n_gcclean":      pl.Int64,
    "n_fit_failed":   pl.Int64,
    "n_bound_pinned": pl.Int64,
    "n_any_at_limit": pl.Int64,
    "n_non_identifiable": pl.Int64,
    "n_pmax_above_mean_1s": pl.Int64,
    "gcclean_p01":    pl.Float64,
    "gcclean_p05":    pl.Float64,
    "gcclean_p50":    pl.Float64,
    "gcclean_p95":    pl.Float64,
    "gcclean_p99":    pl.Float64,
    "gcclean_min":    pl.Float64,
    "gcclean_max":    pl.Float64,
    "gcclean_center": pl.Float64,
}


def build_gcclean_descriptives_table(
    fits_ok: pl.DataFrame, variance_df: pl.DataFrame, n_curves: int, n_not_ok: int,
) -> pl.DataFrame:
    ompd_rows = [gcclean_param_descriptives(fits_ok, p, n_not_ok)
                 for p in GCCLEAN_COL_BY_PARAM]
    fpc_rows = gcclean_fpc_descriptives(variance_df, n_curves)
    return pl.DataFrame(ompd_rows + fpc_rows, schema=GCCLEAN_TABLE_SCHEMA)


def gcclean_comparators(fits_ok: pl.DataFrame) -> dict[tuple[str, str, str], dict]:
    """GCclean's per-stratum mean and median of each OmPD parameter (absolute
    units), keyed (parameter, stratum, statistic), each with the n and the
    disclosure counts behind it:
    {"value", "n", "n_any_at_limit", "n_non_identifiable", "n_pmax_above_mean_1s"}
    (the last only for Pmax, else None). `value` is None when the stratum has no
    finite values. `fits_ok` must carry a `sex` column with values in
    {male, female}; anything else RAISES.
    """
    if "sex" not in fits_ok.columns:
        raise ValueError("[step_13] gcclean_comparators needs a `sex` column")
    _require_markers(fits_ok)
    bad = fits_ok.filter(pl.col("sex").is_null() | ~pl.col("sex").is_in(["male", "female"]))
    if bad.height:
        raise ValueError(f"[step_13] {bad.height} fit(s) without a male/female sex; "
                         f"sex-stratum comparators would silently misreport")
    out: dict[tuple[str, str, str], dict] = {}
    for parameter, col in GCCLEAN_COL_BY_PARAM.items():
        for stratum in COMPARATOR_STRATA:
            sub = fits_ok if stratum == "pooled" else fits_ok.filter(pl.col("sex") == stratum)
            raw = sub[col].to_numpy().astype(float)
            finite = np.isfinite(raw)
            vals = raw[finite]
            any_lim = _flag(sub, pl.any_horizontal(list(LIMIT_COLS)).alias("any_at_limit"))
            counts = {
                "n": int(vals.size),
                "n_any_at_limit": int(any_lim[finite].sum()),
                "n_non_identifiable": int(_flag(sub, "non_identifiable")[finite].sum()),
                "n_pmax_above_mean_1s": (int(_flag(sub, "Pmax_above_mean_1s")[finite].sum())
                                        if parameter == "Pmax" else None),
            }
            for statistic in ("mean", "median"):
                if vals.size == 0:
                    value = None
                elif statistic == "mean":
                    value = float(vals.mean())
                else:
                    value = float(np.quantile(vals, 0.5, method="linear"))
                out[(parameter, stratum, statistic)] = {"value": value, **counts}
    return out


def compare_source(
    src: PublishedSource,
    gcclean_center: float,
    comparators: dict[tuple[str, str, str], dict],
    gcclean_n: int | None = None,
) -> dict:
    """Like-for-like comparator for one published row.

    Returns gcclean_comparator_stratum / _statistic / _value / _n /
    _n_any_at_limit / _n_non_identifiable / _n_pmax_above_mean_1s,
    pct_diff_from_gcclean_center (100 * (GCclean - source) / source, or None)
    and pct_diff_null_reason ("; "-joined, None when a difference is computed).
    A difference is computed only when ALL hold: the row is a fitted asymptote,
    its model is OmPD (model == OMPD_MODEL), it is verified (verified_against
    set), and GCclean's SAME statistic in the matching sex stratum rests on
    n >= PERCENTILE_MIN_N_USED fits. Below that n the comparator value itself is
    withheld (null), with the n still carried.
    """
    if src.construct == "published_fpca_variance":
        return {"gcclean_comparator_stratum": "pooled",
                "gcclean_comparator_statistic": "point",
                "gcclean_comparator_value": gcclean_center,
                "gcclean_comparator_n": gcclean_n,
                "gcclean_comparator_n_any_at_limit": None,
                "gcclean_comparator_n_non_identifiable": None,
                "gcclean_comparator_n_pmax_above_mean_1s": None,
                "pct_diff_from_gcclean_center": None,
                "pct_diff_null_reason": PCT_DIFF_NULL_FPC}
    stratum = src.sex if src.sex in ("male", "female") else "pooled"
    statistic = src.center_statistic
    if statistic not in ("mean", "median"):
        raise ValueError(f"[step_13] {src.label} {src.parameter}: center_statistic "
                         f"{statistic!r} has no GCclean counterpart")
    cmp = comparators.get((src.parameter, stratum, statistic))
    if cmp is None:
        raise ValueError(f"[step_13] no GCclean comparator entry for "
                         f"{(src.parameter, stratum, statistic)}")
    value, n = cmp["value"], cmp["n"]
    reasons: list[str] = []
    if src.construct != "fitted_asymptote":
        reasons.append(PCT_DIFF_NULL_CONSTRUCT.format(construct=src.construct))
    if src.model != OMPD_MODEL:
        reasons.append(PCT_DIFF_NULL_MODEL.format(model=src.model))
    if src.verified_against is None:
        reasons.append(PCT_DIFF_NULL_UNVERIFIED)
    if n == 0:
        reasons.append(PCT_DIFF_NULL_NO_FITS.format(stratum=stratum))
        value = None
    elif n < PERCENTILE_MIN_N_USED:
        reasons.append(PCT_DIFF_NULL_MIN_N.format(
            stratum=stratum, n=n, min_n=PERCENTILE_MIN_N_USED))
        value = None
    pct = None if reasons else 100.0 * (value - src.center) / src.center
    return {"gcclean_comparator_stratum": stratum,
            "gcclean_comparator_statistic": statistic,
            "gcclean_comparator_value": value,
            "gcclean_comparator_n": n,
            "gcclean_comparator_n_any_at_limit": cmp["n_any_at_limit"],
            "gcclean_comparator_n_non_identifiable": cmp["n_non_identifiable"],
            "gcclean_comparator_n_pmax_above_mean_1s": cmp["n_pmax_above_mean_1s"],
            "pct_diff_from_gcclean_center": pct,
            "pct_diff_null_reason": "; ".join(reasons) if reasons else None}


PUBLISHED_TABLE_SCHEMA: dict[str, pl.DataType] = {
    "parameter":    pl.String,
    "unit":         pl.String,
    "source_key":   pl.String,
    "source_label": pl.String,
    "construct":    pl.String,
    "model":        pl.String,
    "population":   pl.String,
    "sex":          pl.String,
    "n":            pl.Int64,
    "center":       pl.Float64,
    "spread_lo":    pl.Float64,
    "spread_hi":    pl.Float64,
    "spread_label": pl.String,
    "center_statistic": pl.String,
    "verified_against": pl.String,
    "gcclean_comparator_stratum":   pl.String,
    "gcclean_comparator_statistic": pl.String,
    "gcclean_comparator_value":     pl.Float64,
    "gcclean_comparator_n":         pl.Int64,
    "gcclean_comparator_n_any_at_limit":       pl.Int64,
    "gcclean_comparator_n_non_identifiable":   pl.Int64,
    "gcclean_comparator_n_pmax_above_mean_1s":  pl.Int64,
    "pct_diff_from_gcclean_center": pl.Float64,
    "pct_diff_null_reason":         pl.String,
    "note":         pl.String,
}


def build_published_reference_table(
    gcclean_table: pl.DataFrame,
    comparators: dict[tuple[str, str, str], dict],
) -> pl.DataFrame:
    """One row per (parameter, published source), with each source's center
    compared descriptively against the matching GCclean statistic (see
    compare_source). Rows whose comparison is not like-for-like (different
    construct or model, FPC grid-dependent fractions, an unverified reference
    value, or a GCclean comparator below PERCENTILE_MIN_N_USED) carry a null
    pct_diff plus pct_diff_null_reason. No membership test, no boolean.
    """
    unit_by_param = dict(UNIT_BY_PARAM)
    unit_by_param.update({f"FPC{i}": FPC_UNIT for i in range(1, 5)})
    center_by_param = {r["parameter"]: r["gcclean_center"]
                       for r in gcclean_table.iter_rows(named=True)}
    n_by_param = {r["parameter"]: r["n_gcclean"]
                  for r in gcclean_table.iter_rows(named=True)}
    rows = []
    for src in (*PUBLISHED_SOURCES, *PS2025_FPC_SOURCES):
        cmp = compare_source(src, center_by_param[src.parameter], comparators,
                             gcclean_n=n_by_param[src.parameter])
        rows.append({
            "parameter":    src.parameter,
            "unit":         unit_by_param[src.parameter],
            "source_key":   src.key,
            "source_label": src.label,
            "construct":    src.construct,
            "model":        src.model,
            "population":   src.population,
            "sex":          src.sex,
            "n":            src.n,
            "center":       src.center,
            "spread_lo":    src.spread_lo,
            "spread_hi":    src.spread_hi,
            "spread_label": src.spread_label,
            "center_statistic": src.center_statistic,
            "verified_against": src.verified_against,
            **cmp,
            "note": src.note,
        })
    return pl.DataFrame(rows, schema=PUBLISHED_TABLE_SCHEMA)


def report_values(variance_df: pl.DataFrame, k: int = K_FPC_MODEL) -> pl.DataFrame:
    """The truncation numbers the V3 report states: cumulative variance at K and the
    common threshold, as percentages. A comparison only; nothing halts on it. RAISES
    unless exactly one row is at K."""
    row = variance_df.filter(pl.col("component_idx") == k - 1)
    if row.height != 1:
        raise ValueError(f"fpca_variance_explained has {row.height} row(s) at K = {k}")
    r = row.row(0, named=True)
    return pl.DataFrame({
        "k_fpc_model":                  [int(k)],
        "cumulative_pct_at_k":          [100 * r["cumulative_fraction"]],
        "n_curves_fit":                 [int(r["n_curves_fit"])],
        "common_threshold_pct":         [100 * r["common_threshold"]],
        "at_or_above_common_threshold": [bool(r["at_or_above_common_threshold"])],
    }, schema={
        "k_fpc_model":                  pl.Int64,
        "cumulative_pct_at_k":          pl.Float64,
        "n_curves_fit":                 pl.Int64,
        "common_threshold_pct":         pl.Float64,
        "at_or_above_common_threshold": pl.Boolean,
    })


def transform(inputs: dict) -> dict:
    fits = inputs["ompd_params"].collect()
    fits_ok = fits.filter(pl.col("fit_status") == "ok")
    # Sex for the like-for-like stratum comparators; gcclean_comparators RAISES on any
    # ok fit without a male/female sex.
    metadata = require_unique_athlete_ids(
        inputs["athlete_meta"].collect()).select(["athlete_id", "sex"])
    fits_ok_sex = fits_ok.join(metadata, on="athlete_id", how="left").sort("athlete_id")
    comparators = gcclean_comparators(fits_ok_sex)

    variance_df = inputs["fpca_variance"].collect()
    # The basis is fit on one athlete mean curve per athlete; the score file is long, so
    # count distinct athletes, not rows.
    n_basis = (inputs["fpc_scores"].collect()
               .select("athlete_id").unique().height)
    n_fit = variance_df["n_curves_fit"].unique().to_list()
    if n_fit != [n_basis]:
        raise SystemExit(f"\n[step_13] HALT: fpca_variance_explained n_curves_fit {n_fit} != "
                         f"{n_basis} scored athletes in fpc_scores_per_athlete\n")

    gcclean_table = build_gcclean_descriptives_table(fits_ok, variance_df, n_basis,
                                                     fits.height - fits_ok.height)
    published = build_published_reference_table(gcclean_table, comparators)
    return {
        "v3_param_range_check": gcclean_table,
        "v3_published_reference_values": published,
        "v3_report_values": report_values(variance_df),
    }
