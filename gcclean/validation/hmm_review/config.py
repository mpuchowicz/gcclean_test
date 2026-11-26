"""hmm_review's fixed values and its declared inputs: the hand-marked annotation and review
files shipped in inputs/, each read only if its bytes match the sha256 pin below (they ship in the repo so the
review runs)."""

from __future__ import annotations

INPUT_FILES: dict[str, str] = {
    "calibration_summary": "hmm_calibration_summary.json",
    "corpus_summary": "step_20g_summary.json",
    "human_annotations": "human_annotations.parquet",
    "annotations_raw": "human_annotations_pre_postprocess.parquet",
    "validation_verdicts": "validation_verdicts.parquet",
    "random_verdicts": "random_review_verdicts.parquet",
    "eval_500": "eval_500_verdicts.parquet",
    "eval_1000": "eval_1000_verdicts.parquet",
    "work_audit": "work_audit_verdicts.parquet",
}
PINNED_INPUT_SHA256: dict[str, str] = {
    "calibration_summary": "832b90198afeeca92b369157a4cd81add67350a44707e9e1fdb6b78dee64c0b4",
    "corpus_summary":      "edbb0170b99110e1038efd36fcf15cefed833180de8322cf1492f56422f702eb",
    "human_annotations":   "602f1c1b302632dc999a726e54afe0e94d3887621dc64ab0b5fb2119df6ec375",
    "annotations_raw":     "4c09181020d1aa2ee69781e2d50e0aea69b0df880c20c7d6a06248c6585b5709",
    "validation_verdicts": "2b7ffe00ad9ffd8f56b4a28d7cdb70f22d0eaf3c4b0e43a1648eec0d474ec393",
    "random_verdicts":     "ea8a18bdda9de1268e13871064b706931fcc858c3917d142f34c50d02ac532c3",
    "eval_500":            "22c604db3b00f781f1fa213c01ece36cb76a977dffd2917f231886dcb719cf28",
    "eval_1000":           "1fd738e92b03565ffc57911a15712e3531a836b38658252301145c99b03a2008",
    "work_audit":          "eadea7bfc7ee99137d561cc4a206e2bd5dd1e5a442a1937602f4c7e4bb9fc823",
}

# The calibration set is the first annotation pass (190 rides); the second pass is the
# annotator's re-labelling (50 rides).
CALIBRATION_PASS = 1
RELABEL_PASS = 2
# A post-processed start counts as snapped to 0 when it is 0 and its raw value was not; a
# bound counts as moved when it differs from its raw value by more than BOUND_MOVED_S.
BOUND_MOVED_S = 1.0
# Verdicts each review may record; anything else HALTs.
DECISIONS = ("pass", "fail", "indeterminate")
# Post-freeze review strata by selection_reason: 'random' and 'longest' are the two sampled
# strata; every reason starting with FLAG_PREFIX is a work-audit flag (one or more flags).
STRATA = ("random", "longest", "work_flagged")
FLAG_PREFIX = "flag_"
# Annotator self-agreement: ICC(A,1) (two-way, absolute agreement, single rater, McGraw &
# Wong 1996) with its own F-based interval, on the rides live in both passes. The second
# sample keeps the rides whose two pass starts are within START_AGREEMENT_S: it is
# conditioned on the agreement it measures and is labelled so.
START_AGREEMENT_S = 300.0
ICC_CI_LEVEL = 0.95
ICC_ENDPOINTS = ("active_start_s", "active_end_s")
# Decision-time disclosure: the gap between a verdict and the reviewer's previous one.
DECISION_GAP_QUANTILES = (0.05, 0.5, 0.95)
