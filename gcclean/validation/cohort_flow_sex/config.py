"""cohort_flow_sex's fixed values: the sex codes, the exact and permutation tests' settings and
the stages whose thresholds the build sets by sex. Each is used as written."""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Sex codes as the build records them (athlete_json_metadata.gender); any other value or a
# null HALTs. The deposit's athletes.sex uses SEX_LABELS for the same athletes.
SEX_CODES = ("F", "M")
SEX_LABELS = {"F": "female", "M": "male"}
# Odds ratio of removal, female vs male: conditional maximum-likelihood estimate with its
# exact confidence interval, and the central exact p (twice the smaller one-sided Fisher
# p), the p that interval inverts. Holm's step-down adjustment across the ten stage tests;
# the whole-pipeline test is reported on its own line, outside that family.
CI_LEVEL = 0.95
# Athlete-clustered permutation test of the female-minus-male removal rate per
# athlete-year: sex reshuffled among the athletes at risk, each keeping all their seasons.
# The stage's seed is PERM_SEED + its rank (the whole pipeline: PERM_SEED + 10). PERM_TOL
# absorbs float rounding when a permuted difference equals the observed one.
N_PERMUTATIONS = 20_000
PERM_SEED = 20261107
PERM_TOL = 1e-12
# Stages whose thresholds the build sets by sex (step_08 Cut 2 fences per gender; step_13
# Cut 4 ceilings per sex). A difference there is expected by construction; the deposit
# flags them, it does not drop them.
SEX_SPECIFIC_THRESHOLD_STAGES = ("cut2_floor", "cut4_ceiling", "cut2_recheck")
