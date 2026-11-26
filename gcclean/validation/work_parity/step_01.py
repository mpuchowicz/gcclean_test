"""
Step 01 -- active-window work per ride: integrated from the partitions vs the activities
table's active-window mean.

Each delivered ride's partition rows are its active window at 1 Hz (time_s 0..n-1), with
recording gaps zero-filled in power_w and flagged by is_gap. The recomputed work work_j is
the float64 sum of power_w over the ride's non-gap seconds (J); each row is one second. The
reference reference_work_j is the activities table's active_mean_wkg (the build's float64 mean power
over the window's non-gap seconds, W/kg) x active_measured_s (their number) x the season
mass: the athlete_years table's median_body_mass_kg, required equal to the build's
delivered-season mass file (ay_median_weights_step20f). The activities
table ships no work column; the reference is rebuilt from that mean.

What the comparison can detect: both sides come from the same build code (the 1 Hz
densify, the gap flag and the active-window slice), and the mass multiplies back the mass
it was divided by. So a difference measures how faithfully the per-second deposit (power_w
stored at single precision, scattered per ride) reproduces the build's own active-window
power stream, and whether the seconds counted agree. It cannot detect an error in that
shared code or in the mass. The difference is reported as a result, with no tolerance and
no halt on its size.

Outputs:
  ride_work_parity     one row per delivered ride: athlete_id, year, ride_idx (deposited as
                       activity_id), n_seconds,
                       n_non_gap_s, active_measured_s, measured_s_equal,
                       n_gap_s_nonzero_power, body_mass_kg, work_j, reference_work_j,
                       diff_j (= work_j - reference_work_j)
  work_parity_summary  three rows (subset: all, measured_s_equal, measured_s_unequal), see
                       SUMMARY_SCHEMA; an empty subset carries n_rides 0 and null values

# Failure modes this code guards against (each would otherwise give a plausible-looking wrong value):
# - A ride present on one side only dropping out of the comparison.
#   Handling: HALT unless the partition rides equal the activities table's rides in each batch, and
#   every athlete-season has exactly one mass.
# - The multiplied-back mass not being the divisor.
#   Handling: HALT unless the athlete_years mass equals the build's step-20f mass exactly.
# - A null or non-finite power, or a null or non-binary gap flag, summed as 0 W or counted
#   as a gap.
#   Handling: HALT.
# - A row that is not one second (a duplicated or skipped time_s).
#   Handling: HALT unless every ride's time_s is exactly 0..n-1.
# - Gap seconds carrying power, silently left out of the sum.
#   Handling: counted per ride (n_gap_s_nonzero_power) and summed in the summary.
# - A null or non-positive reference skipped by the summary or the relative difference.
#   Handling: HALT on a null or non-finite activities value or mass; the summary counts
#   rides with reference_work_j <= 0 (n_reference_nonpositive), left out of the relative
#   quantiles only.
# - Seconds-count disagreements pooled with power-value differences.
#   Handling: the summary is given for all rides and separately by measured_s_equal.
"""
from __future__ import annotations

import numpy as np
import polars as pl

from gcclean.validation.work_parity.config import REPORT_ABOVE_J

KEY = ["athlete_id", "year"]
RIDE = [*KEY, "ride_idx"]
READS = {
    "partitions": ["athlete_id", "year", "ride_idx", "time_s", "power_w", "is_gap"],
    "ride_meta": [*RIDE, "active_mean_wkg", "active_measured_s"],
    "ay_meta": [*KEY, "median_body_mass_kg"],
    "build_mass": [*KEY, "median_body_mass_kg"],
}
DECOMPOSES_BY = "athlete_id"
OUTPUTS = {"ride_work_parity": "outputs/ride_work_parity.parquet",
           "work_parity_summary": "outputs/work_parity_summary.parquet"}
SUMMARY_SCHEMA = {
    "subset": pl.String, "n_rides": pl.Int64, "report_above_j": pl.Float64,
    "mean_diff_j": pl.Float64, "min_diff_j": pl.Float64, "p01_diff_j": pl.Float64,
    "median_diff_j": pl.Float64, "p99_diff_j": pl.Float64, "max_diff_j": pl.Float64,
    "median_abs_diff_j": pl.Float64, "p99_abs_diff_j": pl.Float64,
    "max_abs_diff_j": pl.Float64, "n_abs_diff_above": pl.Int64,
    "n_reference_nonpositive": pl.Int64, "median_abs_rel_diff": pl.Float64,
    "p99_abs_rel_diff": pl.Float64, "max_abs_rel_diff": pl.Float64,
    "n_gap_s_nonzero_power": pl.Int64}


def _halt(msg: str) -> None:
    raise SystemExit(f"\n[step_01] HALT: {msg}\n")


def _finite(s: pl.Series) -> bool:
    return s.null_count() == 0 and bool(s.cast(pl.Float64).is_finite().all())


def season_mass(ay: pl.DataFrame, build: pl.DataFrame) -> pl.DataFrame:
    build = build.rename({"median_body_mass_kg": "build_kg"})
    for name, f, col in (("ay_meta", ay, "median_body_mass_kg"), ("build mass", build, "build_kg")):
        if f.select(KEY).is_duplicated().any():
            _halt(f"a season has two {name} rows")
        if not _finite(f[col]) or (f[col] <= 0).any():
            _halt(f"a null, non-finite or non-positive {name} mass")
    j = ay.join(build, on=KEY, how="left")
    off = j.filter(pl.col("build_kg").is_null()
                   | (pl.col("build_kg") != pl.col("median_body_mass_kg")))
    if off.height:
        _halt(f"{off.height} season(s) whose ay_meta mass is not the build's, e.g. "
              f"{off.head(3).to_dicts()}")
    return ay.select(*KEY, pl.col("median_body_mass_kg").alias("body_mass_kg"))


def transform(inputs: dict) -> dict:
    parts = inputs["partitions"].collect()
    meta = inputs["ride_meta"].collect()
    mass = season_mass(inputs["ay_meta"].collect(), inputs["build_mass"].collect())
    if not _finite(parts["power_w"]):
        _halt("a null or non-finite power_w")
    g = parts["is_gap"]
    if g.null_count() or not g.is_in([0, 1]).all():
        _halt("an is_gap value outside {0, 1}")
    for col in ("active_mean_wkg", "active_measured_s"):
        if not _finite(meta[col]):
            _halt(f"a null or non-finite ride_meta {col}")
    rides = (parts.group_by(RIDE)
             .agg(pl.len().cast(pl.Int64).alias("n_seconds"),
                  pl.col("time_s").min().alias("t_min"), pl.col("time_s").max().alias("t_max"),
                  pl.col("time_s").n_unique().alias("t_unique"),
                  (pl.col("is_gap") == 0).sum().cast(pl.Int64).alias("n_non_gap_s"),
                  ((pl.col("is_gap") == 1) & (pl.col("power_w") != 0)).sum().cast(pl.Int64)
                  .alias("n_gap_s_nonzero_power"),
                  pl.col("power_w").cast(pl.Float64).filter(pl.col("is_gap") == 0)
                  .sum().alias("work_j")))
    bad_t = rides.filter((pl.col("t_min") != 0) | (pl.col("t_max") != pl.col("n_seconds") - 1)
                         | (pl.col("t_unique") != pl.col("n_seconds")))
    if bad_t.height:
        _halt(f"{bad_t.height} ride(s) whose time_s is not 0..n-1, e.g. "
              f"{bad_t.select(RIDE).head(3).to_dicts()}")
    a = rides.join(meta, on=RIDE, how="anti").height
    b = meta.join(rides, on=RIDE, how="anti").height
    if a or b:
        _halt(f"{a} partition ride(s) without ride_meta, {b} ride_meta ride(s) without rows")
    out = rides.join(meta, on=RIDE).join(mass, on=KEY, how="left")
    if out["body_mass_kg"].null_count():
        _halt("a ride's season has no mass")
    out = out.with_columns(
        (pl.col("n_non_gap_s") == pl.col("active_measured_s")).alias("measured_s_equal"),
        (pl.col("active_mean_wkg") * pl.col("active_measured_s") * pl.col("body_mass_kg"))
        .alias("reference_work_j"))
    out = out.with_columns((pl.col("work_j") - pl.col("reference_work_j")).alias("diff_j"))
    return {"ride_work_parity": out.select(
        *RIDE, "n_seconds", "n_non_gap_s", "active_measured_s", "measured_s_equal",
        "n_gap_s_nonzero_power", "body_mass_kg", "work_j", "reference_work_j",
        "diff_j").sort(RIDE),
        "work_parity_summary": pl.DataFrame(schema=SUMMARY_SCHEMA)}


def summarise(per: pl.DataFrame, subset: str, report_above_j: float) -> dict:
    d = per["diff_j"].to_numpy()
    ref = per["reference_work_j"].to_numpy()
    row = {k: None for k in SUMMARY_SCHEMA}
    row.update(subset=subset, n_rides=int(d.size), report_above_j=float(report_above_j),
               n_abs_diff_above=0, n_reference_nonpositive=int((ref <= 0).sum()),
               n_gap_s_nonzero_power=int(per["n_gap_s_nonzero_power"].sum()))
    if d.size == 0:
        return row
    ad = np.abs(d)
    q = np.quantile
    row.update(mean_diff_j=float(d.mean()), min_diff_j=float(d.min()),
               p01_diff_j=float(q(d, 0.01)), median_diff_j=float(q(d, 0.5)),
               p99_diff_j=float(q(d, 0.99)), max_diff_j=float(d.max()),
               median_abs_diff_j=float(q(ad, 0.5)), p99_abs_diff_j=float(q(ad, 0.99)),
               max_abs_diff_j=float(ad.max()), n_abs_diff_above=int((ad > report_above_j).sum()))
    pos = ref > 0
    if pos.any():
        rel = ad[pos] / ref[pos]
        row.update(median_abs_rel_diff=float(q(rel, 0.5)), p99_abs_rel_diff=float(q(rel, 0.99)),
                   max_abs_rel_diff=float(rel.max()))
    return row


def finish(frames: dict, inputs: dict) -> dict:
    per = frames["ride_work_parity"].collect()
    eq = per["measured_s_equal"]
    rows = [summarise(per, "all", REPORT_ABOVE_J),
            summarise(per.filter(eq), "measured_s_equal", REPORT_ABOVE_J),
            summarise(per.filter(~eq), "measured_s_unequal", REPORT_ABOVE_J)]
    return {"ride_work_parity": per.lazy(),
            "work_parity_summary": pl.DataFrame(rows, schema=SUMMARY_SCHEMA).lazy()}
