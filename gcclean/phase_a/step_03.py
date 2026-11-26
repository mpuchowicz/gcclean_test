"""Step 03: descriptive statistics of the deposit: per-ride length, live time and work, corpus
totals, and the athlete and AY characteristics, pooled and by sex."""
from __future__ import annotations

import polars as pl

from gcclean.phase_a.athlete_meta import require_unique_athlete_ids
from gcclean.phase_a.config import STRATA
from gcclean.phase_a.deposit_read import with_activity_id
from gcclean.phase_a.summary_statistics import STATISTICS, summary_statistics


RIDE_METRIC_COLS = ("total_length_s", "live_time_s", "total_work_j")


ATHLETE_METRIC_COLS = ("median_season_body_mass_kg", "n_ays", "n_rides_total")


AY_METRIC_COLS = ("rides_per_ay",)


PER_RIDE_COLS = ["athlete_id", "year", "ride_idx",
                 "total_length_s", "live_time_s", "total_work_j", "sex"]


TOTALS_SCHEMA = {"metric": pl.String, "stratum": pl.String, "value": pl.Int64}


STATS_SCHEMA = {"metric": pl.String, "stratum": pl.String, "statistic": pl.String,
                "value": pl.Float64}


UNIT_STATS_SCHEMA = {**STATS_SCHEMA, "observational_unit": pl.String}


def compute_per_ride_from_partition(partition: pl.DataFrame) -> pl.DataFrame:
    """Per-ride descriptive metrics from one athlete's deliverable partition.

    Input: (athlete_id, year, ride_idx, time_s, power_w, is_live).
    Output: one row per (athlete_id, year, ride_idx), in that sorted order, with
    total_length_s (Int64), total_work_j (Float64) and live_time_s (Int64).
    The sort fixes the order total_work_j's Float64 sum accumulates in; total_length_s and
    live_time_s are exact integer arithmetic.
    """
    return (
        partition.sort(["athlete_id", "year", "ride_idx", "time_s"])
        .group_by(["athlete_id", "year", "ride_idx"], maintain_order=True)
        .agg(
            # The delivered active-window span on the dense 1-Hz grid; also the ride's
            # sample count for the manifest n_samples check.
            (pl.col("time_s").max() + 1).cast(pl.Int64).alias("total_length_s"),
            pl.col("power_w").cast(pl.Float64).sum().alias("total_work_j"),
            # Seconds the HMM labelled live pedalling (is_live is 0/1 per second).
            pl.col("is_live").sum().cast(pl.Int64).alias("live_time_s"),
        )
    )


def aggregate_by_stratum(
    df: pl.DataFrame,
    sex_col: str,
    metrics: tuple[str, ...],
    observational_unit: str | None = None,
) -> pl.DataFrame:
    """Long format: one row per (metric, stratum, statistic), strata in STRATA order.

    With `observational_unit` ("athlete" or "ay") an observational_unit column names the
    unit each row's count reports, since descr_athlete_characteristics stacks per-athlete
    metrics (one row per athlete) on the per-AY metric (one row per AY).
    """
    rows = []
    strata_filters = {
        "pooled": pl.lit(True),
        "male":   pl.col(sex_col) == "male",
        "female": pl.col(sex_col) == "female",
    }
    for stratum in STRATA:
        sub = df.filter(strata_filters[stratum])
        for metric in metrics:
            stats = summary_statistics(sub, metric)
            for stat in STATISTICS:
                row = {
                    "metric":    metric,
                    "stratum":   stratum,
                    "statistic": stat,
                    "value":     stats[stat],
                }
                if observational_unit is not None:
                    row["observational_unit"] = observational_unit
                rows.append(row)
    if observational_unit is not None:
        return pl.DataFrame(rows, schema=UNIT_STATS_SCHEMA)
    return pl.DataFrame(rows, schema=STATS_SCHEMA)


def corpus_totals_long(per_ride: pl.DataFrame) -> pl.DataFrame:
    """Long format corpus totals (metric, stratum, value): n_athletes, n_ays, n_rides and
    n_samples (the sum of ride lengths, i.e. the 1-Hz rows of the deliverable)."""
    rows = []
    strata_filters = {
        "pooled": pl.lit(True),
        "male":   pl.col("sex") == "male",
        "female": pl.col("sex") == "female",
    }
    for stratum in STRATA:
        sub = per_ride.filter(strata_filters[stratum])
        n_athletes = sub.select("athlete_id").unique().height
        n_ays      = sub.select(["athlete_id", "year"]).unique().height
        n_rides    = sub.height
        # polars' sum of an empty or all-null integer column is 0, never null.
        n_samples = int(sub.select(pl.col("total_length_s").sum()).item())
        for metric, value in (
            ("n_athletes", n_athletes),
            ("n_ays",      n_ays),
            ("n_rides",    n_rides),
            ("n_samples",  n_samples),
        ):
            rows.append({"metric": metric, "stratum": stratum, "value": int(value)})
    return pl.DataFrame(rows, schema=TOTALS_SCHEMA)


def athlete_level_frame(
    per_ride: pl.DataFrame,
    weights_ay: pl.DataFrame,
    sex: pl.DataFrame,
) -> pl.DataFrame:
    """One row per athlete, in per_ride's athlete order: athlete_id, sex,
    median_season_body_mass_kg (the median of the athlete's AY median weights), n_ays and
    n_rides_total (rides across all AYs; descriptive, not Table 1's ride metric, which is
    rides_per_ay at the AY level)."""
    counts = (
        per_ride.group_by("athlete_id", maintain_order=True)
        .agg(
            pl.col("year").n_unique().alias("n_ays"),
            pl.len().alias("n_rides_total"),
        )
    )
    weight = (
        weights_ay.group_by("athlete_id", maintain_order=True)
        .agg(pl.col("median_body_mass").median().alias("median_season_body_mass_kg"))
    )
    return (
        counts.join(weight, on="athlete_id", how="left")
        .join(sex, on="athlete_id", how="left")
        .select(["athlete_id", "sex", "median_season_body_mass_kg", "n_ays", "n_rides_total"])
    )


def ay_level_frame(per_ride: pl.DataFrame, sex: pl.DataFrame) -> pl.DataFrame:
    """One row per AY, in per_ride's (athlete_id, year) order: athlete_id, year, sex,
    rides_per_ay (Goal 3's "average rides per athlete-year" is summarised from it)."""
    counts = (
        per_ride.group_by(["athlete_id", "year"], maintain_order=True)
        .agg(pl.len().alias("rides_per_ay"))
    )
    return (
        counts.join(sex, on="athlete_id", how="left")
        .select(["athlete_id", "year", "sex", "rides_per_ay"])
    )


def check_manifest_parity(per_ride: pl.DataFrame, manifest: pl.DataFrame) -> None:
    """HALT unless each athlete's ride count and sample count (sum of total_length_s) equal
    the manifest's n_rides and n_samples, and the athlete sets agree in both directions."""
    computed = (
        per_ride.group_by("athlete_id", maintain_order=True)
        .agg(
            pl.len().alias("n_rides_computed"),
            pl.col("total_length_s").sum().alias("n_samples_computed"),
        )
    )
    check = computed.join(manifest, on="athlete_id", how="inner")
    mismatch = check.filter(
        (pl.col("n_rides_computed") != pl.col("n_rides"))
        | (pl.col("n_samples_computed") != pl.col("n_samples"))
    )
    if mismatch.height != 0:
        raise ValueError(
            f"Manifest integrity fail: {mismatch.height} athletes differ from "
            f"GCclean manifest on n_rides or n_samples."
        )
    check_manifest_athletes(computed.select("athlete_id"), manifest.select("athlete_id"))


def check_manifest_athletes(computed: pl.DataFrame, manifest: pl.DataFrame) -> None:
    """HALT unless the computed athlete set equals the manifest's, by two anti-joins."""
    missing_from_computed = manifest.join(computed, on="athlete_id", how="anti")
    if missing_from_computed.height != 0:
        raise ValueError(
            f"Manifest integrity fail: {missing_from_computed.height} manifest "
            f"athlete(s) missing from computed per-ride rows; e.g. "
            f"{missing_from_computed.head(3).to_dicts()}"
        )
    extra_in_computed = computed.join(manifest, on="athlete_id", how="anti")
    if extra_in_computed.height != 0:
        raise ValueError(
            f"Manifest integrity fail: {extra_in_computed.height} computed "
            f"athlete(s) not present in the GCclean manifest; e.g. "
            f"{extra_in_computed.head(3).to_dicts()}"
        )


def check_cohort_equality(per_ride_ays: pl.DataFrame, cohort: pl.DataFrame) -> None:
    """HALT unless the per-ride (athlete_id, year) set equals the delivered cohort's, by
    two anti-joins. per_ride is never filtered by the cohort."""
    extra = per_ride_ays.join(cohort, on=["athlete_id", "year"], how="anti")
    if extra.height != 0:
        raise ValueError(
            f"{extra.height} per-ride AY(s) absent from the delivered cohort "
            f"(characterization_cohort_ays); e.g. {extra.head(3).to_dicts()}"
        )
    missing = cohort.join(per_ride_ays, on=["athlete_id", "year"], how="anti")
    if missing.height != 0:
        raise ValueError(
            f"{missing.height} cohort AY(s) produced no per-ride row in step 03; "
            f"e.g. {missing.head(3).to_dicts()}"
        )


def check_sex(per_ride: pl.DataFrame) -> None:
    """HALT on a null sex (a gap in the athletes table) or sex == "unknown" (pooled would
    then differ from male + female)."""
    n_null_sex = per_ride.filter(pl.col("sex").is_null()).height
    if n_null_sex != 0:
        raise ValueError(
            f"{n_null_sex} rides in GCclean have no sex metadata (athlete_meta gap)."
        )
    n_unknown_sex = per_ride.filter(pl.col("sex") == "unknown").height
    if n_unknown_sex != 0:
        raise ValueError(
            f"{n_unknown_sex} rides carry sex=='unknown'; pooled would no longer equal "
            f"male+female. The deliverable is expected to ship male/female only."
        )


PARTITION_COLUMNS = ["athlete_id", "year", "ride_idx", "time_s", "power_w", "is_live"]


def run(parts, manifest: pl.DataFrame, ay_meta: pl.DataFrame, athlete_meta: pl.DataFrame,
        cohort: pl.DataFrame) -> dict[str, pl.DataFrame]:
    weights_ay = ay_meta.select(
        ["athlete_id", "year", pl.col("median_body_mass_kg").alias("median_body_mass")])
    n_null_season = weights_ay.filter(pl.col("median_body_mass").is_null()).height
    if n_null_season != 0:
        raise ValueError(
            f"{n_null_season} AY(s) in ay_meta have a null median_body_mass_kg; the "
            f"athlete median would silently skip them."
        )
    sex = require_unique_athlete_ids(athlete_meta).select(["athlete_id", "sex"])
    cohort = cohort.select(["athlete_id", "year"])

    # One athlete per group_by, as the per-ride sum is defined; athletes in sorted order.
    per_ride = pl.concat(list(parts.map(compute_per_ride_from_partition, PARTITION_COLUMNS)),
                         how="vertical")
    check_manifest_parity(per_ride, manifest)

    # Every deposited athlete has a row in the athletes table; a null here is a deposit
    # inconsistency.
    per_ride = per_ride.join(sex, on="athlete_id", how="left")
    check_sex(per_ride)
    check_cohort_equality(per_ride.select(["athlete_id", "year"]).unique(maintain_order=True),
                          cohort)
    per_ride = per_ride.select(PER_RIDE_COLS)

    athlete_frame = athlete_level_frame(per_ride, weights_ay, sex)
    n_null_weight = athlete_frame.filter(
        pl.col("median_season_body_mass_kg").is_null()).height
    if n_null_weight != 0:
        raise ValueError(
            f"{n_null_weight} athletes in GCclean have no AY weight record."
        )
    ay_frame = ay_level_frame(per_ride, sex)

    # Each frame sorted on its keys and rechunked: the statistics accumulate in one fixed
    # order, and the per-row tables are written in that order.
    per_ride = per_ride.sort(["athlete_id", "year", "ride_idx"]).rechunk()
    athlete_frame = athlete_frame.sort("athlete_id").rechunk()
    ay_frame = ay_frame.sort(["athlete_id", "year"]).rechunk()

    athlete_stats = pl.concat([
        aggregate_by_stratum(athlete_frame, "sex", ATHLETE_METRIC_COLS,
                             observational_unit="athlete"),
        aggregate_by_stratum(ay_frame, "sex", AY_METRIC_COLS, observational_unit="ay"),
    ])
    return {
        "descr_ride_metrics_per_ride": with_activity_id(per_ride, parts.activity_map()),
        "descr_corpus_totals": corpus_totals_long(per_ride),
        "descr_ride_metrics": aggregate_by_stratum(per_ride, "sex", RIDE_METRIC_COLS),
        "descr_athlete_characteristics_per_athlete": athlete_frame,
        "descr_ay_characteristics_per_ay": ay_frame,
        "descr_athlete_characteristics": athlete_stats,
    }
