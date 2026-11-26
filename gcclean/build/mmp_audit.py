"""Step 12: MMP from the 1 Hz substrate for every live ride (the MMP of record), the artifact features at each ride's peak, the season MMP, and a comparison with Golden Cheetah's own JSON MMP. The comparison is reported and cuts nothing."""

from __future__ import annotations

from pathlib import Path

import polars as pl

from gcclean.build.config import (
    MAX_WEIGHT_KG,
    MAX_WORKOUT_GRID_S,
    MIN_WEIGHT_KG,
    SCREENING_DURATIONS_S,
    SPIKE_DURATIONS_S,
)
from gcclean.build.flattop import cluster_features, peak_isolation
from gcclean.build.mmp_from_csv import compute_mmp
from gcclean.build.resample import densify_from_substrate
from gcclean.build.season_mmp import recompute_season_mmp_9
from gcclean.build.substrate import KEY_COLUMNS


RIDE_KEY = ["athlete_id", "year", "ride_idx"]
ALL_DURATIONS = sorted(set(SCREENING_DURATIONS_S) | set(SPIKE_DURATIONS_S))
REL_TOLERANCE = 0.01
from gcclean.build.config import LOW_POWER_FLOOR_W  # noqa: E402
DEPOSIT_SCHEMA = {
    "athlete_id": pl.Utf8,
    "year": pl.Int64,
    "ride_idx": pl.Int64,
    "mmp_9_w": pl.List(pl.Float64),
    "mmp_spike_w": pl.List(pl.Float64),
    "flat_run_s": pl.Int64,
    "flat_peak_w": pl.Float64,
    "spike_iso": pl.Float64,
    "exc_support": pl.Float64,
    "n_ramp": pl.Int64,
    "exc_len": pl.Int64,
    "substrate_span_s": pl.Int64,
}
RIDE_REPORT_SCHEMA = {
    "athlete_id": pl.Utf8,
    "year": pl.Int64,
    "ride_idx": pl.Int64,
    "n_points": pl.Int64,
    "n_passing": pl.Int64,
    "n_failing": pl.Int64,
    "confirm_status": pl.Utf8,
    "diverging_durations": pl.Utf8,
    "n_points_ay": pl.Int64,
    "ay_confirm_rate": pl.Float64,
}


def compute_gc_comparand_mmp_9(metrics: pl.DataFrame, mmp_path: Path) -> pl.DataFrame:
    import pyarrow.parquet as pq
    from gcclean.build.gc_comparand import gc_comparand_mmp

    pf = pq.ParquetFile(mmp_path)
    cols = ["athlete_id", "year", "ride_idx", "power_mmp_w", "power_mmp_durations_s"]
    parts = [
        gc_comparand_mmp(
            metrics, pl.from_arrow(pf.read_row_group(i, columns=cols)), SCREENING_DURATIONS_S
        )
        for i in range(pf.num_row_groups)
    ]
    if not parts:
        raise AssertionError(f"compute_gc_comparand_mmp_9: {mmp_path} has no row groups")
    out = pl.concat(parts, how="vertical").rename({"gc_mmp": "mmp_9_w"})
    n_dup = out.height - out.select(["athlete_id", "year", "ride_idx"]).n_unique()
    if n_dup:
        raise AssertionError(
            f"compute_gc_comparand_mmp_9: {n_dup} duplicate ride key(s) in {mmp_path} -- confirm_against_json would mis-index them"
        )
    return out


def _explode_mmp(df: pl.DataFrame, value_name: str) -> pl.DataFrame:
    return (
        df.select(KEY_COLUMNS + ["mmp_9_w"])
        .explode("mmp_9_w")
        .with_columns(pl.int_range(pl.len()).over(KEY_COLUMNS).alias("d_idx"))
        .rename({"mmp_9_w": value_name})
    )


def confirm_against_json(deposit: pl.DataFrame, ride_json_mmp_9: pl.DataFrame) -> pl.DataFrame:
    dur_map = pl.DataFrame(
        {
            "d_idx": list(range(len(SCREENING_DURATIONS_S))),
            "duration_s": [int(d) for d in SCREENING_DURATIONS_S],
        },
        schema={"d_idx": pl.Int64, "duration_s": pl.Int64},
    )
    pq = _explode_mmp(deposit, "parquet_mmp")
    js = _explode_mmp(
        deposit.select(KEY_COLUMNS).join(
            ride_json_mmp_9.select(KEY_COLUMNS + ["mmp_9_w"]), on=KEY_COLUMNS, how="left"
        ),
        "json_mmp",
    )
    pts = pq.join(js, on=KEY_COLUMNS + ["d_idx"], how="left").join(dur_map, on="d_idx", how="left")
    pts = pts.with_columns(
        pl.when(pl.col("json_mmp").is_null() | pl.col("parquet_mmp").is_null())
        .then(pl.lit("skipped"))
        .when(pl.max_horizontal("parquet_mmp", "json_mmp") < LOW_POWER_FLOOR_W)
        .then(pl.lit("skipped"))
        .when(
            (pl.col("parquet_mmp") - pl.col("json_mmp")).abs() / pl.col("json_mmp") <= REL_TOLERANCE
        )
        .then(pl.lit("confirmed"))
        .otherwise(pl.lit("diverging"))
        .alias("status")
    )
    pts = pts.with_columns(
        [
            pl.col("status").is_in(["confirmed", "diverging"]).alias("_counted"),
            (pl.col("status") == "confirmed").alias("_ok"),
            (pl.col("status") == "diverging").alias("_div"),
        ]
    )
    ride = (
        pts.group_by(KEY_COLUMNS)
        .agg(
            [
                pl.col("_counted").sum().cast(pl.Int64).alias("n_points"),
                pl.col("_ok").sum().cast(pl.Int64).alias("n_passing"),
                pl.col("_div").sum().cast(pl.Int64).alias("n_failing"),
                pl.col("duration_s")
                .filter(pl.col("_div"))
                .sort()
                .cast(pl.Utf8)
                .str.join(",")
                .alias("diverging_durations"),
            ]
        )
        .with_columns(
            pl.when(pl.col("n_points") == 0)
            .then(pl.lit("unverifiable"))
            .when(pl.col("n_failing") == 0)
            .then(pl.lit("passed"))
            .otherwise(pl.lit("diverged"))
            .alias("confirm_status")
        )
    )
    ay = (
        ride.group_by(["athlete_id", "year"])
        .agg(
            [
                pl.col("n_points").sum().alias("n_points_ay"),
                pl.col("n_passing").sum().alias("_pass_ay"),
            ]
        )
        .with_columns(
            pl.when(pl.col("n_points_ay") == 0)
            .then(None)
            .otherwise(pl.col("_pass_ay") / pl.col("n_points_ay"))
            .alias("ay_confirm_rate")
        )
        .select(["athlete_id", "year", "n_points_ay", "ay_confirm_rate"])
    )
    return ride.join(ay, on=["athlete_id", "year"], how="left").select(
        list(RIDE_REPORT_SCHEMA.keys())
    )


OVER_CAP_SCHEMA = {
    "athlete_id": pl.Utf8,
    "year": pl.Int64,
    "ride_idx": pl.Int64,
    "substrate_span_s": pl.Int64,
}


def compute_parquet_mmp(root: Path, keys: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """MMP and artifact features for every live ride. A ride whose substrate spans more than
    MAX_WORKOUT_GRID_S (a clock jump inside the recording) is excluded here and returned
    separately; step 06 records it as timestamp_span_over_cap."""
    from gcclean.build.substrate import read_rides
    from gcclean.common import halt

    rows, over_cap = [], []
    for (athlete_id, year, ride_idx), frame in read_rides(root, keys, ["secs", "power"]):
        secs = frame["secs"]
        m = secs.max() if secs.len() > 0 else None
        span = int(m) + 1 if m is not None else 0
        if span == 0:
            halt(f"{athlete_id}/{year}/{ride_idx}: a live ride with an empty substrate")
        if span > MAX_WORKOUT_GRID_S:
            over_cap.append(
                {
                    "athlete_id": athlete_id,
                    "year": year,
                    "ride_idx": ride_idx,
                    "substrate_span_s": span,
                }
            )
            continue
        mmp = compute_mmp(secs, frame["power"], span, ALL_DURATIONS)
        p_dense = densify_from_substrate(secs.to_numpy(), frame["power"].to_numpy())
        spike_iso, flat_run, flat_peak = peak_isolation(p_dense)
        exc_support, n_ramp, exc_len = cluster_features(p_dense)
        rows.append(
            {
                "athlete_id": athlete_id,
                "year": year,
                "ride_idx": ride_idx,
                "mmp_9_w": [mmp.get(D) for D in SCREENING_DURATIONS_S],
                "mmp_spike_w": [mmp.get(D) for D in SPIKE_DURATIONS_S],
                "flat_run_s": int(flat_run),
                "flat_peak_w": float(flat_peak),
                "spike_iso": float(spike_iso),
                "exc_support": float(exc_support),
                "n_ramp": int(n_ramp),
                "exc_len": int(exc_len),
                "substrate_span_s": int(span),
            }
        )
    return (
        pl.DataFrame(rows, schema=DEPOSIT_SCHEMA),
        pl.DataFrame(over_cap, schema=OVER_CAP_SCHEMA),
    )


def mmp_audit(out: Path, ay: pl.DataFrame, ledger: pl.DataFrame) -> dict:
    """Step 12. Writes ride_mmp_9_parquet, fingerprint_audit_report and season_mmp_9_parquet.
    Returns the deposit and the over-cap rides."""
    from gcclean.build.substrate import live_ride_keys
    from gcclean.common import halt

    keys = live_ride_keys(out, ay, ledger)
    deposit, over_cap = compute_parquet_mmp(out / "gcworking", keys)
    # Rows follow the substrate read order; sorted for a fixed order.
    deposit = deposit.sort(RIDE_KEY)
    deposit.write_parquet(out / "ride_mmp_9_parquet.parquet")
    # The rides excluded here; step 06 records them as timestamp_span_over_cap.
    over_cap = over_cap.sort(RIDE_KEY)
    over_cap.write_parquet(out / "timestamp_span_over_cap_rides.parquet")
    gc = compute_gc_comparand_mmp_9(
        pl.read_parquet(out / "ride_json_metrics.parquet"), out / "ride_json_power_mmp.parquet"
    )
    report = confirm_against_json(deposit, gc).sort(RIDE_KEY)
    report.write_parquet(out / "fingerprint_audit_report.parquet")
    surviving = ay.filter(pl.col("status") == "surviving").select(["athlete_id", "year"])
    from gcclean.build.cut0_body_mass import load_body_mass

    body_mass = load_body_mass(out)
    season = recompute_season_mmp_9(
        deposit.select(RIDE_KEY + ["mmp_9_w"]),
        ledger.select(RIDE_KEY).unique(),
        surviving,
        body_mass,
        min_body_mass_kg=float(MIN_WEIGHT_KG),
        max_body_mass_kg=float(MAX_WEIGHT_KG),
    )
    if season.filter(pl.col("body_mass_status") != "plausible").height:
        halt("a surviving athlete-year has no plausible body mass at step 12")
    season = season.sort(["athlete_id", "year"])
    season.write_parquet(out / "season_mmp_9_parquet.parquet")
    print(
        f"step 12: MMP for {deposit.height} rides ({over_cap.height} over "
        f"MAX_WORKOUT_GRID_S excluded at source); season MMP for {season.height} athlete-years"
    )
    return {"deposit": deposit, "over_cap": over_cap, "season": season}
