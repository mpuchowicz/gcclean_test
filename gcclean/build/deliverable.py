"""Step 20g, the GCclean deliverable: per athlete, one parquet of every surviving ride's 1 Hz active window (power, power per kg, the companion channels raw with null where not recorded, the gap and live-pedalling marks), plus the athletes, athlete_years and activities tables, the manifest and the data dictionary, every count in it filled from this build."""

from __future__ import annotations

from pathlib import Path

import re
import numpy as np
import polars as pl
from gcclean.build.config import (
    MIN_WEIGHT_KG,
    MAX_WEIGHT_KG,
    CYCLING_LABELS_REVIEWED,
    LABEL_REVIEW_MIN_RIDES,
    NON_CYCLING_LABELS,
    FLOOR_MEAN_WKG,
    FLOOR_MMP_PROTECT_FRAC,
    HISTORICAL_MEAN_GATE_FRAC,
    MMP_REF_MIN_W,
    DATA_REGION_ANCHORS_S,
    DICT_DEFAULT_BODY_MASS_KG,
)
from gcclean.build.deliverable_checks import (
    GC_DATA_FLAG_KEY,
    PARTITION_SCHEMA,
    RIDE_META_COLUMNS,
    RIDE_META_FLOOR_COLUMNS,
    check_ride_meta_floor,
    normalize_sex,
)
from gcclean.build.active_window import WINDOW_OK
from gcclean.build.substrate_power import active_window_power, densify_and_crop
from gcclean.build.noncycling import (
    label_tally,
    normalize_sport_label,
    STATUS_BLANK,
    STATUS_KEEP,
    STATUS_UNREVIEWED,
    r_flag_rate,
    const_weight_athletes,
)
from gcclean.common import deposit_table


# The files this module's builders read and write. set_paths points them at one build's folders.
HMM_PATH = EXCLUDED_PATH = AY_PATH = BODY_MASS_PATH = Path()
ATHLETE_META_SRC = RIDE_META_SRC = LABEL_CONFLICT_SRC = Path()
GCCLEAN_DATA_PATH = ATHLETE_META_PATH = AY_META_PATH = RIDE_META_PATH = Path()


def set_paths(build: Path, data: Path) -> None:
    global HMM_PATH, EXCLUDED_PATH, AY_PATH, BODY_MASS_PATH
    global ATHLETE_META_SRC, RIDE_META_SRC, LABEL_CONFLICT_SRC
    global GCCLEAN_DATA_PATH, ATHLETE_META_PATH, AY_META_PATH, RIDE_META_PATH
    HMM_PATH = build / "hmm_annotations_gated.parquet"
    EXCLUDED_PATH = build / "excl" / "07_hmm_active.parquet"
    AY_PATH = build / "tk_ay" / "12_final_recheck.parquet"
    BODY_MASS_PATH = build / "ay_median_weights_step20f.parquet"
    ATHLETE_META_SRC = build / "athlete_json_metadata.parquet"
    RIDE_META_SRC = build / "ride_json_metrics.parquet"
    LABEL_CONFLICT_SRC = build / "label_conflict_duplicates.parquet"
    GCCLEAN_DATA_PATH = data
    ATHLETE_META_PATH = deposit_table(data, "athletes")
    AY_META_PATH = deposit_table(data, "athlete_years")
    RIDE_META_PATH = deposit_table(data, "activities")


DICT_DEFAULT_YOB = 2000
DICT_NEIGHBOUR_OFFSET = 1
DATA_DICTIONARY = """# GCclean dataset — data dictionary

One folder per table, in GoldenCheetah OpenData's layout. `timeseries/` is Hive-partitioned
by `athlete_id` (also kept as a column): each `timeseries/athlete_id=<uuid>/part.parquet` holds
one row per 1 Hz second of each ride's HMM active window (first to last live pedalling,
`time_s` rebased to 0 at the window's first second). The joinable companion tables are
`athletes/athletes.parquet`, `athlete_years/athlete_years.parquet`,
`activities/activities.parquet` and `manifest/manifest.parquet`.

Wall-clock time of a row: `start_time_utc + active_start_offset_s + time_s` (seconds), from
`activities`. A recording longer than 24 h is reduced to its 24 h window with the most work
before the active window is found (`duration_capped` in `activities`). The active window keeps
the stops between live runs: `is_live` marks the pedalled seconds, and Cut 1 counted a ride's
duration including stops (GoldenCheetah's recorded duration at screening, the window's span at
the final recount) and counted a ride as powered when its `data_flags` carry P; filter on
`is_live` for pedalled time. Channels recorded faster
than 1 Hz are averaged within each second; "raw" below means uncleaned, not unaveraged.

## timeseries (per-second)
| column | type | meaning |
|---|---|---|
| athlete_id, activity_id | String | activity key; `activity_id` is GoldenCheetah's file name for the ride (its local start time, without `.csv`) |
| year | Int64 | the ride's year (joins athlete_years) |
| time_s | Float32 | seconds from the active-window start; whole seconds at 1 Hz, stored as Float32 to match GoldenCheetah OpenData |
| power_w | Float32 | power, watts (recording gaps zero-filled — see is_gap) |
| power_wkg | Float32 | power_w / the AY's median body mass (`median_body_mass_kg` in athlete_years); always finite: the build stops with an error if a shipped AY has no usable body mass, and never fills one in |
| distance_m | Float32 | cumulative distance, metres (GoldenCheetah's km x 1000, 6 significant digits); **null** where not recorded, raw where present |
| hr_bpm | Float32 | heart rate; **null** where not recorded, raw where present |
| cadence_rpm | Float32 | cadence; **null** where not recorded, raw where present |
| altitude_m | Float32 | altitude (may be negative); **null** where not recorded, raw where present |
| is_gap | UInt8 (0/1) | 1 = this second was a recording gap (power zero-filled) |
| is_live | UInt8 (0/1) | 1 = HMM-classified live pedalling. **A model label, not a sensor fact.** |

> **MISSING DATA IS `null` — handle it explicitly.** Companion channels are polars
> `null` wherever the device recorded no value (a recording gap or an absent sensor),
> and the **raw** reading everywhere else — this dataset performs **no cleaning**. A
> `null` is honest absence, not a 0 and not a NaN. Do **not** assume 0; an aggregation
> such as `mean()` silently skips `null`, so filter or impute deliberately
> (`df.drop_nulls(<col>)` selects exactly the real readings). Present values are
> unjudged: `hr_bpm` may be 0, `altitude_m` may be negative, distances may be large.
> Validity screening (implausible values, absent-sensor 0s, birth-year/age sanity) is
> left to the user, by design.

## athletes — one row per athlete
`athlete_id`, `gender` (GCOD's raw value, as in GoldenCheetah OpenData), `yob`, `sex`
(GCclean's normalized male/female/unknown from `gender`). `yob` (**raw** year of birth as GCOD recorded
it — null only if GCOD had none; **not range-checked**, so implausible values like 0 or a
future year DO appear and the consumer must screen them). **Age = racing convention:
ride year − yob.** GCOD provides year-of-birth only. GoldenCheetah never fills the birth
date of a new profile, which then defaults to 1 January 2000. This build ships {n_yob_2000}
athletes with yob 2000 against {n_yob_1999} with 1999 and {n_yob_2001} with 2001, so
{yob2000_verdict}. A real 2000 birth cannot be told apart from an unset profile.

## athlete_years — one row per (athlete, year)
`athlete_id`, `year`, `n_rides_removed_cut4` and `n_rides_removed_cut5` (how many of the
athlete-year's rides Cut 4, the ceiling, and Cut 5, high volatility, removed: each removes the
ride setting a failing season best, repeatedly, until the athlete-year passes, with no cap;
filter on them to leave out heavily cleaned years), `median_body_mass_kg` (the per-AY median self-report, fixed once at Cut 0 and used
as the power_wkg divisor — an aggregate, not a measured weight). The self-report is the
weight in the athlete's GoldenCheetah profile, copied onto each ride, and GoldenCheetah
pre-fills a new profile with 75 kg. This build ships {n_ay_75} athlete-years at exactly 75.0 kg
against {n_ay_74} at 74.0 and {n_ay_76} at 76.0, so {kg75_verdict}. {n_ath_const75} shipped
athletes record 75.0 kg on every ride of their history whose GoldenCheetah summary carries a
power-duration profile (rides with no recorded weight are ignored, not counted against them). A default weight cannot be told apart
from a real 75 kg rider who never edits the profile.

## activities — one row per ride
`athlete_id`, `activity_id`, `start_time_utc` (the ride JSON's UTC start, timestamp[us, UTC]),
`utc_offset_minutes` (int16: `activity_id`, the local start time, minus `start_time_utc`),
`sport`, `data_flags`, `has_timeseries` (true for every shipped activity), `year` (the UTC
year of `start_time_utc`; a ride started near New Year can fall in the adjacent year of its
local `activity_id`), `active_start_offset_s` (int64: seconds from the recording's start to the
shipped window's first second), `duration_capped` (the recording exceeded 24 h and only its
max-work 24 h window was used), `json_mmp_confirm_status` (the ride's 1 Hz MMP against
GoldenCheetah's own MMP for it: `passed`, `diverged` or `unverifiable`; shipped as a flag, no
ride is removed on it), `date` (the ride JSON's date string as GCOD stores it),
`data_key_present`,
and the mean-power floor columns `active_mean_wkg`, `active_measured_s`, `floor_mmp_protected`,
`live_mean_frac_mmp1200`, `historical_pct_gate_cut` (described below).
`date`/`start_time_utc`/`sport` are **null** wherever the ride source lacked them (honest absence, like
the companion channels — do not assume present). A **blank string `""`** is different from
null: it is the empty value GoldenCheetah itself stored (an athlete who never set a sport
label). It is shipped as `""`, not converted. `data_flags` is **never null**: it is the
15-position string, or `""`. Two different things ship as `""`, and `data_key_present` (true /
false, never null) tells them apart: `true` means the ride's source record carries a channel
string, so a `""` is GoldenCheetah's own stored blank; `false` means the record has no `data`
key (or a JSON null there) and the build ships `""` for it. The columns themselves are always
present (the build stops with an error if the source omits them entirely).
This build ships {n_blank_sport} rides with `sport == ""` ({n_blank_or_ws_sport} with a
blank or whitespace-only label). Of the rides with `data_flags == ""`, {n_flags_absent_key}
have no channel string in the source (`data_key_present` false) and {n_flags_stored_blank} carry
GoldenCheetah's stored blank.

`sport` is the activity label as GoldenCheetah recorded it (set by the athlete or their
device; not normalized). The build removed every ride whose label, trimmed and lower-cased, is
on a declared list of {n_noncycling_labels} non-cycling labels (running, swimming, walking and
hiking, skiing and skating, rowing and ski ergometers, gym and other sports, multisport,
unspecified ergometers). Every label carried by {label_review_min_rides} or more rides in the raw
GoldenCheetah corpus was reviewed by its text; rarer labels were kept without review, and
some of them name another sport (for example "schwimmen"). In this build {n_unreviewed_shipped}
shipped rides ({pct_unreviewed_shipped}) carry such an unreviewed label. The rule reads the
label only, so running or another activity recorded under a cycling, blank or unreviewed label
is NOT detected and may remain (see `R` below). Duplicate detection also compared shipped rides
with the removed non-cycling rides: {n_conflict_shipped} shipped rides have a power curve identical
to a removed ride that carried a non-cycling label (by that label: {conflict_by_label}). They are
kept as cycling; the comparison covers only curves of enough points that are not constant.

A ride with **no JSON MMP** (GoldenCheetah's ride summary carries no power-duration profile)
does not mean the ride had no power: the per-second file can still carry power, and every
shipped ride's per-second power is what ships here. This build ships {n_no_json_mmp_shipped}
such rides.

`data_flags` is GoldenCheetah's raw channel-presence string for the ride, shipped
byte-for-byte and not interpreted by the build. Each of its 15 positions shows the channel's
letter when GoldenCheetah recorded that channel for the ride and `-` when it did not:
T time, D distance, S speed, P power, H heart rate, C cadence, N torque, A altitude,
G GPS latitude/longitude, L slope, W headwind, E temperature, V left/right balance,
O muscle oxygen (SmO2/tHb), R running dynamics (ground contact, vertical oscillation, run
cadence). The per-second files ship only time, distance, power, heart rate, cadence and
altitude; GPS coordinates are not shipped. Use the flags to make your own cuts, e.g.
indoor vs outdoor: a ride without `G` has no GPS track (often a trainer), but virtual-ride
software can supply GPS and altitude, so `G`/`A` alone do not prove a ride was outdoors.
An `R` flag can indicate running recorded under another label. This build ships {n_r_flag}
rides with `R` ({pct_r_flag} of {n_ride}): {n_r_flag_reviewed} under reviewed-keep labels,
{n_r_flag_blank} blank, {n_r_flag_unreviewed} unreviewed. The build does not remove them.
`R` is an incomplete detector: among the removed rides labelled `run` whose summary carries a
power-duration profile (the kind that could hide among shipped rides), {pct_r_in_runs} carry it
({pct_r_in_runs_all} of all removed `run` rides, most of which carry no power). These counts are therefore a lower
bound on running under other labels, not its size.
The flags describe GoldenCheetah's source file for the ride, not the shipped series: the
per-second data is trimmed to the active window, so a channel flagged present may be absent
from the shipped rows, and vice versa.

### Mean-power floor columns
The build removed a ride only if its average power over the active window was below
{floor_mean_wkg} W/kg of the athlete-year's body mass (recording-gap seconds left out,
seconds of coasting or stopping inside the window counted) AND its maximal mean power over that same window was not
within {floor_protect_pct} of the athlete-year's best at any of the {n_anchors} durations from
{anchor_min_s} s to {anchor_max_s} s. The athlete-year's best at a duration is the highest
active-window maximal mean power (recording-gap seconds as 0 W) among the athlete-year's rides the
activity model kept, before the floor removed any; efforts outside a ride's active window play no
part. A ride that sets or nearly sets that best, including a ride that is the only one of its
athlete-year long enough to reach a duration, is therefore kept however low its average.
`active_mean_wkg` is that average and `floor_mmp_protected` is true when the ride came within
{floor_protect_pct} of that best at some duration; neither is ever null, and every shipped ride either averages
at least {floor_mean_wkg} W/kg or is protected. `active_measured_s` is the number of
seconds with recorded power behind `active_mean_wkg` (the window's length minus its recording-gap
seconds); it is disclosed so a user can judge how well each average is supported, and the floor
applies no minimum to it. This build ships {n_kept_by_protection_shipped}
rides below {floor_mean_wkg} W/kg that are kept only by that protection; a ride kept this way
can still be mostly idle around one hard effort.
`live_mean_frac_mmp1200` and `historical_pct_gate_cut` give a stricter, optional quality filter
the build does not apply: remove a ride whose average over the seconds the model labelled as
live pedalling is below {historical_pct} of the athlete-year's 20-minute maximal mean power.
That average covers the model's live runs lying fully inside the active window (recording gaps
inside a run counted as 0 W), or the whole active window when no live run lies fully inside it.
`live_mean_frac_mmp1200` is that average divided by the 20-minute value; it is **null** when the
athlete-year has no 20-minute value of at least {mmp_ref_min_w} W ({n_no_mmp1200_ref_shipped}
shipped rides). `historical_pct_gate_cut` is true when that fraction is below {historical_pct},
null exactly where the fraction is null; the filter keeps every ride with a null fraction, so a
null here means "kept by the filter". This build ships {n_historical_cut_shipped} rides the filter
would remove (`historical_pct_gate_cut` true). Near-flat traces averaging above {floor_mean_wkg} W/kg are not
removed by the floor.

## manifest — one row per athlete
`n_rides`, `n_samples`, `total_duration_s` and `size_bytes` of that athlete's partition.
`part_sha256` is the SHA-256 of that athlete's `part.parquet` exactly as written; recompute it
to confirm a partition is the shipped one. `gcod_zip_sha256` is the SHA-256 of the
GoldenCheetah OpenData zip the partition was built from, so a partition can be traced to its
raw file.
"""


def build_survivor_frame() -> pl.DataFrame:
    hmm = (
        pl.read_parquet(HMM_PATH)
        .filter(~pl.col("skipped"))
        .select(["athlete_id", "year", "ride_idx", "active_start_s", "active_end_s", "live_runs"])
    )
    key = ["athlete_id", "year", "ride_idx"]
    n_dup = hmm.height - hmm.select(key).unique().height
    if n_dup:
        raise SystemExit(
            f"\n[step_20g] HALT: {HMM_PATH.name} has {n_dup} duplicate ride key(s) among HMM-kept rows -- building would double-count them. Deduplicate first.\n"
        )
    n_no_live = hmm.filter(
        pl.col("live_runs").is_null() | (pl.col("live_runs").list.len() == 0)
    ).height
    if n_no_live:
        raise SystemExit(
            f"\n[step_20g] HALT: {n_no_live} survivor ride(s) have null/empty live_runs but a non-skipped active window -- is_live would be all-zero (contradiction). Fix step_20d.\n"
        )
    excluded_keys = pl.read_parquet(EXCLUDED_PATH).select(key).unique()
    surviving_ay = (
        pl.read_parquet(AY_PATH)
        .filter(pl.col("status") == "surviving")
        .select(["athlete_id", "year"])
    )
    return (
        hmm.join(surviving_ay, on=["athlete_id", "year"], how="inner")
        .join(excluded_keys, on=key, how="anti")
        .sort(key)
    )


def _scatter_channel(secs, values, grid_len):
    s = np.asarray(secs, dtype=np.int64)
    v = np.asarray(values, dtype=np.float64)
    if s.shape != v.shape:
        raise ValueError(f"_scatter_channel: secs {s.shape} vs values {v.shape} length mismatch")
    if s.size and s.min() < 0:
        raise ValueError(f"_scatter_channel: a second index is negative ({int(s.min())})")
    grid = np.full(int(grid_len), np.nan, dtype=np.float64)
    finite = np.isfinite(v)
    grid[s[finite]] = v[finite]
    return grid


def _live_mask_from_runs(live_runs, n_crop):
    m = np.zeros(int(n_crop), dtype=bool)
    for run in live_runs or ():
        a, b = (int(run[0]), int(run[1]))
        if a < 0 or b > int(n_crop):
            raise ValueError(
                f"live_run [{a},{b}) out of the p_crop frame [0,{n_crop}) -- live_runs are not in the active-window crop frame (frame-determinism break)"
            )
        if b > a:
            m[a:b] = True
    return m


# The substrate channels each shipped ride is built from, in the order the builder reads them.
SUBSTRATE_CHANNELS = ("secs", "power", "km", "hr", "cad", "alt")


def new_partition_stats() -> dict:
    return {
        "n_rides": 0,
        "n_samples": 0,
        "total_duration_s": 0,
        "read_errors": 0,
        "empty_traces": 0,
        "envelope_errors": 0,
        # Per shipped ride: (year, ride_idx, the shipped window's first second in the
        # recording, whether the 24 h max-work crop shortened the recording).
        "windows": [],
    }


def athlete_partition_rides(athlete_id, athlete_rides, substrate_by_key, body_mass_by_ay, stats):
    """Yield one frame per shipped ride of the athlete's partition, in `athlete_rides` order, and
    count each ride in `stats` (new_partition_stats()). `substrate_by_key` maps (year, ride_idx)
    to the ride's substrate rows (a frame holding SUBSTRATE_CHANNELS). The partition is these
    frames in order; a caller writes them as they come, so a large athlete is never held whole."""
    for r in athlete_rides.iter_rows(named=True):
        year, ride_idx = (int(r["year"]), int(r["ride_idx"]))
        sp = substrate_by_key.get((year, ride_idx))
        if sp is None:
            stats["read_errors"] += 1
            continue
        secs, power, km, hr, cad, alt = (sp[c].to_numpy() for c in SUBSTRATE_CHANNELS)
        dr = densify_and_crop(secs, power)
        if dr is None or dr.p_crop.size == 0:
            stats["empty_traces"] += 1
            continue
        p_active, gap_active, a, b, win_status = active_window_power(
            dr, r["active_start_s"], r["active_end_s"]
        )
        if win_status != WINDOW_OK:
            stats["envelope_errors"] += 1
            continue
        n = p_active.size
        p_active = p_active.astype(np.float32, copy=False)
        gap_active = gap_active.astype(np.uint8, copy=False)
        bm = body_mass_by_ay.get((athlete_id, year))
        if bm is None or not MIN_WEIGHT_KG <= bm <= MAX_WEIGHT_KG:
            raise SystemExit(
                f"\n[step_20g] HALT: surviving AY ({athlete_id},{year}) reached deliverable build with body mass {bm!r} kg outside [{MIN_WEIGHT_KG},{MAX_WEIGHT_KG}]; the weight-present gate failed upstream. This is a pipeline-integrity break, not a value to fill.\n"
            )
        wkg = (p_active.astype(np.float64) / bm).astype(np.float32, copy=False)
        grid_len = dr.p_1hz.size

        def _chan(values):
            return _scatter_channel(secs, values, grid_len)[dr.crop_start : dr.crop_end][
                a:b
            ].astype(np.float32, copy=False)

        dist_a = _chan(km)
        hr_a = _chan(hr)
        cad_a = _chan(cad)
        alt_a = _chan(alt)
        live_a = _live_mask_from_runs(r["live_runs"], dr.p_crop.size)[a:b].astype(
            np.uint8, copy=False
        )
        if int(live_a.sum()) == 0:
            raise SystemExit(
                f"\n[step_20g] HALT: ride ({athlete_id},{year},{ride_idx}) has all-zero is_live across its active window [{a},{b}) -- its live_runs fall outside the window (step_20d/20g crop-frame mismatch). A contradiction for a survivor; fix, don't ship.\n"
            )
        # time_s ships as float32 (OpenData's type); whole seconds are exact up to 2**24.
        if n > 2**24:
            raise SystemExit(
                f"\n[step_20g] HALT: ride ({athlete_id},{year},{ride_idx}) has {n} seconds, "
                "beyond float32's exact whole seconds\n"
            )
        stats["windows"].append((int(year), int(ride_idx), int(dr.crop_start) + int(a),
                                 bool(dr.duration_capped)))
        stats["n_rides"] += 1
        stats["n_samples"] += n
        stats["total_duration_s"] += n
        yield pl.DataFrame(
            {
                "athlete_id": [athlete_id] * n,
                "year": np.full(n, year, dtype=np.int64),
                "ride_idx": np.full(n, ride_idx, dtype=np.int64),
                "time_s": np.arange(n, dtype=np.float32),
                "power_w": p_active,
                "power_wkg": wkg,
                "distance_km": dist_a,
                "hr_bpm": hr_a,
                "cadence_rpm": cad_a,
                "altitude_m": alt_a,
                "is_gap": gap_active,
                "is_live": live_a,
            },
            schema=PARTITION_SCHEMA,
        ).with_columns(
            [pl.col(c).fill_nan(None) for c in ("distance_km", "hr_bpm", "cadence_rpm", "altitude_m")]
        )


def _dedup_or_halt(df: pl.DataFrame, keys: list[str], table: str) -> pl.DataFrame:
    exact = df.unique()
    confl = exact.group_by(keys).len().filter(pl.col("len") > 1)
    if confl.height:
        ex = confl.join(exact, on=keys, how="inner").sort(keys).head(6).to_dicts()
        raise SystemExit(
            f"\n[step_20g] HALT: {table} source has {confl.height} key(s) with CONFLICTING values (differing rows for one {keys}); a silent dedup would ship an arbitrary pick as authoritative. Resolve the source conflict; e.g. {ex}\n"
        )
    return exact


def write_metadata_tables(survivors: pl.DataFrame, manifest: pl.DataFrame) -> dict:
    cohort_athletes = manifest.select("athlete_id").unique()
    _surv = survivors.join(cohort_athletes, on="athlete_id", how="inner")
    surv_ay = _surv.select(["athlete_id", "year"]).unique()
    surv_ride = _surv.select(["athlete_id", "year", "ride_idx"]).unique()
    src = _dedup_or_halt(
        pl.read_parquet(ATHLETE_META_SRC).select(["athlete_id", "gender", "yob"]),
        ["athlete_id"],
        "athlete_meta",
    )
    _no_src = cohort_athletes.join(src, on="athlete_id", how="anti")
    if _no_src.height:
        raise SystemExit(
            f"\n[step_20g] HALT: {_no_src.height} shipped athlete(s) have no row in {ATHLETE_META_SRC.name}; e.g. {_no_src.head(3).to_dicts()}. Rebuild the source.\n"
        )
    athlete_meta = (
        cohort_athletes.join(src, on="athlete_id", how="left")
        .with_columns(
            pl.col("gender")
            .map_elements(normalize_sex, return_dtype=pl.Utf8, skip_nulls=False)
            .alias("sex")
        )
        .select(["athlete_id", "sex", "yob"])
        .sort("athlete_id")
    )
    bm = pl.read_parquet(BODY_MASS_PATH)
    bm_col = "median_body_mass_kg" if "median_body_mass_kg" in bm.columns else "median_body_mass"
    bm_src = _dedup_or_halt(
        bm.select(["athlete_id", "year", bm_col]), ["athlete_id", "year"], "ay_meta"
    )
    _no_bm = surv_ay.join(bm_src, on=["athlete_id", "year"], how="anti")
    if _no_bm.height:
        raise SystemExit(
            f"\n[step_20g] HALT: {_no_bm.height} shipped AY(s) have no row in {BODY_MASS_PATH.name}; e.g. {_no_bm.head(3).to_dicts()}.\n"
        )
    ay_meta = (
        surv_ay.join(bm_src, on=["athlete_id", "year"], how="left")
        .rename({bm_col: "median_body_mass_kg"})
        .sort(["athlete_id", "year"])
    )
    rm = pl.read_parquet(RIDE_META_SRC)
    _missing = [c for c in (*RIDE_META_COLUMNS, "has_json_mmp") if c not in rm.columns]
    if _missing:
        raise SystemExit(
            f"\n[step_20g] HALT: ride metadata source {RIDE_META_SRC.name} lacks promised column(s) {_missing}; ride_meta must carry {list(RIDE_META_COLUMNS)} per the shipped data dictionary, and the dictionary counts need has_json_mmp. Fix the source (step_03), don't ship a dictionary-contradicting table.\n"
        )
    for c in ("data_key_present", "has_json_mmp"):
        if rm[c].dtype != pl.Boolean or rm[c].null_count():
            raise SystemExit(
                f"\n[step_20g] HALT: {RIDE_META_SRC.name}.{c} must be a non-null Boolean (dtype {rm[c].dtype}, {rm[c].null_count()} null)\n"
            )
    rm_cols = list(RIDE_META_COLUMNS)
    rm_src = _dedup_or_halt(
        rm.select(["athlete_id", "year", "ride_idx"] + rm_cols),
        ["athlete_id", "year", "ride_idx"],
        "ride_meta",
    )
    n_matched = surv_ride.join(rm_src, on=["athlete_id", "year", "ride_idx"], how="semi").height
    if n_matched != surv_ride.height:
        raise SystemExit(
            f"\n[step_20g] HALT: {surv_ride.height - n_matched} shipped ride(s) have no row in {RIDE_META_SRC.name}; their metadata would ship as null. Rebuild the source.\n"
        )
    floor = _dedup_or_halt(
        pl.read_parquet(
            HMM_PATH, columns=["athlete_id", "year", "ride_idx", *RIDE_META_FLOOR_COLUMNS]
        ),
        ["athlete_id", "year", "ride_idx"],
        "ride_meta floor columns",
    )
    ride_meta = (
        surv_ride.join(rm_src, on=["athlete_id", "year", "ride_idx"], how="left")
        .join(floor, on=["athlete_id", "year", "ride_idx"], how="left")
        .select(["athlete_id", "year", "ride_idx", *RIDE_META_COLUMNS, *RIDE_META_FLOOR_COLUMNS])
        .sort(["athlete_id", "year", "ride_idx"])
    )
    _floor_v = check_ride_meta_floor(ride_meta)
    if _floor_v:
        raise SystemExit(
            "\n[step_20g] HALT: shipped ride_meta floor columns:\n  " + "\n  ".join(_floor_v) + "\n"
        )
    GCCLEAN_DATA_PATH.mkdir(parents=True, exist_ok=True)
    athlete_meta.write_parquet(ATHLETE_META_PATH)
    ay_meta.write_parquet(AY_META_PATH)
    ride_meta.write_parquet(RIDE_META_PATH)
    r_pos = GC_DATA_FLAG_KEY.index("R")

    def _has_r(col: pl.Expr) -> pl.Expr:
        return (col.str.slice(r_pos, 1) == "R").fill_null(False)

    tally = label_tally(ride_meta, NON_CYCLING_LABELS, CYCLING_LABELS_REVIEWED)
    status = ride_meta.select(normalize_sport_label(pl.col("sport_type")).alias("label")).join(
        tally.select(["label", "review_status"]),
        on="label",
        how="left",
        nulls_equal=True,
        maintain_order="left",
    )["review_status"]
    if status.null_count() or status.len() != ride_meta.height:
        raise SystemExit(
            "\n[step_20g] HALT: label review status did not resolve for every shipped ride\n"
        )
    is_blank = status == STATUS_BLANK
    is_reviewed = status == STATUS_KEEP
    is_unreviewed = status == STATUS_UNREVIEWED
    has_r = ride_meta.select(_has_r(pl.col("gc_data_flags")))["gc_data_flags"]
    n_r_flag = int(has_r.sum())
    with_mmp = rm.filter(pl.col("has_json_mmp"))
    rrate_mmp, rrate_all = (r_flag_rate(with_mmp), r_flag_rate(rm))
    r_in_runs, r_in_runs_all = (rrate_mmp["rate_all"], rrate_all["rate_all"])
    with_mmp_shipped_ath = with_mmp.join(cohort_athletes, on="athlete_id", how="semi")
    const75 = const_weight_athletes(with_mmp_shipped_ath, DICT_DEFAULT_BODY_MASS_KG)
    n_no_json_mmp_shipped = ride_meta.join(
        rm.filter(~pl.col("has_json_mmp")).select(["athlete_id", "year", "ride_idx"]),
        on=["athlete_id", "year", "ride_idx"],
        how="semi",
    ).height
    if not LABEL_CONFLICT_SRC.exists():
        raise SystemExit(f"[step_20g] HALT: {LABEL_CONFLICT_SRC.name} missing (step_03b record)")
    conflict = pl.read_parquet(LABEL_CONFLICT_SRC).join(
        surv_ride, on=["athlete_id", "year", "ride_idx"], how="semi"
    )
    conflict_by = (
        conflict.select(normalize_sport_label(pl.col("sport_type_noncycling")).alias("l"))
        .group_by("l")
        .len()
        .sort(["len", "l"], descending=[True, False])
    )
    conflict_by_label = ", ".join((f"{l} {n}" for l, n in conflict_by.iter_rows())) or "none"
    flags = ride_meta["gc_data_flags"]
    blank_flags = (flags == "").fill_null(False)
    ride_stats = {
        "n_blank_sport": int((ride_meta["sport_type"] == "").fill_null(False).sum()),
        "n_blank_or_ws_sport": int(is_blank.sum()),
        "n_flags_absent_key": int((blank_flags & ~ride_meta["data_key_present"]).sum()),
        "n_flags_stored_blank": int((blank_flags & ride_meta["data_key_present"]).sum()),
        "n_null_flags": int(flags.null_count()),
        "n_no_json_mmp_shipped": n_no_json_mmp_shipped,
        "n_r_flag": n_r_flag,
        "n_r_flag_reviewed": int((has_r & is_reviewed).sum()),
        "n_r_flag_blank": int((has_r & is_blank).sum()),
        "n_r_flag_unreviewed": int((has_r & is_unreviewed).sum()),
        "n_unreviewed_shipped": int(is_unreviewed.sum()),
    }
    bmv = ay_meta["median_body_mass_kg"]
    yob = athlete_meta["yob"]
    tokens = {
        **ride_stats,
        "n_ride": ride_meta.height,
        "pct_r_flag": f"{100 * n_r_flag / max(ride_meta.height, 1):.2f}%",
        "pct_unreviewed_shipped": f"{100 * ride_stats['n_unreviewed_shipped'] / max(ride_meta.height, 1):.2f}%",
        "pct_r_in_runs": "n/a" if r_in_runs is None else f"{100 * r_in_runs:.1f}%",
        "pct_r_in_runs_all": "n/a" if r_in_runs_all is None else f"{100 * r_in_runs_all:.1f}%",
        "n_conflict_shipped": conflict.select(["athlete_id", "year", "ride_idx"]).unique().height,
        "conflict_by_label": conflict_by_label,
        "n_noncycling_labels": len(NON_CYCLING_LABELS),
        "floor_mean_wkg": f"{FLOOR_MEAN_WKG:g}",
        "floor_protect_pct": f"{100 * FLOOR_MMP_PROTECT_FRAC:g}%",
        "historical_pct": f"{100 * HISTORICAL_MEAN_GATE_FRAC:g}%",
        "mmp_ref_min_w": f"{MMP_REF_MIN_W:g}",
        "n_anchors": f"{len(DATA_REGION_ANCHORS_S)}",
        "anchor_min_s": f"{min(DATA_REGION_ANCHORS_S)}",
        "anchor_max_s": f"{max(DATA_REGION_ANCHORS_S)}",
        "n_kept_by_protection_shipped": int(
            ride_meta.filter(
                (pl.col("active_mean_wkg") < FLOOR_MEAN_WKG) & pl.col("floor_mmp_protected")
            ).height
        ),
        "n_historical_cut_shipped": int(
            ride_meta["historical_pct_gate_cut"].fill_null(False).sum()
        ),
        "n_no_mmp1200_ref_shipped": int(ride_meta["live_mean_frac_mmp1200"].null_count()),
        "label_review_min_rides": LABEL_REVIEW_MIN_RIDES,
        "n_ay_75": int((bmv == DICT_DEFAULT_BODY_MASS_KG).sum()),
        "n_ay_74": int((bmv == DICT_DEFAULT_BODY_MASS_KG - DICT_NEIGHBOUR_OFFSET).sum()),
        "n_ay_76": int((bmv == DICT_DEFAULT_BODY_MASS_KG + DICT_NEIGHBOUR_OFFSET).sum()),
        "n_ath_const75": athlete_meta.join(const75, on="athlete_id", how="semi").height,
        "n_yob_2000": int((yob == DICT_DEFAULT_YOB).sum()),
        "n_yob_1999": int((yob == DICT_DEFAULT_YOB - DICT_NEIGHBOUR_OFFSET).sum()),
        "n_yob_2001": int((yob == DICT_DEFAULT_YOB + DICT_NEIGHBOUR_OFFSET).sum()),
    }
    tokens["yob2000_verdict"] = (
        "**2000 is over-represented**, consistent with unset profiles"
        if tokens["n_yob_2000"] > max(tokens["n_yob_1999"], tokens["n_yob_2001"])
        else "2000 is not over-represented in this build"
    )
    tokens["kg75_verdict"] = (
        "**75.0 kg is over-represented**, consistent with the default value"
        if tokens["n_ay_75"] > max(tokens["n_ay_74"], tokens["n_ay_76"])
        else "75.0 kg is not over-represented in this build"
    )
    dictionary = DATA_DICTIONARY
    for k, v in tokens.items():
        dictionary = dictionary.replace("{" + k + "}", f"{v:,}" if isinstance(v, int) else v)
    _unfilled = re.findall("\\{[a-z_0-9]+\\}", dictionary)
    if _unfilled:
        raise SystemExit(f"\n[step_20g] HALT: data dictionary has unfilled token(s) {_unfilled}\n")
    ride_stats.update(
        {
            k: tokens[k]
            for k in (
                "n_ay_75",
                "n_ath_const75",
                "n_yob_2000",
                "n_kept_by_protection_shipped",
                "n_historical_cut_shipped",
                "n_no_mmp1200_ref_shipped",
            )
        }
    )
    ride_stats["dictionary_populations"] = {
        "r_rate_run_rides_with_json_mmp": {"n": rrate_mmp["n_all"], "n_r": rrate_mmp["n_r_all"]},
        "r_rate_run_rides_all": {"n": rrate_all["n_all"], "n_r": rrate_all["n_r_all"]},
        "const75_rides_with_json_mmp_shipped_athletes": with_mmp_shipped_ath.height,
    }
    (GCCLEAN_DATA_PATH / "data_dictionary.md").write_text(dictionary, encoding="utf-8")
    sex_dist = {
        r["sex"]: r["len"] for r in athlete_meta.group_by("sex").len().iter_rows(named=True)
    }
    return {
        "n_athletes": athlete_meta.height,
        "n_ay": ay_meta.height,
        "n_ride": ride_meta.height,
        "sex_dist": sex_dist,
        "n_null_yob": athlete_meta.filter(pl.col("yob").is_null()).height,
        "n_null_body_mass": ay_meta.filter(pl.col("median_body_mass_kg").is_null()).height,
        "n_null_date": ride_meta.filter(pl.col("date").is_null()).height
        if "date" in ride_meta.columns
        else None,
        "n_null_sport": ride_meta.filter(pl.col("sport_type").is_null()).height
        if "sport_type" in ride_meta.columns
        else None,
        **ride_stats,
    }
