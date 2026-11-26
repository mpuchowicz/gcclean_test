"""Pairing each JSON ride with its CSV file in the zip. The CSV is named by the ride's local start time and the JSON date is in another clock, so a candidate CSV must start on the same second, within a day, at a whole-quarter-hour offset inside the civil range UTC-12 to UTC+14. A ride with several candidates takes the one whose offset matches its neighbours' (within 1 h for daylight saving). When two rides claim one CSV, the CSV's MMP is compared with each ride's JSON MMP and the claim is awarded only to a clear winner; the others are excluded with the reason."""

from __future__ import annotations

import zipfile
from datetime import datetime
from pathlib import Path

import polars as pl


OFFSET_GRID_MINUTES = 15
CIVIL_OFFSET_MIN = -12.0
CIVIL_OFFSET_MAX = 14.0
DST_TOL_HOURS = 1.0
PAIRED_SCHEMA = {
    "athlete_id": pl.Utf8,
    "year": pl.Int64,
    "ride_idx": pl.Int64,
    "csv_filename": pl.Utf8,
    "utc_offset_hours": pl.Float64,
}
UNPAIRED_SCHEMA = {
    "athlete_id": pl.Utf8,
    "year": pl.Int64,
    "ride_idx": pl.Int64,
    "details": pl.Utf8,
}


class PairingError(RuntimeError):
    pass


def parse_json_datetime(date_str: str) -> datetime:
    return datetime.strptime(date_str[:19], "%Y/%m/%d %H:%M:%S")


def parse_csv_datetime(csv_name: str) -> datetime:
    return datetime.strptime(Path(csv_name).stem, "%Y_%m_%d_%H_%M_%S")


def list_csvs(zip_path: Path) -> list[str]:
    if not zip_path.exists():
        raise PairingError(
            f"source zip MISSING for an athlete with live rides: {zip_path} -- the anchor and the storage disagree; re-anchor (step_01) before pairing. Refusing to disposition these rides unpaired."
        )
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            return [n for n in zf.namelist() if n.endswith(".csv")]
    except zipfile.BadZipFile as e:
        raise PairingError(
            f"source zip UNREADABLE (BadZipFile) for an athlete with live rides: {zip_path} -- source corruption is a halt, never a unpaired disposition."
        ) from e


def pair_athlete(
    rides_df: pl.DataFrame, csv_names: list[str]
) -> tuple[list[dict], list[dict], int]:
    csvs = []
    n_csv_names_unparseable = 0
    for name in csv_names:
        try:
            dt = parse_csv_datetime(name)
        except ValueError:
            n_csv_names_unparseable += 1
            continue
        csvs.append({"name": name, "dt": dt})
    ride_records = []
    for row in rides_df.iter_rows(named=True):
        date_str = row["date"]
        try:
            j_dt = parse_json_datetime(date_str)
        except (ValueError, TypeError):
            ride_records.append(
                {"row": row, "j_dt": None, "candidates": [], "date_unparseable": True}
            )
            continue
        j_sec = j_dt.second
        candidates = []
        for c in csvs:
            if c["dt"].second != j_sec:
                continue
            if abs((c["dt"].date() - j_dt.date()).days) > 1:
                continue
            delta_s = (c["dt"] - j_dt).total_seconds()
            if delta_s % (OFFSET_GRID_MINUTES * 60) != 0:
                continue
            delta_hours = delta_s / 3600.0
            if delta_hours < CIVIL_OFFSET_MIN or delta_hours > CIVIL_OFFSET_MAX:
                continue
            candidates.append({"name": c["name"], "delta_hours": delta_hours})
        ride_records.append({"row": row, "j_dt": j_dt, "candidates": candidates})
    paired, ambiguous, orphan = ([], [], [])
    for idx, rec in enumerate(ride_records):
        n = len(rec["candidates"])
        if n == 1:
            c = rec["candidates"][0]
            paired.append(
                {
                    "row": rec["row"],
                    "j_dt": rec["j_dt"],
                    "csv_name": c["name"],
                    "delta_hours": c["delta_hours"],
                }
            )
        elif n == 0:
            orphan.append(idx)
        else:
            ambiguous.append(idx)
    paired_sorted = sorted([p for p in paired if p["j_dt"] is not None], key=lambda p: p["j_dt"])
    no_matching_offset, collision = ([], [])
    for idx in ambiguous:
        rec = ride_records[idx]
        j_dt = rec["j_dt"]
        if j_dt is None or not paired_sorted:
            no_matching_offset.append(idx)
            continue
        before = after = None
        for p in paired_sorted:
            if p["j_dt"] <= j_dt:
                before = p
            elif after is None:
                after = p
                break
        ref_deltas = [x["delta_hours"] for x in (before, after) if x is not None]
        if not ref_deltas:
            no_matching_offset.append(idx)
            continue
        matching = [
            c
            for c in rec["candidates"]
            if any((abs(c["delta_hours"] - rd) <= DST_TOL_HOURS for rd in ref_deltas))
        ]
        if len(matching) == 0:
            no_matching_offset.append(idx)
        elif len(matching) == 1:
            c = matching[0]
            paired.append(
                {
                    "row": rec["row"],
                    "j_dt": j_dt,
                    "csv_name": c["name"],
                    "delta_hours": c["delta_hours"],
                }
            )
        else:
            collision.append(idx)
    paired_rows = [
        {
            "athlete_id": p["row"]["athlete_id"],
            "year": p["row"]["year"],
            "ride_idx": p["row"]["ride_idx"],
            "csv_filename": p["csv_name"],
            "utc_offset_hours": p["delta_hours"],
        }
        for p in paired
    ]
    unpaired_rows = []
    for idx_list, detail in (
        (orphan, "no_candidate"),
        (no_matching_offset, "no_matching_offset"),
        (collision, "ambiguous_collision"),
    ):
        for idx in idx_list:
            rec = ride_records[idx]
            r = rec["row"]
            unpaired_rows.append(
                {
                    "athlete_id": r["athlete_id"],
                    "year": r["year"],
                    "ride_idx": r["ride_idx"],
                    "details": "json_date_unparseable" if rec.get("date_unparseable") else detail,
                }
            )
    return (paired_rows, unpaired_rows, n_csv_names_unparseable)


def pair_all_athletes(
    rides_to_pair: pl.DataFrame, storage_path: Path
) -> tuple[pl.DataFrame, pl.DataFrame, dict]:
    athletes = sorted(rides_to_pair["athlete_id"].unique().to_list())
    print(
        f"Pairing JSON rides to CSVs for {len(athletes)} athletes (namelist pass, no decompression)...",
        flush=True,
    )
    all_paired, all_unpaired = ([], [])
    n_unparseable_csv_names = 0
    for i, athlete_id in enumerate(athletes):
        athlete_rides = rides_to_pair.filter(pl.col("athlete_id") == athlete_id)
        paired, unpaired, n_bad_names = pair_athlete(
            athlete_rides, list_csvs(storage_path / f"{athlete_id}.zip")
        )
        all_paired.extend(paired)
        all_unpaired.extend(unpaired)
        n_unparseable_csv_names += n_bad_names
        if (i + 1) % 200 == 0:
            print(f"  {i + 1}/{len(athletes)} athletes paired", flush=True)
    n_date_unparseable = sum((1 for u in all_unpaired if u["details"] == "json_date_unparseable"))
    print(
        f"Pairing complete: paired={len(all_paired)} unpaired={len(all_unpaired)} (unparseable csv names={n_unparseable_csv_names}, unparseable json dates={n_date_unparseable})",
        flush=True,
    )
    paired_df = (
        pl.DataFrame(all_paired, schema=PAIRED_SCHEMA)
        if all_paired
        else pl.DataFrame(schema=PAIRED_SCHEMA)
    )
    unpaired_df = (
        pl.DataFrame(all_unpaired, schema=UNPAIRED_SCHEMA)
        if all_unpaired
        else pl.DataFrame(schema=UNPAIRED_SCHEMA)
    )
    stats = {
        "n_paired": len(all_paired),
        "n_unpaired": len(all_unpaired),
        "n_unparseable_csv_names": n_unparseable_csv_names,
        "n_date_unparseable": n_date_unparseable,
    }
    return (paired_df, unpaired_df, stats)


def check_pairing_uniqueness(paired: pl.DataFrame) -> None:
    dup = paired.group_by(["athlete_id", "csv_filename"]).len().filter(pl.col("len") > 1)
    if dup.height:
        raise PairingError(
            f"pairing uniqueness violated AFTER confirm-or-cut: {dup.height} (athlete, csv) pair(s) still matched by multiple rides; e.g. {dup.head(5).to_dicts()} -- resolve_collisions should have cut these; a residual collision is a resolver bug, not a pairing choice"
        )


RIDE_KEY = ["athlete_id", "year", "ride_idx"]


def gc_mmp_9_map(metrics: pl.DataFrame, raw_mmp: pl.DataFrame, durations: list[int]) -> dict:
    from gcclean.build.gc_comparand import gc_comparand_mmp

    df = gc_comparand_mmp(metrics, raw_mmp, durations)
    return {
        (r["athlete_id"], r["year"], r["ride_idx"]): r["gc_mmp"] for r in df.iter_rows(named=True)
    }


MISFIT_OK = "ok"
MISFIT_NO_DURATION = "no_duration"
MISFIT_NO_CSV_MMP = "no_csv_mmp"
MISFIT_NO_EVALUABLE = "no_evaluable_duration"
MISFIT_REFERENCE_NONPOSITIVE = "reference_nonpositive"
MISFIT_REFERENCE_BELOW_FLOOR = "reference_below_floor"
MISFIT_NONFINITE = "nonfinite_misfit"
NAMED_UNSCORABLE = (
    MISFIT_REFERENCE_NONPOSITIVE,
    MISFIT_REFERENCE_BELOW_FLOOR,
    MISFIT_NONFINITE,
)


def _candidate_misfit(secs, power, wt, gc_mmp, durations):
    import math
    import statistics
    from gcclean.build.config import LOW_POWER_FLOOR_W, PAIRING_LONG_DURATION_S
    from gcclean.build.config import MAX_WORKOUT_GRID_S
    from gcclean.build.mmp_from_csv import compute_mmp, power_bins
    from gcclean.common import halt

    if wt is None or wt != wt or wt <= 0:
        return (None, 0, 0, MISFIT_NO_DURATION)
    if wt > MAX_WORKOUT_GRID_S:
        halt(f"a contested ride lasts {wt} s, over MAX_WORKOUT_GRID_S; no rule covers it")
    # The CSV has no finite power over the ride: there is no curve to score the claim with.
    if power_bins(secs, power, int(wt)).height == 0:
        return (None, 0, 0, MISFIT_NO_CSV_MMP)
    m = compute_mmp(secs, power, int(wt), durations)
    rels, n_long = ([], 0)
    for i, D in enumerate(durations):
        cv = m.get(D)
        jv = gc_mmp[i] if gc_mmp is not None and i < len(gc_mmp) else None
        if cv is None or jv is None:
            continue
        if not (math.isfinite(cv) and math.isfinite(jv)):
            return (None, 0, 0, MISFIT_NONFINITE)
        if jv < LOW_POWER_FLOOR_W:
            if cv < LOW_POWER_FLOOR_W:
                continue
            return (
                None,
                0,
                0,
                MISFIT_REFERENCE_NONPOSITIVE if jv <= 0 else MISFIT_REFERENCE_BELOW_FLOOR,
            )
        rels.append(abs(cv - jv) / jv)
        if D >= PAIRING_LONG_DURATION_S:
            n_long += 1
    if not rels:
        return (None, 0, 0, MISFIT_NO_EVALUABLE)
    med = statistics.median(rels)
    if not math.isfinite(med):
        return (None, 0, 0, MISFIT_NONFINITE)
    return (med, len(rels), n_long, MISFIT_OK)


def _scorable(v) -> bool:
    import math

    m = v[0]
    if (
        m is None
        or isinstance(m, bool)
        or (not isinstance(m, (int, float)))
        or (not math.isfinite(m))
    ):
        return False
    return len(v) <= 3 or v[3] == MISFIT_OK


def _award_collision(misfits_by_ride: dict):
    import math
    from gcclean.build.config import (
        PAIRING_MARGIN_ABS,
        PAIRING_MARGIN_MULT,
        PAIRING_MIN_EVAL_DURATIONS,
    )

    valid = {k: v for k, v in misfits_by_ride.items() if _scorable(v)}
    if not valid:
        present = {v[3] for v in misfits_by_ride.values() if len(v) > 3}
        if any(
            (
                isinstance(v[0], float) and (not math.isfinite(v[0]))
                for v in misfits_by_ride.values()
            )
        ):
            present.add(MISFIT_NONFINITE)
        for status in NAMED_UNSCORABLE:
            if status in present:
                return (None, status)
        return (None, "no_usable_mmp")
    # Equal scores are ordered by ride, so the reason recorded for a tie never depends on
    # the order the claims were read in.
    ranked = sorted(valid.items(), key=lambda kv: (kv[1][0], kv[0]))
    best_key, (m_best, n_eval, n_long) = (ranked[0][0], ranked[0][1][:3])
    has_runner_up = len(ranked) > 1
    m_2nd = ranked[1][1][0] if has_runner_up else float("inf")
    if n_eval < PAIRING_MIN_EVAL_DURATIONS:
        return (None, "too_few_eval")
    if n_long < 1:
        return (None, "short_only")
    if m_2nd < PAIRING_MARGIN_MULT * m_best + PAIRING_MARGIN_ABS:
        return (None, "margin_undecidable")
    if not has_runner_up:
        return (best_key, "chosen_unconfirmed")
    return (best_key, "chosen_confident")


def contested_claims(paired: pl.DataFrame) -> pl.DataFrame:
    coll = (
        paired.group_by(["athlete_id", "csv_filename"])
        .len()
        .filter(pl.col("len") > 1)
        .select(["athlete_id", "csv_filename"])
    )
    return paired.join(coll, on=["athlete_id", "csv_filename"], how="semi")


def resolve_collisions(
    paired: pl.DataFrame,
    wt_map: dict,
    gc_mmp_map: dict,
    storage_path: Path,
    durations: list[int],
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    from gcclean.build.gcod_csv_read import CSV_SCHEMA_OVERRIDES

    claim = contested_claims(paired)
    cut_schema = {
        "athlete_id": pl.Utf8,
        "year": pl.Int64,
        "ride_idx": pl.Int64,
        "details": pl.Utf8,
    }
    uc_schema = {"athlete_id": pl.Utf8, "year": pl.Int64, "ride_idx": pl.Int64}
    if claim.height == 0:
        return (paired, pl.DataFrame(schema=cut_schema), pl.DataFrame(schema=uc_schema))
    cut_rows = []
    n_winners = 0
    n_unconfirmed = 0
    n_named = {s: 0 for s in NAMED_UNSCORABLE}
    unconfirmed_keys = []
    for sub in claim.partition_by("athlete_id"):
        aid = sub["athlete_id"][0]
        cache = {}
        with zipfile.ZipFile(storage_path / f"{aid}.zip") as zf:
            for (csv_name,), group in sub.group_by("csv_filename", maintain_order=True):
                if csv_name not in cache:
                    try:
                        with zf.open(csv_name) as fh:
                            cache[csv_name] = pl.read_csv(fh, schema_overrides=CSV_SCHEMA_OVERRIDES)
                    except (
                        pl.exceptions.PolarsError,
                        zipfile.BadZipFile,
                        OSError,
                        KeyError,
                    ) as e:
                        raise PairingError(
                            f"contested CSV UNREADABLE: {aid}/{csv_name} ({type(e).__name__}: {e}) -- a collision-CSV read failure is an integrity halt, never an ambiguous_unresolved cut. Investigate the source zip before re-running pairing."
                        ) from e
                df = cache[csv_name]
                if "secs" not in df.columns or "power" not in df.columns:
                    raise PairingError(
                        f"contested CSV missing secs/power column: {aid}/{csv_name} (columns={df.columns}) -- a collision-CSV schema defect is an integrity halt, never an ambiguous_unresolved cut. Investigate the source zip before re-running pairing."
                    )
                misfits = {}
                for r in group.iter_rows(named=True):
                    key = (aid, r["year"], r["ride_idx"])
                    misfits[key] = _candidate_misfit(
                        df["secs"],
                        df["power"],
                        wt_map.get(key),
                        gc_mmp_map.get(key),
                        durations,
                    )
                for v in misfits.values():
                    if v[3] in NAMED_UNSCORABLE:
                        n_named[v[3]] += 1
                winner, reason = _award_collision(misfits)
                if winner is not None:
                    n_winners += 1
                    if reason == "chosen_unconfirmed":
                        n_unconfirmed += 1
                        unconfirmed_keys.append(
                            {
                                "athlete_id": winner[0],
                                "year": winner[1],
                                "ride_idx": winner[2],
                            }
                        )
                for key in misfits:
                    if key != winner:
                        cut_rows.append(
                            {
                                "athlete_id": key[0],
                                "year": key[1],
                                "ride_idx": key[2],
                                # A claim no ride could be scored on names each ride's own
                                # reason (no duration, or no power in the CSV).
                                "details": f"ambiguous_unresolved:{misfits[key][3]}"
                                if winner is None and reason == "no_usable_mmp"
                                else f"ambiguous_unresolved:{reason}"
                                if winner is None
                                else f"ambiguous_lost:{misfits[key][3]}"
                                if misfits[key][3] in NAMED_UNSCORABLE
                                else "ambiguous_lost",
                            }
                        )
    cut_df = (
        pl.DataFrame(cut_rows, schema=cut_schema) if cut_rows else pl.DataFrame(schema=cut_schema)
    )
    unconfirmed_df = (
        pl.DataFrame(unconfirmed_keys, schema=uc_schema)
        if unconfirmed_keys
        else pl.DataFrame(schema=uc_schema)
    )
    resolved = paired.join(cut_df.select(RIDE_KEY), on=RIDE_KEY, how="anti")
    print(
        f"Ambiguous-pairing confirm-or-cut: {claim.select(['athlete_id', 'csv_filename']).n_unique()} colliding csv(s); cut {cut_df.height} ride(s); kept {n_winners} winner(s) ({n_unconfirmed} lone-claimant chosen_unconfirmed -> pairing_unconfirmed.parquet); named-unscorable claimants {n_named}",
        flush=True,
    )
    return (resolved, cut_df, unconfirmed_df)
