"""Cut 5, high volatility with ride-level salvage: at a screening duration, the influence of the
ride holding the season max is 100 * (max - second max) / max (0 on a tie, none when one ride
has data). Where it is above the Cut 5 fence, that ride is excluded (high_volatility_driver),
repeatedly; rides are removed until the
athlete-year passes (no cap), and an athlete-year is lost only when it
falls below Cut 1 after the exclusions (the Cut 1 recount)."""

from __future__ import annotations

import polars as pl
from gcclean.build.config import SCREENING_DURATIONS_S, MIN_QUALIFYING_RIDES, MIN_LONG_RIDES
from gcclean.build.cut1_recount import flag_below_threshold


STEP_STEM = "step_15_cut5_high_volatility"
EXCLUSION_FLAG = "high_volatility_driver"
MANIFEST_SCHEMA = {
    "athlete_id": pl.Utf8,
    "year": pl.Int64,
    "cut_number": pl.Utf8,
    "cut_name": pl.Utf8,
    "reason": pl.Utf8,
    "details": pl.Utf8,
}


def filter_rides(ride_mmp_9, surviving_ay, excluded):
    excluded_keys = excluded.select(["athlete_id", "year", "ride_idx"]).unique()
    return ride_mmp_9.join(surviving_ay, on=["athlete_id", "year"], how="inner").join(
        excluded_keys, on=["athlete_id", "year", "ride_idx"], how="anti"
    )


def _per_duration(rides):
    n = len(SCREENING_DURATIONS_S)
    max_value = [None] * n
    max_holder = [None] * n
    influence = [None] * n
    for i in range(n):
        vals = []
        for r in rides:
            m = r["mmp_9_w"]
            if m is None or i >= len(m) or m[i] is None:
                continue
            vals.append((r["ride_idx"], float(m[i])))
        if not vals:
            continue
        vals.sort(key=lambda x: x[1], reverse=True)
        m1 = vals[0][1]
        max_value[i] = m1
        tied = [v for v in vals if v[1] == m1]
        if len(tied) >= 2:
            influence[i] = 0.0
            continue
        max_holder[i] = vals[0][0]
        if len(vals) == 1:
            influence[i] = None
        else:
            m2 = vals[1][1]
            influence[i] = 100.0 * (m1 - m2) / m1
    return (max_value, max_holder, influence)


def _failing_durations(influence, thresholds_9):
    failing, parts = ([], [])
    for i, D in enumerate(SCREENING_DURATIONS_S):
        inf = influence[i]
        if inf is None:
            continue
        if inf > thresholds_9[i]:
            failing.append(i)
            parts.append(f"infl@{D}={inf:.2f}%>{thresholds_9[i]:.2f}%")
    return (failing, parts)


def salvage_ay_loop(rides, thresholds_9):
    excluded = set()
    excluded_details = {}
    iters = 0
    while True:
        active = [r for r in rides if r["ride_idx"] not in excluded]
        max_value, max_holder, influence = _per_duration(active)
        failing, parts = _failing_durations(influence, thresholds_9)
        if not failing:
            status = "passed_after_salvage" if iters > 0 else "passed_no_salvage"
            return {
                "excluded_ride_idxs": sorted(excluded),
                "excluded_details": excluded_details,
                "iterations": iters,
                "final_influence_9": influence,
                "final_max_value_9": max_value,
                "status": status,
                "fail_details": "",
            }
        drivers = {}
        for i in failing:
            rid = max_holder[i]
            if rid is None:
                continue
            D = SCREENING_DURATIONS_S[i]
            drivers.setdefault(rid, []).append((D, max_value[i] or 0.0))
        # A failing duration has a positive influence, so it has a single season-max holder:
        # rides are removed until the athlete-year passes.
        if not drivers:
            raise SystemExit(f"[step_15] HALT: a failing duration has no driving ride ({parts})")
        for rid, drove in drivers.items():
            excluded.add(rid)
            excluded_details.setdefault(rid, []).extend(drove)
        iters += 1


def _group_rides_by_ay(rides_df):
    sorted_df = rides_df.sort(["athlete_id", "year", "ride_idx"])
    current_key, current = (None, [])
    for row in sorted_df.select(["athlete_id", "year", "ride_idx", "mmp_9_w"]).iter_rows(
        named=True
    ):
        key = (row["athlete_id"], row["year"])
        if key != current_key:
            if current_key is not None:
                yield (current_key, current)
            current_key, current = (key, [])
        current.append({"ride_idx": row["ride_idx"], "mmp_9_w": row["mmp_9_w"]})
    if current_key is not None:
        yield (current_key, current)


def run_salvage(rides_df, thresholds_9):
    audit_rows, new_exclusions = ([], [])
    for (aid, year), ay_rides in _group_rides_by_ay(rides_df):
        result = salvage_ay_loop(ay_rides, thresholds_9)
        audit_rows.append(
            {
                "athlete_id": aid,
                "year": year,
                "n_rides_pre": len(ay_rides),
                "salvage_status": result["status"],
                "salvage_iterations": result["iterations"],
                "n_rides_excluded": len(result["excluded_ride_idxs"]),
                "final_influence_9": result["final_influence_9"],
                "final_max_value_9": result["final_max_value_9"],
                "final_fail_details": result["fail_details"],
            }
        )
        for rid in result["excluded_ride_idxs"]:
            drove = result["excluded_details"].get(rid, [])
            details = ",".join((f"{D}s:{v:.0f}W" for D, v in drove))
            new_exclusions.append(
                {"athlete_id": aid, "year": year, "ride_idx": rid, "details": details}
            )
    audit_schema = {
        "athlete_id": pl.Utf8,
        "year": pl.Int64,
        "n_rides_pre": pl.Int64,
        "salvage_status": pl.Utf8,
        "salvage_iterations": pl.Int64,
        "n_rides_excluded": pl.Int64,
        "final_influence_9": pl.List(pl.Float64),
        "final_max_value_9": pl.List(pl.Float64),
        "final_fail_details": pl.Utf8,
    }
    return (pl.DataFrame(audit_rows, schema=audit_schema), new_exclusions)


def append_exclusions_to_ledger(existing, new_exclusions):
    cleaned = existing.filter(pl.col("flag") != EXCLUSION_FLAG)
    if not new_exclusions:
        return cleaned
    new_df = (
        pl.DataFrame(
            new_exclusions,
            schema={
                "athlete_id": pl.Utf8,
                "year": pl.Int64,
                "ride_idx": pl.Int64,
                "details": pl.Utf8,
            },
        )
        .with_columns(
            [pl.lit(EXCLUSION_FLAG).alias("flag"), pl.lit(STEP_STEM).alias("excluded_at")]
        )
        .select(["athlete_id", "year", "ride_idx", "flag", "excluded_at", "details"])
    )
    return pl.concat([cleaned, new_df], how="vertical_relaxed")


def build_manifest(audit, recount):
    rows = []
    for r in flag_below_threshold(recount).iter_rows(named=True):
        parts = []
        if r["n_qualifying_rides"] < MIN_QUALIFYING_RIDES:
            parts.append(f"qualifying_rides={r['n_qualifying_rides']}<{MIN_QUALIFYING_RIDES}")
        if r["n_long_rides"] < MIN_LONG_RIDES:
            parts.append(f"long_rides={r['n_long_rides']}<{MIN_LONG_RIDES}")
        rows.append(
            {
                "athlete_id": r["athlete_id"],
                "year": r["year"],
                "cut_number": "1",
                "cut_name": "ride_count_recount",
                "reason": "insufficient_rides_after_volatility_salvage",
                "details": "; ".join(parts),
            }
        )
    return (
        pl.DataFrame(rows, schema=MANIFEST_SCHEMA) if rows else pl.DataFrame(schema=MANIFEST_SCHEMA)
    )
