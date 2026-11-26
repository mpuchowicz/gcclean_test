"""Cut 4, physiological ceiling with ride-level salvage: an athlete-year fails at a duration when
its season MMP is above the ceiling of its sex on both watts and W/kg. The rides that set the
failing season maxima are excluded (ceiling_artifact), repeatedly; rides are removed until the athlete-year passes (no cap), and an
athlete-year is lost only when it falls below Cut 1 after the exclusions (the Cut 1 recount)."""

from __future__ import annotations

import polars as pl
from gcclean.build.config import (
    SCREENING_DURATIONS_S,
    MIN_QUALIFYING_RIDES,
    MIN_LONG_RIDES,
    CEILING_MALE_W,
    CEILING_MALE_WKG,
    CEILING_FEMALE_W,
    CEILING_FEMALE_WKG,
    MIN_WEIGHT_KG,
    MAX_WEIGHT_KG,
)
from gcclean.build.cut1_recount import flag_below_threshold


STEP_STEM = "step_13_cut4_ceiling"
EXCLUSION_FLAG = "ceiling_artifact"
SALVAGE_TOL_W = 0.5
MANIFEST_SCHEMA = {
    "athlete_id": pl.Utf8,
    "year": pl.Int64,
    "cut_number": pl.Utf8,
    "cut_name": pl.Utf8,
    "reason": pl.Utf8,
    "details": pl.Utf8,
}


def ceiling_for_gender(gender):
    if gender == "F":
        return (CEILING_FEMALE_W, CEILING_FEMALE_WKG)
    return (CEILING_MALE_W, CEILING_MALE_WKG)


def _season_from_rides(rides, n):
    out = [None] * n
    for i in range(n):
        best = None
        for r in rides:
            m = r.get("mmp_9_w")
            if m is None or i >= len(m) or m[i] is None:
                continue
            v = float(m[i])
            if best is None or v > best:
                best = v
        out[i] = best
    return out


def _ceiling_failures(season_w, season_wkg, c_w, c_wkg):
    failing, parts = ([], [])
    for i, D in enumerate(SCREENING_DURATIONS_S):
        w, wkg = (season_w[i], season_wkg[i])
        if w is None or wkg is None:
            continue
        if w > c_w[i] and wkg > c_wkg[i]:
            failing.append(i)
            parts.append(f"watts@{D}={w:.0f}>{c_w[i]},wkg@{D}={wkg:.2f}>{c_wkg[i]:.2f}")
    return (failing, parts)


def salvage_ay_loop(rides, body_mass, c_w, c_wkg):
    n = len(SCREENING_DURATIONS_S)
    excluded = set()
    excluded_details = {}
    iters = 0
    while True:
        active = [r for r in rides if r["ride_idx"] not in excluded]
        season_w = _season_from_rides(active, n)
        season_wkg = [None if w is None else w / body_mass for w in season_w]
        failing, parts = _ceiling_failures(season_w, season_wkg, c_w, c_wkg)
        if not failing:
            status = "passed_after_salvage" if iters > 0 else "passed_no_salvage"
            return {
                "excluded_ride_idxs": sorted(excluded),
                "excluded_details": excluded_details,
                "iterations": iters,
                "season_w": season_w,
                "season_wkg": season_wkg,
                "status": status,
                "fail_details": "",
            }
        drivers = {}
        for i in failing:
            D = SCREENING_DURATIONS_S[i]
            target = season_w[i]
            if target is None:
                continue
            for r in active:
                m = r["mmp_9_w"]
                if m is None or i >= len(m) or m[i] is None:
                    continue
                if abs(float(m[i]) - target) < SALVAGE_TOL_W:
                    drivers.setdefault(r["ride_idx"], []).append((D, float(m[i])))
        # A failing duration's season value is the max of the active rides, so a ride within
        # SALVAGE_TOL_W of it always exists: rides are removed until the athlete-year passes.
        # No drivers would mean the season and the rides disagree.
        if not drivers:
            raise SystemExit(f"[step_13] HALT: a failing duration has no driving ride ({parts})")
        for r_idx, drove in drivers.items():
            excluded.add(r_idx)
            excluded_details.setdefault(r_idx, []).extend(drove)
        iters += 1


def _initial_audit(season, ath_meta):
    joined = season.join(ath_meta, on="athlete_id", how="left")
    rows = []
    for r in joined.iter_rows(named=True):
        g = r["gender"]
        c_w, c_wkg = ceiling_for_gender(g)
        season_w = r["mmp_9_w"] or [None] * len(SCREENING_DURATIONS_S)
        season_wkg = r["mmp_9_wkg"] or [None] * len(SCREENING_DURATIONS_S)
        failing, parts = _ceiling_failures(season_w, season_wkg, c_w, c_wkg)
        rows.append(
            {
                "athlete_id": r["athlete_id"],
                "year": r["year"],
                "gender": g,
                "ceiling_source": "female" if g == "F" else "male",
                "body_mass_kg": r["median_body_mass_kg"],
                "initial_fails_any": len(failing) > 0,
                "initial_n_fail_d": len(failing),
                "initial_first_fail_d": SCREENING_DURATIONS_S[failing[0]] if failing else None,
                "initial_details": ",".join(parts),
                "initial_season_w": season_w,
                "initial_season_wkg": season_wkg,
            }
        )
    return pl.DataFrame(rows, infer_schema_length=None)


def run_salvage(initial_audit, ride_mmp_9, excluded):
    failing = initial_audit.filter(pl.col("initial_fails_any"))
    excluded_keys = excluded.select(["athlete_id", "year", "ride_idx"]).unique()
    salvage_rows, new_exclusions = ([], [])
    for r in failing.iter_rows(named=True):
        aid, year = (r["athlete_id"], r["year"])
        body_mass = r["body_mass_kg"]
        if body_mass is None or not MIN_WEIGHT_KG <= body_mass <= MAX_WEIGHT_KG:
            salvage_rows.append(
                {
                    "athlete_id": aid,
                    "year": year,
                    "salvage_status": "skipped_no_body_mass",
                    "salvage_iterations": 0,
                    "n_rides_excluded": 0,
                    "final_season_w": r["initial_season_w"],
                    "final_season_wkg": r["initial_season_wkg"],
                    "final_fail_details": r["initial_details"],
                }
            )
            continue
        c_w, c_wkg = ceiling_for_gender(r["gender"])
        ay_rides = (
            ride_mmp_9.filter((pl.col("athlete_id") == aid) & (pl.col("year") == year))
            .join(excluded_keys, on=["athlete_id", "year", "ride_idx"], how="anti")
            .select(["ride_idx", "mmp_9_w"])
            .to_dicts()
        )
        result = salvage_ay_loop(ay_rides, body_mass, c_w, c_wkg)
        salvage_rows.append(
            {
                "athlete_id": aid,
                "year": year,
                "salvage_status": result["status"],
                "salvage_iterations": result["iterations"],
                "n_rides_excluded": len(result["excluded_ride_idxs"]),
                "final_season_w": result["season_w"],
                "final_season_wkg": result["season_wkg"],
                "final_fail_details": result["fail_details"],
            }
        )
        for r_idx in result["excluded_ride_idxs"]:
            drove = result["excluded_details"].get(r_idx, [])
            details = ",".join((f"{D}s:{v:.0f}W" for D, v in drove))
            new_exclusions.append(
                {"athlete_id": aid, "year": year, "ride_idx": r_idx, "details": details}
            )
    salvage_schema = {
        "athlete_id": pl.Utf8,
        "year": pl.Int64,
        "salvage_status": pl.Utf8,
        "salvage_iterations": pl.Int64,
        "n_rides_excluded": pl.Int64,
        "final_season_w": pl.List(pl.Float64),
        "final_season_wkg": pl.List(pl.Float64),
        "final_fail_details": pl.Utf8,
    }
    salvage_df = (
        pl.DataFrame(salvage_rows, schema=salvage_schema)
        if salvage_rows
        else pl.DataFrame(schema=salvage_schema)
    )
    return (salvage_df, new_exclusions)


def merge_audit(initial_audit, salvage_df, count_cascade_keys):
    audit = initial_audit.join(salvage_df, on=["athlete_id", "year"], how="left")
    audit = audit.with_columns(
        [
            pl.col("salvage_status").fill_null("no_initial_fail"),
            pl.col("salvage_iterations").fill_null(0),
            pl.col("n_rides_excluded").fill_null(0),
            pl.col("final_fail_details").fill_null(""),
        ]
    )
    final_status = []
    for r in audit.iter_rows(named=True):
        key = (r["athlete_id"], r["year"])
        s = r["salvage_status"]
        if key in count_cascade_keys:
            final_status.append("cut_count_cascade")
        elif s in ("passed_after_salvage", "passed_no_salvage", "no_initial_fail"):
            final_status.append("passed")
        elif s == "skipped_no_body_mass":
            raise SystemExit(
                f"[step_13] HALT (SF-C1): AY {key} reached salvage with no usable body mass after the E2' precondition -- contradicts the durable-mass guarantee; an initially-failing AY must not survive uncut."
            )
        else:
            raise SystemExit(
                f"\n[step_13] HALT: unhandled salvage_status {s!r} for AY {key}; add an explicit final_status mapping rather than passing it uncut."
            )
    return audit.with_columns(pl.Series("final_status", final_status))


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
                "reason": "insufficient_rides_after_ceiling_salvage",
                "details": "; ".join(parts),
            }
        )
    return (
        pl.DataFrame(rows, schema=MANIFEST_SCHEMA) if rows else pl.DataFrame(schema=MANIFEST_SCHEMA)
    )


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
