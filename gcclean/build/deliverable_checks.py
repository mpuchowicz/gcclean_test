"""The deliverable's schemas and its value checks: the per-second partition schema the builder produces (before the deposit format), the activities table's columns, the shared sex mapping, the floor-column check on the activities table, and the ceiling check on season MMP re-derived from the shipped per-second power."""

from __future__ import annotations

import polars as pl
from gcclean.build.config import (
    CEILING_FEMALE_W,
    CEILING_FEMALE_WKG,
    CEILING_MALE_W,
    CEILING_MALE_WKG,
    FLOOR_MEAN_WKG,
    HISTORICAL_MEAN_GATE_FRAC,
)


GC_DATA_FLAG_KEY = "TDSPHCNAGLWEVOR"
PARTITION_SCHEMA = {
    "athlete_id": pl.Utf8,
    "year": pl.Int64,
    "ride_idx": pl.Int64,
    "time_s": pl.Float32,
    "power_w": pl.Float32,
    "power_wkg": pl.Float32,
    "distance_km": pl.Float32,
    "hr_bpm": pl.Float32,
    "cadence_rpm": pl.Float32,
    "altitude_m": pl.Float32,
    "is_gap": pl.UInt8,
    "is_live": pl.UInt8,
}
RIDE_META_COLUMNS = ("date", "sport_type", "gc_data_flags", "data_key_present")
RIDE_META_FLOOR_COLUMNS = (
    "active_mean_wkg",
    "active_measured_s",
    "floor_mmp_protected",
    "live_mean_frac_mmp1200",
    "historical_pct_gate_cut",
)


def normalize_sex(gender: str | None) -> str:
    if gender is None:
        return "unknown"
    g = str(gender).strip().lower()
    if g in ("m", "male"):
        return "male"
    if g in ("f", "female"):
        return "female"
    return "unknown"


def check_ride_meta_floor(rm: pl.DataFrame) -> list[str]:
    missing = [c for c in RIDE_META_FLOOR_COLUMNS if c not in rm.columns]
    if missing:
        return [f"ride_meta lacks floor-gate column(s) {missing}"]
    v: list[str] = []
    m, prot = (pl.col("active_mean_wkg"), pl.col("floor_mmp_protected"))
    frac, hist = (pl.col("live_mean_frac_mmp1200"), pl.col("historical_pct_gate_cut"))
    checks = {
        "a null or non-finite active_mean_wkg": m.is_null() | ~m.is_finite().fill_null(False),
        "a null floor_mmp_protected": prot.is_null(),
        "a null or non-positive active_measured_s": pl.col("active_measured_s").is_null()
        | (pl.col("active_measured_s") < 1),
        f"active_mean_wkg < {FLOOR_MEAN_WKG} and not floor_mmp_protected (a floor-cut ride shipped)": (
            m < FLOOR_MEAN_WKG
        )
        & ~prot,
        "a non-finite live_mean_frac_mmp1200": frac.is_not_null() & ~frac.is_finite(),
        "historical_pct_gate_cut null-ness differs from live_mean_frac_mmp1200": hist.is_null()
        != frac.is_null(),
        f"historical_pct_gate_cut != (live_mean_frac_mmp1200 < {HISTORICAL_MEAN_GATE_FRAC})": hist
        != (frac < HISTORICAL_MEAN_GATE_FRAC),
    }
    for name, expr in checks.items():
        n = rm.filter(expr.fill_null(False)).height
        if n:
            v.append(f"ride_meta has {n} ride(s) with {name}")
    return v


def _ceiling_for_gender(gender: str | None) -> tuple[list[float], list[float]]:
    if normalize_sex(gender) == "female":
        return (list(CEILING_FEMALE_W), list(CEILING_FEMALE_WKG))
    return (list(CEILING_MALE_W), list(CEILING_MALE_WKG))
