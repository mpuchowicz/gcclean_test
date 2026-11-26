"""Reference-percentile primitive — shared across Tables A / B / C.

Three deposits in this project (FPC scores in step 08, pointwise W/kg in
step 08, OmPD parameters in step 10) compute the same eleven-point
percentile table on per-athlete values, stratified pooled / male / female. This
module owns the canonical percentile set and the two helpers that every
consumer needs:

    PERCENTILES        -- the eleven canonical percentile cuts
    VALUE_STATUSES     -- per-cell value_status vocabulary (ok / below_min_n /
                          beyond_tail_support / no_data)
    percentile_table   -- numpy linear estimator with NaN handling; with
                          return_status=True also returns the per-cell value_status
    stratum_mask       -- pooled / male / female athlete-id filter
    attach_season_composition -- per-stratum season-count columns for a reference table

Estimator: numpy quantile(method="linear") -- matches Excel
PERCENTILE.INC, the convention reference tables ship under.

# Failure modes this code guards against (each would otherwise give a plausible-looking wrong value):
# - Percentile from a too-small sample (precise-looking value
#   from thin data).
#   Handling: percentile_table(min_n=...) returns all-NaN for a cell
#   with fewer than min_n finite values -- a blank, not a misleadingly
#   precise interpolated percentile. Consumers pass PERCENTILE_MIN_N_USED.
# - Extreme percentile read off beyond the extreme order statistic.
#   One min_n floor for every percentile would let a small stratum (female)
#   publish p1/p99 interpolated between its two most extreme values.
#   Handling: per-percentile support rule -- percentile p is NaN unless
#   n * min(p, 1 - p) >= min_tail_count (default config.PERCENTILE_MIN_TAIL_COUNT
#   = 1.0: at least one observation beyond the cut on its tail side). Applied by
#   default, so Tables A, B (step 08) and C (step 10) all inherit it; the
#   published n_athletes_used shows which cells it blanked.
# - NaN / non-finite inputs among the values.
#   Handling: dropped before the quantile so they cannot poison the
#   estimate; the surviving finite count drives the min_n guard.
# - A blank cell's REASON indistinguishable: tail-support, min-n and no-data blanks would all look like the
#   same null.
#   Handling: percentile_table(..., return_status=True) returns a per-percentile
#   value_status in VALUE_STATUSES -- "ok" (value published), "below_min_n"
#   (some finite values but fewer than max(min_n, 2)), "beyond_tail_support"
#   (n * min(q, 1-q) < min_tail_count), "no_data" (zero finite values). The
#   default return (values only) is unchanged so existing callers keep working;
#   Tables A / B (step 08) carry the status column, step 10 opts in the same way.
"""
from __future__ import annotations

import numpy as np
import polars as pl

from gcclean.phase_b.config import PERCENTILE_MIN_TAIL_COUNT


PERCENTILES: tuple[float, ...] = (
    1.0, 2.5, 5.0, 10.0, 25.0, 50.0, 75.0, 90.0, 95.0, 97.5, 99.0,
)

# Per-cell value_status vocabulary. Exactly one applies
# to each percentile cell; only "ok" cells carry a value.
VALUE_STATUSES: tuple[str, ...] = ("ok", "below_min_n", "beyond_tail_support", "no_data")


def percentile_table(
    values: np.ndarray, percentiles: tuple[float, ...] = PERCENTILES,
    min_n: int = 2,
    min_tail_count: float = PERCENTILE_MIN_TAIL_COUNT,
    return_status: bool = False,
):
    """numpy linear-interpolation percentile estimator.

    Returns an array of length len(percentiles); NaN values are dropped
    before estimation. If fewer than ``min_n`` valid values remain, returns
    all-NaN (the published tables pass ``min_n=PERCENTILE_MIN_N_USED`` so a
    cell backed by too few athletes blanks out rather than reporting a
    misleadingly precise interpolated percentile). The
    default ``min_n=2`` preserves the bare numerical-validity floor for any
    caller that does not opt into the published-table guard.

    Per-percentile support: percentile p (as a fraction q)
    is additionally NaN unless ``n * min(q, 1 - q) >= min_tail_count``, so no
    percentile is reported beyond what the sample's tail supports (with the
    default 1.0: at least one observation lies beyond the cut on its tail side).
    E.g. n = 39 blanks p1/p2.5/p97.5/p99 and keeps p5..p95.

    ``return_status=False`` (default, backward compatible): returns the values array.
    ``return_status=True``: returns
    ``(values, statuses)`` where ``statuses`` is a length-len(percentiles) object
    array over VALUE_STATUSES, so a blank cell says WHY it is blank:
    "no_data" (0 finite values), "below_min_n" (1 .. max(min_n, 2) - 1 finite
    values), "beyond_tail_support" (enough values, but this percentile fails the
    tail rule), else "ok". A value is finite iff its status is "ok".
    """
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    n_p = len(percentiles)
    if v.size < max(min_n, 2):
        out = np.full(n_p, np.nan, dtype=float)
        status = np.full(n_p, "no_data" if v.size == 0 else "below_min_n", dtype=object)
        return (out, status) if return_status else out
    q = np.asarray(percentiles, dtype=float) / 100.0
    out = np.quantile(v, q, method="linear")
    supported = v.size * np.minimum(q, 1.0 - q) >= min_tail_count - 1e-12
    vals = np.where(supported, out, np.nan)
    if not return_status:
        return vals
    status = np.where(supported, "ok", "beyond_tail_support").astype(object)
    if not np.array_equal(np.isfinite(vals), status == "ok"):  # GUARD
        raise RuntimeError("percentile_table: value/status disagreement")
    return vals, status


def stratum_mask(metadata: pl.DataFrame, stratum: str) -> pl.DataFrame:
    """Return (athlete_id,) for athletes in this stratum, sorted by athlete_id. A join on it
    does not fix its output row order (polars leaves inner-join order unspecified), so a
    caller that sums over the joined rows sorts them on their natural key after the join
    (steps 08 and 10 do)."""
    if stratum == "pooled":
        return metadata.select(["athlete_id"]).unique().sort("athlete_id")
    if stratum == "male":
        return (metadata.filter(pl.col("sex") == "male").select(["athlete_id"])
                .unique().sort("athlete_id"))
    if stratum == "female":
        return (metadata.filter(pl.col("sex") == "female").select(["athlete_id"])
                .unique().sort("athlete_id"))
    raise ValueError(f"unknown stratum: {stratum!r}")


def attach_season_composition(table: pl.DataFrame, n_seasons: pl.DataFrame,
                              metadata: pl.DataFrame) -> pl.DataFrame:
    """Add n_athletes_one_season (Int64) and median_n_seasons (Float64) to every row of a
    stratified reference table, from the athletes of that row's stratum.

    Every reference value is a percentile or statistic over athlete mean curves, each the
    mean of 1 to N seasons; these two columns say how many of the stratum's athletes
    contribute a single unaveraged season and the median number of seasons averaged.
    ``n_seasons`` is (athlete_id, n_seasons), one row per athlete. RAISES on a missing,
    null or < 1 n_seasons, a repeated athlete, or a stratum with no athletes."""
    if "n_seasons" not in n_seasons.columns:
        raise ValueError("season composition: no n_seasons column")
    ns = n_seasons.select([pl.col("athlete_id").cast(pl.String),
                           pl.col("n_seasons").cast(pl.Int64)]).unique()
    if ns["athlete_id"].is_duplicated().any():
        raise ValueError("season composition: an athlete carries more than one n_seasons")
    if ns["n_seasons"].null_count() or (ns["n_seasons"] < 1).any():
        raise ValueError("season composition: null or < 1 n_seasons")
    rows = []
    for stratum in table["stratum"].unique().to_list():
        ids = stratum_mask(metadata, stratum).select(pl.col("athlete_id").cast(pl.String))
        v = ns.join(ids, on="athlete_id", how="inner")["n_seasons"].to_numpy()
        if v.size == 0:
            raise ValueError(f"season composition: stratum {stratum!r} has no athletes")
        rows.append({"stratum": stratum, "n_athletes_one_season": int((v == 1).sum()),
                     "median_n_seasons": float(np.median(v))})
    comp = pl.DataFrame(rows, schema={"stratum": pl.String,
                                      "n_athletes_one_season": pl.Int64,
                                      "median_n_seasons": pl.Float64})
    return table.join(comp, on="stratum", how="left")
