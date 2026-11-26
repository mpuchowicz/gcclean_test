"""partition_mmp -- per-ride MMP (W/kg) of one athlete partition, with best-window gaps.

Steps 01 (at the native GCOD durations) and 06 (at the 28 canonical data-region anchors)
both compute per-ride maximal mean power through compute_partition_mmp, so the two use one
kernel.

MMP(D) = max over t of mean(power_wkg[t : t+D]), by cumulative sum, O(N) per duration.
n_gap_s_best_window(D) counts the zero-filled recording-gap seconds (is_gap == 1) inside the
best window; among exactly tied windows the earliest is taken (np.argmax).

# Failure modes this code guards against (each would otherwise give a plausible-looking wrong value):
# - A ride whose seconds are not 0..n-1 would shift every window.
#   Handling: check_ride_contiguous RAISES RideContiguityError.
# - NaN power laundered into an all-NaN MMP.
#   Handling: ride_mmp_wkg_with_gaps RAISES on any non-finite power_wkg.
# - A ride with no duration <= its length vanishing from the output.
#   Handling: compute_partition_mmp RAISES, or appends it to `dropped` for the caller to
#   count and halt on; it is never skipped silently.
# - A partition without is_gap.
#   Handling: RAISES; the gap disclosure cannot default.
"""
from __future__ import annotations

import numpy as np
import polars as pl


class RideContiguityError(ValueError):
    """A ride's time_s is not exactly 0..n-1 (contiguous, unique, starting at 0).

    The MMP kernel treats row k as second k; any other layout would silently shift
    every window, so this is a deliverable-integrity failure, never a skippable one.
    """


def check_ride_contiguous(time_s: np.ndarray, ride_key: tuple) -> None:
    """RAISE RideContiguityError unless one ride's SORTED time_s is exactly 0..n-1."""
    t = np.asarray(time_s)
    n = int(t.shape[0])
    if n == 0:
        raise RideContiguityError(f"ride {ride_key} has no rows")
    if int(t[0]) != 0 or int(t[-1]) != n - 1 or (n > 1 and np.any(np.diff(t) != 1)):
        n_dup = int(np.sum(np.diff(t) == 0)) if n > 1 else 0
        raise RideContiguityError(
            f"ride {ride_key}: time_s is not contiguous 0..{n - 1} "
            f"(first={int(t[0])}, last={int(t[-1])}, n_rows={n}, "
            f"duplicate seconds={n_dup}); the MMP kernel reads row k as second k")


def ride_mmp_wkg_with_gaps(
    power_wkg: np.ndarray,
    is_gap: np.ndarray | None,
    durations: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (MMP_wkg(D), n_gap_s(D)) for each D in durations.

    n_gap_s(D) is the number of zero-filled recording-gap seconds (is_gap == 1)
    inside the best window -- the window whose mean is MMP(D); among exactly tied
    windows the EARLIEST is taken (np.argmax). -1 where D > len(power) (no MMP) or
    when is_gap is None.
    """
    N = int(power_wkg.shape[0])
    if not np.isfinite(power_wkg).all():
        # Every surviving AY has a body mass locked at build and the deliverable
        # zero-fills recording gaps, so power_wkg is defined for every delivered ride;
        # step 01 halts on a NaN power_wkg before calling this kernel.
        raise ValueError(
            "ride_mmp_wkg received NaN/inf power_wkg -- a surviving AY's body-mass lock "
            "is broken; the step_01 body-mass-lock preflight should have HALTed first")
    cs = np.concatenate([[0.0], np.cumsum(power_wkg, dtype=np.float64)])
    gcs = None
    if is_gap is not None:
        g = np.asarray(is_gap)
        if g.shape[0] != N:
            raise ValueError("is_gap and power_wkg differ in length")
        if g.size and not np.isin(g, (0, 1)).all():
            raise ValueError("is_gap carries a value outside {0, 1}")
        gcs = np.concatenate([[0], np.cumsum(g.astype(np.int64))])
    out = np.full(len(durations), np.nan, dtype=np.float32)
    n_gap = np.full(len(durations), -1, dtype=np.int64)
    for i in range(len(durations)):
        D = int(durations[i])
        if D <= 0 or D > N:
            continue
        sums = cs[D:] - cs[: N - D + 1]
        j = int(np.argmax(sums))
        out[i] = float(sums[j] / D)
        if gcs is not None:
            n_gap[i] = int(gcs[j + D] - gcs[j])
    return out, n_gap


def compute_partition_mmp(
    partition: pl.DataFrame,
    durations: np.ndarray,
    dropped: list[dict] | None = None,
) -> pl.DataFrame:
    """Return long-format per-ride MMP for one athlete partition.

    Schema: athlete_id, year, ride_idx, duration_s, mmp_wkg (Float32),
    n_gap_s_best_window. (ride, duration) pairs with duration > ride length are
    omitted (no row). The partition must carry is_gap.

    Every ride's sorted time_s must be exactly 0..n-1 (RideContiguityError
    otherwise). A ride with NO anchor <= its length would vanish from the output: if
    ``dropped`` is a list the ride is appended to it (the caller counts and HALTs),
    otherwise this RAISES.
    """
    p = partition.sort(["year", "ride_idx", "time_s"])
    ride_keys = p.select(["year", "ride_idx"]).to_numpy()
    row_diffs = np.any(np.diff(ride_keys, axis=0) != 0, axis=1)
    starts = np.concatenate([[0], np.where(row_diffs)[0] + 1, [len(ride_keys)]])
    power = p["power_wkg"].to_numpy().astype(np.float32)
    if "is_gap" not in p.columns:
        raise ValueError("partition has no is_gap column -- gap seconds in the best "
                         "MMP windows cannot be counted")
    is_gap = p["is_gap"].to_numpy()
    time_s = p["time_s"].to_numpy()
    athlete_id = p["athlete_id"][0]
    durations_int = durations.astype(int)

    years: list[int] = []
    ride_idxs: list[int] = []
    dur_out: list[int] = []
    mmp_out: list[float] = []
    gap_out: list[int] = []

    for i in range(len(starts) - 1):
        lo = int(starts[i])
        hi = int(starts[i + 1])
        year = int(ride_keys[lo, 0])
        ride_idx = int(ride_keys[lo, 1])
        check_ride_contiguous(time_s[lo:hi], (athlete_id, year, ride_idx))
        mmp, n_gap = ride_mmp_wkg_with_gaps(power[lo:hi], is_gap[lo:hi], durations)
        valid = ~np.isnan(mmp)
        n_valid = int(valid.sum())
        if n_valid == 0:
            rec = {"athlete_id": athlete_id, "year": year, "ride_idx": ride_idx,
                   "n_seconds": hi - lo}
            if dropped is None:
                raise ValueError(
                    f"ride {rec} has no duration <= its length among "
                    f"{int(durations.min())}..{int(durations.max())} s -- it would "
                    f"silently vanish from the per-ride MMP output")
            dropped.append(rec)
            continue
        years.extend([year] * n_valid)
        ride_idxs.extend([ride_idx] * n_valid)
        dur_out.extend(durations_int[valid].tolist())
        mmp_out.extend(mmp[valid].astype(float).tolist())
        gap_out.extend(n_gap[valid].tolist())

    return pl.DataFrame({
        "athlete_id": [athlete_id] * len(years),
        "year":       years,
        "ride_idx":   ride_idxs,
        "duration_s": dur_out,
        "mmp_wkg":    mmp_out,
        "n_gap_s_best_window": gap_out,
    }, schema={
        "athlete_id": pl.String,
        "year":       pl.Int64,
        "ride_idx":   pl.Int64,
        "duration_s": pl.Int64,
        "mmp_wkg":    pl.Float32,
        "n_gap_s_best_window": pl.Int64,
    })


