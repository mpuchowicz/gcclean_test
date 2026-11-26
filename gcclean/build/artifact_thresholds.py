"""The artifact thresholds. Both are fixed by rule: a flat top needs MIN_FLAT_RUN_S = 5 identical seconds at the peak, and a spike an isolation of SPIKE_ISOLATION_MIN = 1.5. The thresholds a data-driven search of the ride features would have chosen are recorded beside them."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from gcclean.build.flattop import MAX_SPIKE_RUN_S, MIN_FLAT_RUN_S, SPIKE_ISOLATION_MIN


def derive_flat_run_threshold(
    run_lengths: np.ndarray, default: int = MIN_FLAT_RUN_S
) -> tuple[int, bool, np.ndarray]:
    rl = run_lengths[run_lengths >= 1].astype(int)
    if rl.size == 0:
        return (default, False, np.zeros(0))
    maxr = int(min(rl.max(), 60))
    counts = np.array([(rl == r).sum() for r in range(1, maxr + 1)], dtype=float)
    v = None
    for k in range(2, counts.size - 1):
        if counts[k] <= counts[k - 1] and counts[k] <= counts[k + 1]:
            v = k
            break
    if v is None:
        return (default, False, counts)
    j = v
    while j + 1 < counts.size and counts[j + 1] <= max(counts[v], 1.0):
        j += 1
    thr_run = j + 2
    clean = j + 1 < counts.size and counts[j + 1 :].sum() >= max(10.0, 0.001 * rl.size)
    return (thr_run if clean else default, clean, counts)


def derive_isolation_threshold(
    iso: np.ndarray, default: float = SPIKE_ISOLATION_MIN
) -> tuple[float, bool, np.ndarray, np.ndarray]:
    v = iso[np.isfinite(iso) & (iso >= 1.0)]
    if v.size < 50:
        return (default, False, np.zeros(0), np.zeros(0))
    hi = float(min(np.quantile(v, 0.999), 10.0))
    edges = np.linspace(1.0, max(hi, 3.0), 40)
    hist, _ = np.histogram(np.clip(v, 1.0, edges[-1]), bins=edges)
    centres = 0.5 * (edges[:-1] + edges[1:])
    peak_i = int(np.argmax(hist))
    valley_i = None
    for k in range(peak_i + 1, hist.size - 1):
        if hist[k] <= hist[k - 1] and hist[k] <= hist[k + 1]:
            valley_i = k
            break
    clean = valley_i is not None and hist[valley_i + 1 :].sum() >= max(10.0, 0.001 * v.size)
    return (float(centres[valley_i]) if clean else default, clean, hist, edges)


from gcclean.build.flattop import MIN_FLAT_RUN_S as FLAT_RUN_FIXED  # noqa: E402
from gcclean.build.flattop import SPIKE_ISOLATION_MIN as SPIKE_ISO_FIXED  # noqa: E402


def write_artifact_thresholds(out: Path, deposit: pl.DataFrame) -> None:
    """Writes artifact_thresholds.json from the step 12 ride features."""
    run_lengths, iso = deposit["flat_run_s"].to_numpy(), deposit["spike_iso"].to_numpy()
    source = f"ride_mmp_9 deposit (n={run_lengths.size})"
    _derived_flat, flat_derived_clean, _counts = derive_flat_run_threshold(run_lengths)
    _derived_iso, iso_clean, _hist, _edges = derive_isolation_threshold(
        iso[run_lengths <= MAX_SPIKE_RUN_S]
    )
    (out / "artifact_thresholds.json").write_text(
        json.dumps(
            {
                "min_flat_run_s": int(FLAT_RUN_FIXED),
                "min_flat_run_s_source": "fixed: not derived from the cohort; the data-driven value and whether a clean gap exists are recorded beside it",
                "spike_isolation_min": round(float(SPIKE_ISO_FIXED), 3),
                "spike_isolation_min_source": "fixed: not derived from the cohort; the data-driven value and whether a clean valley exists are recorded beside it",
                "max_spike_run_s": MAX_SPIKE_RUN_S,
                "flat_clean_gap": bool(flat_derived_clean),
                "flat_data_driven_would_be": int(_derived_flat),
                "spike_clean_valley": bool(iso_clean),
                "spike_data_driven_would_be": round(float(_derived_iso), 3),
                "source": source,
                "n_rides": int(run_lengths.size),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        f"artifact thresholds: flat run {FLAT_RUN_FIXED} s, spike isolation {SPIKE_ISO_FIXED} "
        f"(data-driven would be {_derived_flat} and {_derived_iso:.2f})"
    )
