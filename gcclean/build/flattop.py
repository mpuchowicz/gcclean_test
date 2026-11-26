"""Artifact features at a ride's peak power. A flat top is a run of seconds within FLAT_TOL_W of the peak; a spike is a short run standing far above its neighbours (isolation = peak over the highest neighbouring second); an excursion is the stretch above half the peak, with its ramp-up and the support just before it."""

from __future__ import annotations

import json as _json
from pathlib import Path as _Path

import numpy as np


FLAT_TOL_W = 0.5
MIN_FLAT_RUN_S = 5


def peak_flat_run(power, tol: float = FLAT_TOL_W) -> tuple[int, float, int]:
    p = np.asarray(power, dtype=np.float64)
    if p.size == 0:
        return (0, 0.0, -1)
    i = int(np.argmax(p))
    pk = float(p[i])
    if pk <= 0.0:
        return (0, pk, i)
    lo = i
    while lo - 1 >= 0 and abs(p[lo - 1] - pk) <= tol:
        lo -= 1
    hi = i
    while hi + 1 < p.size and abs(p[hi + 1] - pk) <= tol:
        hi += 1
    return (hi - lo + 1, pk, i)


MAX_SPIKE_RUN_S = 4
SPIKE_ISOLATION_MIN = 1.5
SPIKE_NEIGHBOUR_W = 2
SPIKE_ISO_CAP = 20.0


def peak_isolation(
    power, window_s: int = SPIKE_NEIGHBOUR_W, tol: float = FLAT_TOL_W
) -> tuple[float, int, float]:
    p = np.asarray(power, dtype=np.float64)
    n = p.size
    if n == 0:
        return (0.0, 0, 0.0)
    i = int(np.argmax(p))
    pk = float(p[i])
    if pk <= 0.0:
        return (0.0, 0, pk)
    lo = i
    while lo - 1 >= 0 and abs(p[lo - 1] - pk) <= tol:
        lo -= 1
    hi = i
    while hi + 1 < n and abs(p[hi + 1] - pk) <= tol:
        hi += 1
    run_len = hi - lo + 1
    left = p[max(0, lo - window_s) : lo]
    right = p[hi + 1 : min(n, hi + 1 + window_s)]
    nb = np.concatenate([left, right])
    nb_max = float(nb.max()) if nb.size else 0.0
    iso = min(pk / max(nb_max, 1.0), SPIKE_ISO_CAP)
    return (iso, run_len, pk)


LEAD_S = 5
RAMP_LO = 0.3
RAMP_HI = 0.7
EXC_FRAC = 0.5
EXC_SUPPORT_MAX = 0.3
EXC_MAX_S = 5
CLUSTER_WARP_RATIO = 1.4


def cluster_features(power) -> tuple[float, int, int]:
    p = np.asarray(power, dtype=np.float64)
    if p.size == 0:
        return (0.0, 0, 0)
    i = int(np.argmax(p))
    pk = float(p[i])
    if pk <= 0.0:
        return (0.0, 0, 0)
    lo = i
    while lo - 1 >= 0 and p[lo - 1] > EXC_FRAC * pk:
        lo -= 1
    hi = i
    while hi + 1 < p.size and p[hi + 1] > EXC_FRAC * pk:
        hi += 1
    exc_len = hi - lo + 1
    lead = p[max(0, i - LEAD_S) : i]
    n_ramp = int(((lead >= RAMP_LO * pk) & (lead <= RAMP_HI * pk)).sum())
    e_lead = p[max(0, lo - LEAD_S) : lo]
    exc_support = (float(e_lead.max()) if e_lead.size else 0.0) / pk
    return (exc_support, n_ramp, exc_len)


def load_artifact_thresholds(out_dir) -> tuple[int, float]:
    p = _Path(out_dir) / "artifact_thresholds.json"
    if p.exists():
        try:
            d = _json.loads(p.read_text(encoding="utf-8"))
            min_flat_run_s, spike_isolation_min = (
                int(d["min_flat_run_s"]),
                float(d["spike_isolation_min"]),
            )
        except Exception as e:
            raise RuntimeError(
                f"artifact_thresholds.json present but unreadable/invalid ({e!r}); re-derive it (diagnostics/derive_artifact_thresholds.py). Refusing to silently use defaults."
            ) from e
    else:
        raise RuntimeError(
            f"{p} is missing: it is written at step 12 (thresholds) before any step reads it. "
            "Refusing to use module defaults."
        )
    assert MAX_SPIKE_RUN_S + 1 >= min_flat_run_s, (
        f"detector gap: spike covers run<={MAX_SPIKE_RUN_S}, flat-top run>={min_flat_run_s}; run lengths in ({MAX_SPIKE_RUN_S}, {min_flat_run_s}) would escape both detectors"
    )
    assert min_flat_run_s >= 1 and spike_isolation_min > 0, (
        f"artifact thresholds must be positive (got {min_flat_run_s}, {spike_isolation_min}); zero placeholder features would otherwise read as artifacts"
    )
    return (min_flat_run_s, spike_isolation_min)
