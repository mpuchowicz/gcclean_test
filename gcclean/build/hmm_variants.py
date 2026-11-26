"""Two-state hidden Markov model of a ride's 1 Hz power: a feature of rolling mean, peak-to-peak
and fraction of non-zero seconds is decoded into live and dead seconds (Viterbi, compiled with
numba), and the live runs give the ride's active window. A short sprint is kept when it peaks
above a multiple of the athlete-year's 1200 s season MMP near a qualifying run.
PRODUCTION_CONFIG is the frozen setting: fixed before the human review of its labels and not
changed after it."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal
import numpy as np
from numba import njit as _njit


@dataclass(frozen=True)
class HmmResult:
    start_s: int | None
    end_s: int | None
    skipped: bool
    skip_reason: str | None
    n_live_seconds: int
    n_dead_seconds: int
    n_live_runs: int
    longest_live_run_s: int
    live_run_bounds: tuple[tuple[int, int], ...] = ()


@dataclass(frozen=True)
class HmmConfig:
    feature_type: Literal["rolling_mean", "peak_to_peak", "fused"] = "rolling_mean"
    feature_window_s: int = 180
    fused_weights: tuple[float, float, float] = (1.0, 0.5, 0.5)
    emit_dead_m: float = 0.0
    emit_dead_s: float = 0.8
    emit_live_m: float = 4.0
    emit_live_s: float = 1.2
    p_stay_dead: float = 0.9999
    p_stay_live: float = 0.9999
    init_state: Literal["uniform", "dead", "live"] = "uniform"
    init_prior: float = 0.5
    min_live_s: int = 300
    # Feeds only the longest_live_run_s statistic (live runs closer than this are joined there).
    # It never splits the active window: the window runs from the first to the last live run,
    # stops included.
    merge_gap_s: int = 1800
    min_total_live_s: int = 0
    mmp_ref_idx: int = 6
    sprint_min_dur_s: int = 0
    sprint_peak_mmp_mult: float = 0.0
    sprint_max_gap_s: int = 0
    edge_extend_gap_s: int = 0

    def __post_init__(self) -> None:
        for name in ("p_stay_dead", "p_stay_live"):
            v = getattr(self, name)
            if not 0.0 < v < 1.0:
                raise ValueError(
                    f"HmmConfig.{name} must be in (0, 1) (log(1-p_stay) needs p_stay<1; log(p_stay) needs p_stay>0); got {v}"
                )
        for name in ("emit_dead_s", "emit_live_s"):
            v = getattr(self, name)
            if not v > 0.0:
                raise ValueError(
                    f"HmmConfig.{name} (Gaussian emission std-dev, a divisor) must be > 0; got {v}"
                )
        if self.feature_type == "fused" and sum(self.fused_weights) <= 0.0:
            raise ValueError(
                f"HmmConfig.fused_weights must sum to > 0 when feature_type='fused'; got {self.fused_weights}"
            )


def _rolling_mean(x: np.ndarray, w: int) -> np.ndarray:
    n = len(x)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    if n < w:
        w = n
    c = np.concatenate([[0.0], np.cumsum(x, dtype=np.float64)])
    half = w // 2
    lo = np.clip(np.arange(n) - half, 0, n)
    hi = np.clip(np.arange(n) - half + w, 0, n)
    width = (hi - lo).astype(np.float64)
    width[width < 1] = 1.0
    return (c[hi] - c[lo]) / width


@_njit(cache=True, fastmath=False)
def _rolling_p2p_core(x, w):
    n = x.shape[0]
    out = np.zeros(n, dtype=np.float64)
    half = w // 2
    for i in range(n):
        lo = i - half
        if lo < 0:
            lo = 0
        hi = i - half + w
        if hi > n:
            hi = n
        mx = x[lo]
        mn = x[lo]
        for j in range(lo + 1, hi):
            v = x[j]
            if v > mx:
                mx = v
            if v < mn:
                mn = v
        out[i] = mx - mn
    return out


def _rolling_peak_to_peak(x: np.ndarray, w: int) -> np.ndarray:
    n = len(x)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    if n < w:
        w = n
    return _rolling_p2p_core(np.ascontiguousarray(x, dtype=np.float64), int(w))


def _rolling_frac_nonzero(x: np.ndarray, w: int) -> np.ndarray:
    nz = (x > 0).astype(np.float64)
    return _rolling_mean(nz, w)


def _build_feature(power: np.ndarray, cfg: HmmConfig) -> np.ndarray:
    power = np.maximum(np.asarray(power, dtype=np.float64), 0.0)
    if cfg.feature_type == "rolling_mean":
        return np.log1p(_rolling_mean(power, cfg.feature_window_s))
    if cfg.feature_type == "peak_to_peak":
        return np.log1p(_rolling_peak_to_peak(power, cfg.feature_window_s))
    if cfg.feature_type == "fused":
        wm, wp, wn = cfg.fused_weights
        f_mean = np.log1p(_rolling_mean(power, cfg.feature_window_s))
        f_p2p = np.log1p(_rolling_peak_to_peak(power, cfg.feature_window_s))
        f_nz = _rolling_frac_nonzero(power, cfg.feature_window_s) * 5.0
        denom = max(wm + wp + wn, 1e-09)
        return (wm * f_mean + wp * f_p2p + wn * f_nz) / denom
    raise ValueError(f"unknown feature_type {cfg.feature_type!r}")


@_njit(cache=True, fastmath=False)
def _viterbi_core(log_e0, log_e1, log_stay_d, log_swap_d, log_stay_l, log_swap_l, logp0, logp1):
    n = log_e0.shape[0]
    out = np.zeros(n, dtype=np.int8)
    V0 = np.empty(n)
    V1 = np.empty(n)
    B0 = np.empty(n, dtype=np.int8)
    B1 = np.empty(n, dtype=np.int8)
    V0[0] = logp0 + log_e0[0]
    V1[0] = logp1 + log_e1[0]
    B0[0] = 0
    B1[0] = 1
    for t in range(1, n):
        a = V0[t - 1] + log_stay_d
        b = V1[t - 1] + log_swap_l
        if a >= b:
            V0[t] = a + log_e0[t]
            B0[t] = 0
        else:
            V0[t] = b + log_e0[t]
            B0[t] = 1
        c = V0[t - 1] + log_swap_d
        d = V1[t - 1] + log_stay_l
        if d >= c:
            V1[t] = d + log_e1[t]
            B1[t] = 1
        else:
            V1[t] = c + log_e1[t]
            B1[t] = 0
    out[-1] = 0 if V0[-1] >= V1[-1] else 1
    for t in range(n - 2, -1, -1):
        out[t] = B0[t + 1] if out[t + 1] == 0 else B1[t + 1]
    return out


def _viterbi(obs: np.ndarray, cfg: HmmConfig) -> np.ndarray:
    n = len(obs)
    if n == 0:
        return np.zeros(0, dtype=np.int8)
    log_stay_d = np.log(cfg.p_stay_dead)
    log_swap_d = np.log(1.0 - cfg.p_stay_dead)
    log_stay_l = np.log(cfg.p_stay_live)
    log_swap_l = np.log(1.0 - cfg.p_stay_live)
    log_e0 = -0.5 * ((obs - cfg.emit_dead_m) / cfg.emit_dead_s) ** 2 - np.log(cfg.emit_dead_s)
    log_e1 = -0.5 * ((obs - cfg.emit_live_m) / cfg.emit_live_s) ** 2 - np.log(cfg.emit_live_s)
    if cfg.init_state == "dead":
        p0 = cfg.init_prior
        p1 = 1.0 - cfg.init_prior
    elif cfg.init_state == "live":
        p1 = cfg.init_prior
        p0 = 1.0 - cfg.init_prior
    else:
        p0 = p1 = 0.5
    return _viterbi_core(
        np.ascontiguousarray(log_e0, dtype=np.float64),
        np.ascontiguousarray(log_e1, dtype=np.float64),
        float(log_stay_d),
        float(log_swap_d),
        float(log_stay_l),
        float(log_swap_l),
        float(np.log(p0)),
        float(np.log(p1)),
    )


def _runs(states: np.ndarray) -> list[tuple[int, int, int]]:
    n = len(states)
    if n == 0:
        return []
    boundaries = np.flatnonzero(np.diff(states, prepend=-1, append=-1))
    out = []
    for i in range(len(boundaries) - 1):
        a = int(boundaries[i])
        b = int(boundaries[i + 1])
        out.append((a, b, int(states[a])))
    return out


def segment(
    power: np.ndarray, cfg: HmmConfig | None = None, athlete_mmp_ref_w: float | None = None
) -> HmmResult:
    cfg = cfg or HmmConfig()
    power = np.asarray(power, dtype=np.float64)
    n = len(power)
    if n == 0:
        return HmmResult(None, None, True, "empty_trace", 0, 0, 0, 0)
    obs = _build_feature(power, cfg)
    states = _viterbi(obs, cfg)
    runs = _runs(states)
    all_live_bounds = tuple(((int(a), int(b)) for a, b, st in runs if st == 1))
    live_runs = [(a, b) for a, b, st in runs if st == 1 and b - a >= cfg.min_live_s]
    if (
        cfg.sprint_min_dur_s > 0
        and cfg.sprint_peak_mmp_mult > 0.0
        and (cfg.sprint_max_gap_s > 0)
        and (athlete_mmp_ref_w is not None)
        and (athlete_mmp_ref_w > 0)
    ):
        thr_w = cfg.sprint_peak_mmp_mult * athlete_mmp_ref_w
        sprint_candidates = [
            (a, b)
            for a, b, st in runs
            if st == 1
            and cfg.sprint_min_dur_s <= b - a < cfg.min_live_s
            and (float(power[a:b].max()) > thr_w)
        ]
        if sprint_candidates:

            def _gap_to_normal(a: int, b: int) -> int:
                if not live_runs:
                    return 10**9
                best = 10**9
                for na, nb in live_runs:
                    if b <= na:
                        best = min(best, na - b)
                    elif a >= nb:
                        best = min(best, a - nb)
                    else:
                        return 0
                return best

            rescued = [
                (a, b) for a, b in sprint_candidates if _gap_to_normal(a, b) <= cfg.sprint_max_gap_s
            ]
            if rescued:
                live_runs = sorted(live_runs + rescued)
    n_live = int((states == 1).sum())
    n_dead = int((states == 0).sum())
    if not live_runs:
        return HmmResult(
            None, None, True, "no_live_run", n_live, n_dead, 0, 0, live_run_bounds=all_live_bounds
        )
    total_live = sum((b - a for a, b in live_runs))
    if cfg.min_total_live_s > 0 and total_live < cfg.min_total_live_s:
        return HmmResult(
            None,
            None,
            True,
            "below_total_floor",
            n_live,
            n_dead,
            len(live_runs),
            max((b - a for a, b in live_runs)),
            live_run_bounds=all_live_bounds,
        )
    # longest_live_run_s only; the envelope below ignores this merge.
    merged = [live_runs[0]]
    for a, b in live_runs[1:]:
        prev_a, prev_b = merged[-1]
        if a - prev_b <= cfg.merge_gap_s:
            merged[-1] = (prev_a, b)
        else:
            merged.append((a, b))
    longest_merged = max((b - a for a, b in merged))
    env_a = min((a for a, _ in live_runs))
    env_b = max((b for _, b in live_runs))
    if cfg.edge_extend_gap_s > 0:
        non_qual = [(a, b) for a, b, st in runs if st == 1 and b - a < cfg.min_live_s]
        if non_qual:
            changed = True
            while changed:
                changed = False
                for a, b in non_qual:
                    if a >= env_a and b <= env_b:
                        continue
                    if b <= env_a and env_a - b <= cfg.edge_extend_gap_s:
                        env_a = a
                        changed = True
                    elif a >= env_b and a - env_b <= cfg.edge_extend_gap_s:
                        env_b = b
                        changed = True
    return HmmResult(
        start_s=int(env_a),
        end_s=int(env_b),
        skipped=False,
        skip_reason=None,
        n_live_seconds=n_live,
        n_dead_seconds=n_dead,
        n_live_runs=len(live_runs),
        longest_live_run_s=int(longest_merged),
        live_run_bounds=all_live_bounds,
    )


PRODUCTION_CONFIG = HmmConfig(
    feature_type="fused",
    feature_window_s=90,
    fused_weights=(1.0, 0.5, 0.5),
    min_live_s=300,
    min_total_live_s=600,
    sprint_min_dur_s=60,
    sprint_peak_mmp_mult=2.0,
    sprint_max_gap_s=7200,
    edge_extend_gap_s=1800,
)
