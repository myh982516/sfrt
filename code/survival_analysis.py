"""SFRT 2.6 E2 survival analysis utilities (right-censored tokens-to-target).

Definitions (per preregistration / 2.5 §8):
- For a (cell, seed): 3 SFT loss curves (3 LR) on new_task_eval; envelope = per-step min.
- tokens_to_target: first eval step where envelope loss <= L*, in tokens (step*32768).
  If never <= L* by B: right-censored at B.
- RMST(B) via Kaplan-Meier; log-rank for two-sample comparison; bootstrap CI.
"""
from __future__ import annotations

import math
from typing import Iterable, Sequence

import numpy as np

TOK_PER_STEP = 32768


def tokens_to_target(curve: dict, L: float, tokens_per_step: int = TOK_PER_STEP,
                     B: float = 20_000_000.0, step_unit: str = "step") -> tuple[float, int]:
    """curve: {step: loss}; returns (T_tokens, event 1/0). Censored at B."""
    for s in sorted(curve):
        if curve[s] <= L:
            T = s * tokens_per_step
            if T <= B:
                return float(T), 1
            break
    return float(B), 0


def kaplan_meier(times: Sequence[float], events: Sequence[int]):
    times = np.asarray(times, dtype=float)
    events = np.asarray(events, dtype=int)
    uniq = np.unique(times)
    out_t, out_s = [], []
    surv = 1.0
    for u in uniq:
        at_risk = int((times >= u).sum())
        d = int(((times == u) & (events == 1)).sum())
        if at_risk > 0 and d > 0:
            surv *= (1.0 - d / at_risk)
        out_t.append(float(u))
        out_s.append(float(surv))
    return np.array(out_t), np.array(out_s)


def rmst(times: Sequence[float], events: Sequence[int], B: float) -> float:
    t, s = kaplan_meier(times, events)
    total = 0.0
    prev_t = 0.0
    prev_s = 1.0
    for ti, si in zip(t, s):
        if ti >= B:
            break
        total += prev_s * (ti - prev_t)
        prev_t, prev_s = ti, si
    total += prev_s * (B - prev_t)
    return float(total)


def logrank(times: Sequence[float], events: Sequence[int], groups: Sequence[int]):
    times = np.asarray(times, dtype=float)
    events = np.asarray(events, dtype=int)
    groups = np.asarray(groups, dtype=int)
    O1 = 0.0
    E1 = 0.0
    V = 0.0
    for u in np.unique(times):
        at_risk = int((times >= u).sum())
        if at_risk <= 1:
            continue
        d = int(((times == u) & (events == 1)).sum())
        if d == 0:
            continue
        n1 = int(((times >= u) & (groups == 1)).sum())
        n0 = at_risk - n1
        e1 = d * n1 / at_risk
        O1 += int(((times == u) & (events == 1) & (groups == 1)).sum())
        E1 += e1
        V += n1 * n0 * d * (at_risk - d) / (at_risk * at_risk * (at_risk - 1))
    if V <= 0:
        return {"chi2": 0.0, "p": 1.0, "O1": O1, "E1": E1}
    chi2 = (O1 - E1) ** 2 / V
    p = math.erfc(math.sqrt(chi2 / 2.0))
    return {"chi2": float(chi2), "p": float(p), "O1": float(O1), "E1": float(E1)}


def median_survival(times: Sequence[float], events: Sequence[int]):
    """KM median: first time with S(t) <= 0.5; None if S never reaches 0.5."""
    t, s = kaplan_meier(times, events)
    for ti, si in zip(t, s):
        if si <= 0.5 + 1e-12:
            return float(ti)
    return None


def bootstrap_rmst_diff(times_a, events_a, times_b, events_b, B, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    a = np.asarray(times_a); ea = np.asarray(events_a)
    b = np.asarray(times_b); eb = np.asarray(events_b)
    diffs = []
    for _ in range(n_boot):
        ia = rng.integers(0, len(a), len(a))
        ib = rng.integers(0, len(b), len(b))
        diffs.append(rmst(a[ia], ea[ia], B) - rmst(b[ib], eb[ib], B))
    diffs = np.array(diffs)
    return {"mean": float(diffs.mean()), "lo": float(np.percentile(diffs, 2.5)),
            "hi": float(np.percentile(diffs, 97.5))}
