"""Unit tests for survival_analysis.py (B-5 G2 prerequisite).

Run: python scripts/test_survival_analysis.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import survival_analysis as sa


def test_rmst_no_censoring():
    times = [1, 2, 3, 4]
    events = [1, 1, 1, 1]
    assert abs(sa.rmst(times, events, 4) - 2.5) < 1e-9, sa.rmst(times, events, 4)
    assert abs(sa.rmst(times, events, 2) - 1.75) < 1e-9
    assert abs(sa.rmst(times, events, 10) - 2.5) < 1e-9  # S=0 after max; beyond = same


def test_rmst_with_censoring():
    times = [1, 2, 3, 4]
    events = [1, 1, 0, 1]
    # KM: t=1 -> 0.75; t=2 -> 0.5; t=3 -> 0.5 (censored); t=4 -> 0
    assert abs(sa.rmst(times, events, 4) - 2.75) < 1e-9, sa.rmst(times, events, 4)
    t, s = sa.kaplan_meier(times, events)
    assert list(t) == [1, 2, 3, 4]
    assert abs(s[0] - 0.75) < 1e-12 and abs(s[1] - 0.5) < 1e-12 and abs(s[2] - 0.5) < 1e-12 and abs(s[3] - 0.0) < 1e-12


def test_all_censored():
    assert abs(sa.rmst([1, 2, 3], [0, 0, 0], 5) - 5.0) < 1e-9


def test_tokens_to_target():
    curve = {12: 4.0, 24: 3.5, 36: 2.9, 48: 2.8}
    T, e = sa.tokens_to_target(curve, 3.0)
    assert e == 1 and T == 36 * 32768
    T, e = sa.tokens_to_target(curve, 2.0)
    assert e == 0 and T == 20_000_000.0


def test_median_survival():
    ttt = [480, 228, 468, 228, 444, 216, 384, 156, 480, 216]
    ev = [1] * 10
    import numpy as np
    assert abs(float(np.median(ttt)) - 306.0) < 1e-9           # sample median (used for L* calibration)
    assert sa.median_survival(ttt, ev) == 228.0                 # KM median (G2 cell-level only)


def test_logrank():
    a = sa.logrank([1, 2, 3, 4], [1, 1, 1, 1], [0, 0, 0, 0])
    assert a["chi2"] == 0.0 and a["p"] == 1.0
    b = sa.logrank([1, 2, 3, 4, 5, 6], [1, 1, 1, 1, 1, 1], [0, 0, 0, 1, 1, 1])
    assert 0.0 <= b["p"] <= 1.0 and b["chi2"] >= 0.0
    # two groups with very different event times -> small p
    c = sa.logrank([1, 2, 3, 100, 110, 120], [1, 1, 1, 1, 1, 1], [0, 0, 0, 1, 1, 1])
    assert c["p"] < 0.05, c


def test_bootstrap_rmst_diff():
    r = sa.bootstrap_rmst_diff([1, 2, 3, 4], [1, 1, 1, 1], [5, 6, 7, 8], [1, 1, 1, 1], B=10, n_boot=200, seed=0)
    assert r["lo"] <= r["mean"] <= r["hi"]


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for f in fns:
        f()
        print("OK", f.__name__)
    print("ALL", len(fns), "tests passed")
