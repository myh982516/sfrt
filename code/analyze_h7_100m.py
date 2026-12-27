"""H7 analysis for the 100M bridge (run in notebook or locally).
Reads runs100/e1/{A-0.1-s0..4, E-s0..4}/train_log.jsonl (final val_loss),
writes h7_100m.json and prints the summary.
"""
from __future__ import annotations
import argparse, itertools, json, math
from pathlib import Path
import numpy as np
from scipy import stats


def final_val(p: Path):
    if not p.exists():
        return None
    v = []
    for l in p.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(l)
        except Exception:
            continue
        if "val_loss" in r:
            v.append(r["val_loss"])
    return v[-1] if v else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs100/e1")
    ap.add_argument("--out", default="h7_100m.json")
    a = ap.parse_args()
    root = Path(a.root)
    E = [final_val(root / f"E-s{s}" / "train_log.jsonl") for s in range(5)]
    A = [final_val(root / f"A-0.1-s{s}" / "train_log.jsonl") for s in range(5)]
    if any(x is None for x in E + A):
        print("INCOMPLETE", {"E": E, "A": A})
        return
    d = np.array(E, float) - np.array(A, float)
    m = float(d.mean()); sd = float(d.std(ddof=1)); t = m / (sd / math.sqrt(5))
    signs = np.array(list(itertools.product([-1, 1], repeat=5)))
    perm = (signs * d).mean(1)
    out = {
        "n": 5, "E": E, "A": A, "delta": d.tolist(), "mean": m, "sd": sd, "t": float(t),
        "p_one_sided_pred_negative": float((perm <= m + 1e-15).mean()),
        "p_one_sided_positive": float((perm >= m - 1e-15).mean()),
        "p_two_sided": float((np.abs(perm) >= abs(m) - 1e-15).mean()),
        "ci_t95": [float(m - stats.t.ppf(0.975, 4) * sd / math.sqrt(5)),
                   float(m + stats.t.ppf(0.975, 4) * sd / math.sqrt(5))],
        "loo": {f"drop_seed{k}": float(np.delete(d, k).mean()) for k in range(5)},
    }
    Path(a.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
