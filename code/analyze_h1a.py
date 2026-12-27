"""H1a manipulation check: ||theta||_2 at T_norm vs WD (seed 0, 5 levels).
Exact permutation one-sided test on Spearman rho + relative range >=5%.
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np

G1 = Path(__file__).resolve().parent.parent / "runs" / "g1"
WD = [0.01, 0.03, 0.1, 0.3, 1.0]


def spearman(x, y):
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    return float(np.corrcoef(rx, ry)[0, 1])


def read_norm(wd):
    p = G1 / f"a_wd{wd:g}_s0" / "train_log.jsonl"
    if not p.exists():
        return None
    for line in p.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
        except Exception:
            continue
        if r.get("step") == 6104 and "param_norm" in r:
            return float(r["param_norm"])
    return None


def main():
    norms = []
    for wd in WD:
        v = read_norm(wd)
        print(wd, v)
        norms.append(v)
    if any(v is None for v in norms):
        print("incomplete H1a")
        return
    x = np.log10(np.array(WD))
    y = np.array(norms)
    rho = spearman(x, y)
    perm_rhos = []
    for perm in itertools.permutations(range(5)):
        perm_rhos.append(spearman(x, y[list(perm)]))
    perm_rhos = np.array(perm_rhos)
    p_one = float((perm_rhos <= rho + 1e-12).mean())
    rng = y.max() - y.min()
    rel = float(rng / y.mean())
    out = {"norms": dict(zip([str(w) for w in WD], [float(v) for v in y])),
           "spearman_rho": rho, "exact_perm_p_one_sided": p_one,
           "relative_range": rel, "gate_pass": bool(p_one < 0.05 and rel >= 0.05)}
    print(json.dumps(out, indent=2))
    (G1 / "h1a_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
