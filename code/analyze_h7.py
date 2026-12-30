"""H7 primary analysis: E1(E) vs E1(A-0.1) at T_ext, paired by seed, 5 seeds.

Requires the 10 E1 SFT runs at lr*:
  E  : runs/g3/SE-E-ext-wd0-s{0..4}-lr0
  A-0.1 T_ext: runs/g3/S1-A-0.1-T_ext-s{0..4}-lr0
E1 = final (step 611) val_loss on ood_code (331,486 tokens).
One-sided exact paired sign-flip test (2^5=32); predicted E lower (E1_E - E1_A < 0).
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
G3 = ROOT / "runs" / "g3"
SEEDS = range(5)


def final_val(run_id):
    p = G3 / run_id / "train_log.jsonl"
    if not p.exists():
        return None
    v = []
    for line in p.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
        except Exception:
            continue
        if "val_loss" in r:
            v.append(r["val_loss"])
    return v[-1] if v else None


def main():
    e, a = [], []
    rows = []
    # seed0 A-0.1 T_ext E1 at lr* comes from the G1 calibration run (g1_calib=yes)
    state_path = (ROOT / "runs" / "g1" / "state.json") if (ROOT / "runs" / "g1" / "state.json").exists() else (ROOT / "results" / "state.json")
    g1 = json.loads(state_path.read_text(encoding="utf-8"))
    a_seed0 = g1["e1_calib"].get("e1_wd0.1_24415_0.0001")
    for s in SEEDS:
        ev = final_val(f"SE-E-ext-wd0-s{s}-lr0")
        av = a_seed0 if s == 0 else final_val(f"S1-A-0.1-T_ext-s{s}-lr0")
        e.append(ev); a.append(av)
        rows.append({"seed": s, "E1_E": ev, "E1_A01": av})
    if any(v is None for v in e + a):
        print("INCOMPLETE", rows)
        return
    d = np.array(e) - np.array(a)
    obs = float(d.mean())
    signs = list(itertools.product([-1, 1], repeat=len(d)))
    perm = np.array([np.mean(np.array(signs[i]) * d) for i in range(len(signs))])
    p_one = float((perm <= obs + 1e-12).mean())
    rng = np.random.default_rng(0)
    boot = np.array([np.mean(rng.choice(d, size=len(d), replace=True)) for _ in range(20000)])
    out = {"n": len(d), "seeds": list(SEEDS), "E1_E": e, "E1_A01": a,
           "delta_E_minus_A01": d.tolist(), "mean_delta": obs,
           "sd_delta": float(d.std(ddof=1)),
           "t": float(obs / (d.std(ddof=1) / np.sqrt(len(d)))),
           "p_one_sided_exact_signflip": p_one, "n_permutations": len(signs),
           "bootstrap_95CI": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
           "pairs": rows}
    print(json.dumps(out, indent=2))
    (ROOT / "runs" / "g3" / "h7_primary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
