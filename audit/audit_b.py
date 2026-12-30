"""Audit part B (extra): H4 recompute, H7-E2 verification, dynamics trajectory, new_task overlap stats."""
from __future__ import annotations

import csv
import itertools
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
G1 = ROOT / "runs" / "g1"; G3 = ROOT / "runs" / "g3"; TOK = ROOT / "data" / "tok"
OUT = Path(__file__).resolve().parent
L_STAR = 3.1576595683638997; B = 20_000_000.0; TPP = 32768
LRS = [1e-4, 3e-4, 1e-3]; WDS = [0.01, 0.03, 0.1, 0.3, 1.0]
res = {}


def recs(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def finalval(run):
    v = [r["val_loss"] for r in recs(G3 / run / "train_log.jsonl") if "val_loss" in r]
    return v[-1] if v else None


# ---- H4 ----
E1 = {}
for wd in WDS:
    for s in range(5):
        E1[(wd, s)] = (finalval(f"S1-A-{wd:g}-T_ext-s{s}-lr0") if s else
                        json.loads(((G1 / "state.json") if (G1 / "state.json").exists() else (ROOT / "results" / "state.json")).read_text(encoding="utf-8"))["e1_calib"][f"e1_wd{wd:g}_24415_0.0001"])
y = np.array([E1[(wd, s)] for wd in WDS for s in range(5)])
x = np.log10(np.array([wd for wd in WDS for s in range(5)]))
sd = np.array([s for wd in WDS for s in range(5)])
X = np.column_stack([np.ones(25), x, x ** 2] + [(sd == s).astype(float) for s in range(1, 5)])
b, *_ = np.linalg.lstsq(X, y, rcond=None)
resid = y - X @ b; s2 = float(resid @ resid / (25 - 7)); cov = s2 * np.linalg.inv(X.T @ X)
se = np.sqrt(np.diag(cov))
means = {str(wd): float(np.mean([E1[(wd, s)] for s in range(5)])) for wd in WDS}
res["H4"] = {"quad": float(b[2]), "se": float(se[2]), "t": float(b[2] / se[2]),
             "p_one_sided_gt0": float(1 - stats.t.cdf(b[2] / se[2], 18)),
             "vertex": float(-b[1] / (2 * b[2])) if b[2] else None,
             "means": means,
             "ends_minus_best": float((means["0.01"] + means["1.0"]) / 2 - min(means.values()))}

# ---- H7 E2 verify ----
def curve(run):
    return {r["step"]: r["val_loss"] for r in recs(G3 / run / "train_log.jsonl") if "val_loss" in r}


def ttt_of(cs):
    common = set.intersection(*[set(c) for c in cs])
    env = {st: min(c[st] for c in cs) for st in common}
    for st in sorted(env):
        if env[st] <= L_STAR:
            T = st * TPP
            return (T, 1) if T <= B else (B, 0)
    return (B, 0)


tttE = {}; tttA = {}
for s in range(5):
    cs = [curve(f"SE-E-ext-wd0-s{s}-lr{i}") if False else None for i in range(3)]
    # E2 E rows run ids:
    cs = [curve(f"S2E-E-ext-wd0-s{s}-lr{i}") for i in range(3)]
    tttE[s] = ttt_of(cs)
    csA = [curve(f"S2-A-0.1-T_ext-s{s}-lr{i}") if s else
           {r["step"]: r["val_loss"] for r in recs(G1 / f"e2_wd0.1_24415_{[1e-4, 3e-4, 1e-3][i]:g}" / "train_log.jsonl") if "val_loss" in r}
           for i in range(3)]
    tttA[s] = ttt_of(csA)
d = np.array([tttE[s][0] - tttA[s][0] for s in range(5)])
signs = np.array(list(itertools.product([-1, 1], repeat=5)))
perm = (signs * d).mean(1)
res["H7_E2"] = {"ttt_E": {str(k): v[0] for k, v in tttE.items()},
                "ttt_A": {str(k): v[0] for k, v in tttA.items()},
                "mean_delta": float(d.mean()),
                "p_two_sided": float((np.abs(perm) >= abs(d.mean()) - 1e-15).mean()),
                "p_one_sided_E_faster": float((perm <= d.mean() + 1e-15).mean())}

# ---- dynamics trajectory from logs (param_norm at saves) ----
traj = {}
for wd in WDS:
    for s in range(5):
        run = G1 / f"a_wd{wd:g}_s0" if s == 0 else None
        if s > 0 and wd == 0.1:
            # tnorm half in g1, ext half in g2
            p1 = G1 / f"a_wd0.1_s{s}_tnorm"
            p2 = ROOT / "runs" / "g2" / f"A-0.1-s{s}"
            vals = {}
            for r in recs(p1 / "train_log.jsonl"):
                if "param_norm" in r and "saved" in r:
                    vals[r["step"]] = r["param_norm"]
            for r in recs(p2 / "train_log.jsonl"):
                if "param_norm" in r and "saved" in r:
                    vals[r["step"]] = r["param_norm"]
            traj[f"{wd}-{s}"] = vals
            continue
        p = (G1 / f"a_wd{wd:g}_s0") if s == 0 else (ROOT / "runs" / "g2" / f"A-{wd:g}-s{s}")
        vals = {r["step"]: r["param_norm"] for r in recs(p / "train_log.jsonl") if "param_norm" in r and "saved" in r}
        traj[f"{wd}-{s}"] = vals
Etr = {s: {r["step"]: r["param_norm"] for r in recs(ROOT / "runs" / "g2" / f"E-s{s}" / "train_log.jsonl")
          if "param_norm" in r and "saved" in r} for s in range(5)}
# mean norm trajectory by wd (available steps)
allsteps = sorted(set(st for k, v in traj.items() for st in v))
mean_norm = {}
for st in allsteps:
    for wd in WDS:
        vals = [traj[f"{wd}-{s}"].get(st) for s in range(5)]
        vals = [v for v in vals if v is not None]
        if len(vals) == 5:
            mean_norm.setdefault(str(wd), {})[st] = float(np.mean(vals))
res["norm_trajectory"] = {"by_wd": mean_norm, "E_saves": Etr}

# grad/loss/val summaries (from logs) for A by wd and E
def summ(paths):
    rs = []
    for p in paths:
        rs += recs(Path(p) / "train_log.jsonl")
    g = [r["grad_norm"] for r in rs if "grad_norm" in r]
    st = [r["step"] for r in rs if "grad_norm" in r]
    vd = {r["step"]: r["val_loss"] for r in rs if "val_loss" in r}
    ls = [r for r in rs if "loss" in r]
    early = [x for x, t in zip(g, st) if t <= 1000]
    late = [x for x, t in zip(g, st) if t >= 20000]
    return {"grad_early_mean": float(np.mean(early)) if early else None,
            "grad_late_mean": float(np.mean(late)) if late else None,
            "val_at_6100": vd.get(6100), "val_at_24400": vd.get(24400),
            "train_loss_first": ls[0]["loss"] if ls else None, "train_loss_last": ls[-1]["loss"] if ls else None,
            "n_loss_records": len(ls)}


def avg(seeds):
    out = {}
    for k in seeds[0]:
        vals = [x[k] for x in seeds if x.get(k) is not None]
        if vals:
            out[k] = float(np.mean(vals))
    return out


res["dynamics_summary"] = {}
for wd in WDS:
    seeds = []
    for s in range(5):
        if s == 0:
            seeds.append(summ([G1 / f"a_wd{wd:g}_s0"]))
        elif wd == 0.1:
            seeds.append(summ([G1 / f"a_wd0.1_s{s}_tnorm", ROOT / "runs" / "g2" / f"A-0.1-s{s}"]))
        else:
            seeds.append(summ([ROOT / "runs" / "g2" / f"A-{wd:g}-s{s}"]))
    res["dynamics_summary"][str(wd)] = avg(seeds)
Esum = [summ([ROOT / "runs" / "g2" / f"E-s{s}"]) for s in range(5)]
res["dynamics_summary"]["E"] = avg(Esum)

# ---- new_task_eval vs new_task overlap ----
N = 13; BASE = np.uint64(0x9E3779B185EBCA87)
def hashes(x):
    m = len(x) - N + 1; h = np.zeros(m, dtype=np.uint64)
    for j in range(N):
        h = h * BASE + x[j:j + m].astype(np.uint64)
    return h
a = np.memmap(TOK / "new_task_eval.bin", dtype=np.uint16, mode="r")
btr = np.memmap(TOK / "new_task.bin", dtype=np.uint16, mode="r")
ha = hashes(a); hb = np.sort(hashes(btr))
idx = np.searchsorted(hb, ha); idxc = np.minimum(idx, len(hb) - 1); eq = (hb[idxc] == ha) & (idx < len(hb))
diff = np.zeros(len(a) + 1, dtype=np.int32)
hp = np.nonzero(eq)[0]
diff[hp] += 1; diff[hp + N] -= 1
cov = np.cumsum(diff[:-1]) > 0
res["new_task_overlap"] = {"hit": int(eq.sum()), "positions": int(len(ha)), "covered": int(cov.sum()), "tokens": int(len(a))}

(OUT / "audit_results_b.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps({k: (res[k] if k not in ("norm_trajectory",) else {kk: (v if kk == "E_saves" else list(v.items())) for kk, v in res["norm_trajectory"].items()}) for k in ["H4", "H7_E2", "norm_trajectory", "dynamics_summary", "new_task_overlap"]}, indent=1)[:3500])
