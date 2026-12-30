"""Follow-up analyses requested by the audit (v1.0.2):
 - H2 start-loss ANCOVA (E2)
 - E2 secondary: KM, log-rank, reach-fraction AUC
 - H4(T_norm) secondary
Read-only on sfrt/runs; writes audit_final/followup_v102.json.
"""
from __future__ import annotations
import json, math
from pathlib import Path
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
G1 = ROOT / "runs" / "g1"; G3 = ROOT / "runs" / "g3"; OUT = Path(__file__).resolve().parent
WDS = [0.01, 0.03, 0.1, 0.3, 1.0]
LRS = [1e-4, 3e-4, 1e-3]
SEEDS = range(5)
L_STAR = 3.1576595683638997
B = 20_000_000.0
TPP = 32768
STATE_PATH = (G1 / "state.json") if (G1 / "state.json").exists() else (ROOT / "results" / "state.json")
STATE = json.loads(STATE_PATH.read_text(encoding="utf-8"))


def recs(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def curve(run):
    return {r["step"]: r["val_loss"] for r in recs(G3 / run / "train_log.jsonl") if "val_loss" in r}


def e2curve(wd, prog, s, lr):
    if s == 0:
        step = 6104 if prog == "T_norm" else 24415
        return {r["step"]: r["val_loss"] for r in recs(G1 / f"e2_wd{wd:g}_{step}_{lr:g}" / "train_log.jsonl") if "val_loss" in r}
    return curve(f"S2-A-{wd:g}-{prog}-s{s}-lr{int(round(math.log10(lr)*1))}")


def e2curve_g3(wd, prog, s, i):
    return curve(f"S2-A-{wd:g}-{prog}-s{s}-lr{i}")


def env_of(wd, prog, s):
    if s == 0:
        step = 6104 if prog == "T_norm" else 24415
        cs = []
        for lr in LRS:
            p = G1 / f"e2_wd{wd:g}_{step}_{lr:g}" / "train_log.jsonl"
            cs.append({r["step"]: r["val_loss"] for r in recs(p) if "val_loss" in r})
    else:
        cs = [e2curve_g3(wd, prog, s, i) for i in range(3)]
    common = set(cs[0])
    for c in cs[1:]:
        common &= set(c)
    return {st: min(c[st] for c in cs) for st in sorted(common)}


def ttt_of(env):
    for st in sorted(env):
        if env[st] <= L_STAR:
            T = st * TPP
            return (T, 1) if T <= B else (B, 0)
    return (B, 0)


def ols(X, y):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ beta; n, p = X.shape
    s2 = float(r @ r / (n - p)); cov = s2 * np.linalg.inv(X.T @ X)
    return beta, np.sqrt(np.diag(cov)), n - p


rows = []
steps_all = None
for wd in WDS:
    for prog in ["T_norm", "T_ext"]:
        for s in SEEDS:
            env = env_of(wd, prog, s)
            T, ev = ttt_of(env)
            start = env.get(12)
            rows.append((wd, prog, s, T, start))
            if steps_all is None:
                steps_all = sorted(env)

y = np.array([r[3] for r in rows], float)
prog = np.array([1.0 if r[1] == "T_ext" else 0.0 for r in rows])
start = np.array([r[4] for r in rows], float)
wd = np.array([r[0] for r in rows]); seed = np.array([r[2] for r in rows])
one = np.ones(len(y))
wdd = [(wd == w).astype(float) for w in WDS[1:]]
sdd = [(seed == s).astype(float) for s in range(1, 5)]
Xmod = np.column_stack([one, prog] + wdd + sdd)
Xfull = np.column_stack([Xmod, start])
b0, se0, df0 = ols(Xmod, y)
b1, se1, df1 = ols(Xfull, y)
res = {}
res["H2_ANCOVA"] = {
    "n": len(y),
    "unadjusted_mean_diff_tokens": float(y[prog == 1].mean() - y[prog == 0].mean()),
    "coef_prog_no_start": float(b0[1]), "se_no_start": float(se0[1]), "t_no_start": float(b0[1] / se0[1]),
    "coef_prog_with_start": float(b1[1]), "se_with_start": float(se1[1]),
    "t_with_start": float(b1[1] / se1[1]),
    "p_with_start_two_sided": float(2 * (1 - stats.t.cdf(abs(b1[1] / se1[1]), df1))),
    "coef_start": float(b1[-1]), "t_start": float(b1[-1] / se1[-1]),
    "start_loss_mean_ext": float(start[prog == 1].mean()),
    "start_loss_mean_norm": float(start[prog == 0].mean()),
    "note": "start loss = envelope loss at first eval step 12; delta tokens (not RMST, no censoring)",
}

# ---- E2 secondary: KM, log-rank, reach-fraction AUC ----
def km(times, events):
    t = np.asarray(times, float); e = np.asarray(events, int)
    out = []; S = 1.0
    for u in sorted(set(t)):
        n = (t >= u).sum(); d = ((t == u) & (e == 1)).sum()
        if d > 0:
            S *= 1 - d / n
        out.append([float(u), float(S)])
    return out


def logrank(a, b):
    ta, ea = np.array([x[0] for x in a], float), np.array([x[1] for x in a], int)
    tb, eb = np.array([x[0] for x in b], float), np.array([x[1] for x in b], int)
    ts = sorted(set(ta) | set(tb))
    O = E = V = 0.0
    for t in ts:
        n1 = (ta >= t).sum(); n2 = (tb >= t).sum(); n = n1 + n2
        d1 = ((ta == t) & (ea == 1)).sum(); d2 = ((tb == t) & (eb == 1)).sum(); d = d1 + d2
        if d == 0:
            continue
        O += d1; E += d * n1 / n
        if n > 1:
            V += d * (n - d) * n1 * n2 / (n * n * (n - 1))
    chi = (O - E) ** 2 / V if V > 0 else 0.0
    return float(chi), float(1 - stats.chi2.cdf(chi, 1))

ttt = {(r[0], r[1], r[2]): (r[3], 1) for r in rows}
sec = {"km": {}, "logrank": {}}
for wd_ in WDS:
    for prog_ in ["T_norm", "T_ext"]:
        v = [ttt[(wd_, prog_, s)] for s in SEEDS]
        sec["km"][f"{wd_}-{prog_}"] = km([x[0] for x in v], [x[1] for x in v])
    a = [ttt[(wd_, "T_norm", s)] for s in SEEDS]
    b = [ttt[(wd_, "T_ext", s)] for s in SEEDS]
    chi, p = logrank(a, b)
    sec["logrank"][str(wd_)] = {"chi2": chi, "p": p}
alln = [ttt[(w_, "T_norm", s)] for w_ in WDS for s in SEEDS]
alle = [ttt[(w_, "T_ext", s)] for w_ in WDS for s in SEEDS]
chi, p = logrank(alln, alle)
sec["logrank"]["pooled"] = {"chi2": chi, "p": p}
# reach-fraction AUC: mean over eval steps of fraction of seeds already reached L*
auc = {}
for wd_ in WDS:
    for prog_ in ["T_norm", "T_ext"]:
        arr = []
        for s in SEEDS:
            T, _ = ttt[(wd_, prog_, s)]
            arr.append([1.0 if st * TPP >= T else 0.0 for st in steps_all])
        auc[f"{wd_}-{prog_}"] = float(np.mean(np.array(arr).mean(axis=0)))
sec["reach_auc_mean_over_eval_steps"] = auc
res["E2_secondary"] = sec

# ---- H4(T_norm) secondary ----
e1 = {}
for wd_ in WDS:
    for s in SEEDS:
        if s == 0:
            v = STATE["e1_calib"].get(f"e1_wd{wd_:g}_6104_0.0001")
        else:
            v = [r["val_loss"] for r in recs(G3 / f"S1-A-{wd_:g}-T_norm-s{s}-lr0" / "train_log.jsonl") if "val_loss" in r][-1]
        e1[(wd_, s)] = v
yy = np.array([e1[(w_, s)] for w_ in WDS for s in SEEDS], float)
xx = np.log10(np.array([w_ for w_ in WDS for s in SEEDS], float))
ss = np.array([s for w_ in WDS for s in SEEDS])
Xh = np.column_stack([np.ones(25), xx, xx ** 2] + [(ss == s).astype(float) for s in range(1, 5)])
bh, seh, dfh = ols(Xh, yy)
means_n = {str(w_): float(np.mean([e1[(w_, s)] for s in SEEDS])) for w_ in WDS}
res["H4_T_norm_secondary"] = {
    "quad": float(bh[2]), "se": float(seh[2]), "t": float(bh[2] / seh[2]),
    "p_one_sided_gt0": float(1 - stats.t.cdf(bh[2] / seh[2], dfh)),
    "means": means_n,
    "note": "2.5 lists T_norm H4 as secondary; reported here post-audit; not confirmatory"
}

(OUT / "followup_v102.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps({k: res[k] for k in ["H2_ANCOVA", "H4_T_norm_secondary"]}, indent=1))
print("logrank pooled", res["E2_secondary"]["logrank"]["pooled"])
print("logrank by wd", res["E2_secondary"]["logrank"])
print("reach auc", {k: round(v, 3) for k, v in res["E2_secondary"]["reach_auc_mean_over_eval_steps"].items()})
