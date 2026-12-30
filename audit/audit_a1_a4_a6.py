"""SFRT 1.0 Final Independent Audit — parts A1 (H7), A2 (H6 df), A3 (E2 survival), A4 (dynamics), A6 (Channel B).

Read-only: only reads raw logs/checkpoints/prereg; writes only into audit_final/.
"""
from __future__ import annotations

import csv
import itertools
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
G1 = ROOT / "runs" / "g1"
G2 = ROOT / "runs" / "g2"
G3 = ROOT / "runs" / "g3"
OUT = Path(__file__).resolve().parent
L_STAR = 3.1576595683638997
SESOI_E1 = 0.06420776965542793
SESOI_E2 = 2005401.6
B = 20_000_000.0
TPP = 32768
LRS = [1e-4, 3e-4, 1e-3]
WDS = [0.01, 0.03, 0.1, 0.3, 1.0]


def recs(p: Path):
    out = []
    if not p.exists():
        return out
    for l in p.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(l))
        except Exception:
            pass
    return out


def logpath(run: Path):
    return Path(run) / "train_log.jsonl"


def final_val(run: Path):
    v = [r["val_loss"] for r in recs(logpath(run)) if "val_loss" in r]
    return v[-1] if v else None


def curve(run: Path):
    return {r["step"]: r["val_loss"] for r in recs(logpath(run)) if "val_loss" in r}


def ols(X, y):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    n, p = X.shape
    s2 = float(resid @ resid / (n - p))
    cov = s2 * np.linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(cov))
    return beta, se, s2, n - p, float(resid @ resid)


def signflip(d, one_sided_left=True):
    d = np.asarray(d, float)
    obs = d.mean()
    n = len(d)
    signs = np.array(list(itertools.product([-1, 1], repeat=n)))
    perm = (signs * d).mean(axis=1)
    if one_sided_left:
        p1 = float((perm <= obs + 1e-15).mean())
    else:
        p1 = float((perm >= obs - 1e-15).mean())
    p2 = float((np.abs(perm) >= abs(obs) - 1e-15).mean())
    return obs, p1, p2, perm


res = {}

# ============================== A1: H7 ==============================
E = [final_val(G3 / f"SE-E-ext-wd0-s{s}-lr0") for s in range(5)]
A = [final_val(G1 / "e1_wd0.1_24415_0.0001")] + [final_val(G3 / f"S1-A-0.1-T_ext-s{s}-lr0") for s in range(1, 5)]
state_path = (G1 / "state.json") if (G1 / "state.json").exists() else (ROOT / "results" / "state.json")
state = json.loads(state_path.read_text(encoding="utf-8"))
a0_state = state["e1_calib"].get("e1_wd0.1_24415_0.0001")
d = np.array(E, float) - np.array(A, float)
obs, p1, p2, perm = signflip(d, one_sided_left=True)
rng = np.random.default_rng(0)
boot = np.array([np.mean(rng.choice(d, size=5, replace=True)) for _ in range(20000)])
res["A1_H7"] = {
    "E": E, "A": A, "seed0_state_equals_log": a0_state == A[0],
    "delta": d.tolist(), "mean_delta": float(obs), "sd": float(d.std(ddof=1)),
    "t": float(obs / (d.std(ddof=1) / math.sqrt(5))),
    "p_one_sided_pred": p1, "p_two_sided": p2,
    "boot_Ci_20k": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
    "sesoi": SESOI_E1,
    "loo": {},
}
for k in range(5):
    dd = np.delete(d, k)
    o, p1k, p2k, _ = signflip(dd, True)
    res["A1_H7"]["loo"][f"drop_seed{k}"] = {"mean": float(o), "p_one_sided": p1k, "p_two_sided": p2k}
res["A1_H7"]["drop_seed0_mean"] = float(d[1:].mean())
# verify E init ckpts == A-0.1 T_norm ckpts
init = [None] * 5
for s in range(5):
    r = recs(logpath(G2 / f"E-s{s}"))[0]
    init[s] = r["args"].get("resume") or r["args"].get("init_from")
res["A1_H7"]["E_init_ckpts"] = init
# compare with ckpt files of A-0.1 T_norm
a_tnorm = []
for s in range(5):
    a_tnorm.append(str(G1 / (f"a_wd0.1_s0" if s == 0 else f"a_wd0.1_s{s}_tnorm") / "ckpt_6104.pt"))
res["A1_H7"]["E_init_matches_A_tnorm_ckpt"] = [init[s].endswith(Path(a_tnorm[s]).name) and (f"a_wd0.1_s{s}" in init[s]) for s in range(5)]

# ============================== A2: H6 ==============================
sft_csv = (ROOT / "results" / "sft_run_list.csv") if (ROOT / "results" / "sft_run_list.csv").exists() else (ROOT / "sft_run_list.csv")
rows = list(csv.DictReader(open(sft_csv, encoding="utf-8")))
brows = [r for r in rows if r["channel"] == "B"]
brows2 = [r for r in brows if r["phase"] == "H6"]
cellsB = {}
for r in brows2:
    p = r["source_cell"].split("-")
    pre, post = float(p[1]), float(p[2])
    cellsB[(pre, post, int(r["seed"]))] = final_val(G3 / r["run_id"])
h6 = {}
for pre in [0.01, 0.1, 1.0]:
    for s in range(5):
        h6[(pre, 0.0, s)] = cellsB.get((pre, 0.0, s))
        h6[(pre, 0.1, s)] = cellsB.get((pre, 0.1, s))
        v = state["e1_calib"].get(f"e1_wd{pre:g}_6104_0.0001") if s == 0 else final_val(G3 / f"S1-A-{pre:g}-T_norm-s{s}-lr0")
        h6[(pre, 0.01, s)] = v
vals = [(k, v) for k, v in h6.items() if v is not None]
y = np.array([v for _, v in vals])
x = np.log10(np.array([k[0] for k, _ in vals]))
post = np.array([k[1] for k, _ in vals])
seed = np.array([k[2] for k, _ in vals])
d01 = (post == 0.01).astype(float); d1 = (post == 0.1).astype(float)
seedv = [(seed == s).astype(float) for s in range(1, 5)]
one = np.ones(len(y)); x2 = x ** 2
base = np.column_stack([one, x, d01, d1] + seedv)               # 8 params
int2 = np.column_stack([x * d01, x * d1])
full2 = np.column_stack([base, int2])                            # 10 params
full3 = np.column_stack([full2, x2, x2 * d01, x2 * d1])          # 13 params
full4 = np.column_stack([base, x * d01, x * d1, x2 * d01, x2 * d1])  # 12 params = doc's 4 df


def ftest(red, full, y):
    br, _, _, dfr, sser = ols(red, y)
    bf, _, _, dff, ssef = ols(full, y)
    q = full.shape[1] - red.shape[1]
    F = ((sser - ssef) / q) / (ssef / dff)
    return {"F": float(F), "df1": int(q), "df2": int(dff), "p": float(1 - stats.f.cdf(F, q, dff))}


cells_mean = {}
for pre in [0.01, 0.1, 1.0]:
    for post in [0.0, 0.01, 0.1]:
        vs = [h6[(pre, post, s)] for s in range(5)]
        cells_mean[f"{pre}-{post}"] = float(np.mean(vs)) if all(v is not None for v in vs) else None
res["A2_H6"] = {
    "n_obs": int(len(y)), "cells": cells_mean,
    "primary_2df_registered": ftest(base, full2, y),
    "g6_3df_secondary_correct_df": ftest(full2, full3, y),
    "doc_4df_secondary": ftest(base, full4, y),
    "g6_3df_reported_using_df37": {"F": None, "note": "g6_analysis used dfr6=37 in denominator for the 3 df test; correct df2=32"},
    "post_main_effect_2df": ftest(np.column_stack([one, x] + seedv), base, y),
}
# reproduce g6 numbers exactly (SST etc)
b_f2, _, s2_f2, df_f2, sse_f2 = ols(full2, y)
b_f3, _, s2_f3, df_f3, sse_f3 = ols(full3, y)
F_g6 = ((sse_f2 - sse_f3) / 3) / (sse_f3 / 37)
res["A2_H6"]["g6_3df_reported_using_df37"] = {"F": float(F_g6), "p": float(1 - stats.f.cdf(F_g6, 3, 37)),
                                              "note": "denominator df used by g6_analysis = 37 (should be 32)"}
# whether primary full's interaction terms actually all included: check coefs significance
res["A2_H6"]["primary_coefs"] = b_f2.tolist()
# B run args check
bargs = []
for r in brows2:
    a = recs(logpath(G3 / r["run_id"]))[0]["args"]
    bargs.append({"run": r["run_id"], "wd": a["wd"], "lr": a["lr"], "steps": a["steps"],
                  "init_from": a["init_from"], "seed": a["seed"], "schedule": a["schedule"]})
ok_wd = all(abs(float(x["wd"]) - float(r["post_wd"])) < 1e-12 for x, r in zip(bargs, brows2))
ok_lr = all(abs(float(x["lr"]) - 1e-4) < 1e-12 for x in bargs)
res["A2_H6"]["B_runs"] = {"n": len(bargs), "all_wd_match_post_wd": ok_wd, "all_lr_1e-4": ok_lr,
                           "sample": bargs[:3],
                           "n_pre_levels": len(set(round(k[0], 2) for k in h6)),
                           "n_post_levels": len(set(round(k[1], 2) for k in h6)),
                           "n_seeds": len(set(k[2] for k in h6))}

# ============================== A3: E2 ==============================
def km(times, events):
    t = np.asarray(times, float); e = np.asarray(events, int)
    uniq = np.unique(t); S = 1.0; out = []
    for u in uniq:
        n = int((t >= u).sum()); dd = int(((t == u) & (e == 1)).sum())
        if dd > 0:
            S *= 1 - dd / n
        out.append((float(u), float(S)))
    return out


def rmst(times, events, B=20_000_000.0):
    c = km(times, events); tot = 0.0; pt = 0.0; ps = 1.0
    for u, s in c:
        if u >= B:
            break
        tot += ps * (u - pt); pt, ps = u, s
    tot += ps * (B - pt)
    return tot


def tt_of(env):
    for s in sorted(env):
        if env[s] <= L_STAR:
            T = s * TPP
            return (T, 1) if T <= B else (B, 0)
    return (B, 0)


e2rows = [r for r in rows if r["phase"] == "E2" and r["channel"] == "A"]
E2 = {}
for r in e2rows:
    p = r["source_cell"].split("-")
    wd, prog = float(p[1]), p[2]
    s = int(r["seed"]); lr = float(r["lr"])
    if r["g1_calib"] == "yes":
        step = 6104 if prog == "T_norm" else 24415
        c = curve(G1 / f"e2_wd{wd:g}_{step}_{lr:g}")
    else:
        c = curve(G3 / r["run_id"])
    E2[(wd, prog, s, lr)] = c
stepsets = {tuple(sorted(c)) for c in E2.values() if c}
ttt = {}
for wd in WDS:
    for prog in ["T_norm", "T_ext"]:
        for s in range(5):
            cs = [E2.get((wd, prog, s, lr)) for lr in LRS]
            if any(not c for c in cs):
                continue
            common = set(cs[0])
            for c in cs[1:]:
                common &= set(c)
            env = {st: min(c[st] for c in cs) for st in common}
            ttt[(wd, prog, s)] = tt_of(env)
nc = sum(1 for v in ttt.values() if v[1] == 0)
cell_rmst = {}
for wd in WDS:
    for prog in ["T_norm", "T_ext"]:
        v = [ttt[(wd, prog, s)] for s in range(5)]
        cell_rmst[(wd, prog)] = rmst([a for a, _ in v], [b for _, b in v])
dw = {wd: cell_rmst[(wd, "T_ext")] - cell_rmst[(wd, "T_norm")] for wd in WDS}
mean_d = float(np.mean(list(dw.values())))
rng2 = np.random.default_rng(0)
boots = []
for _ in range(5000):
    idx = rng2.integers(0, 5, 5)
    dd = []
    for wd in WDS:
        for prog in ["T_norm", "T_ext"]:
            pass
        vn = [ttt[(wd, "T_norm", s)] for s in idx]
        ve = [ttt[(wd, "T_ext", s)] for s in idx]
        dd.append(rmst([a for a, _ in ve], [b for _, b in ve]) - rmst([a for a, _ in vn], [b for _, b in vn]))
    boots.append(np.mean(dd))
boots = np.array(boots)
xw = np.log10(np.array(WDS)); yw = np.array([dw[w] for w in WDS])
Xw = np.column_stack([np.ones(5), xw, xw ** 2])
bw, sew, s2w, dfw, ssew = ols(Xw, yw)
Fj = ((yw - yw.mean()) @ (yw - yw.mean()) - ssew) / 2 / s2w
# alternative per-seed 25-value form: Delta_{w,s} = T_ext - T_norm (observed T; censored at B)
alt = []
for wd in WDS:
    for s in range(5):
        alt.append(ttt[(wd, "T_ext", s)][0] - ttt[(wd, "T_norm", s)][0])
alt = np.array(alt)
x25 = np.log10(np.array([wd for wd in WDS for s in range(5)]))
sd25 = np.array([s for wd in WDS for s in range(5)])
X25 = np.column_stack([np.ones(25)] + [(sd25 == s).astype(float) for s in range(1, 5)])
b25, se25, s2_25, df25, sse25 = ols(X25, alt)
X25b = np.column_stack([np.ones(25), x25, x25 ** 2] + [(sd25 == s).astype(float) for s in range(1, 5)])
b25b, se25b, s2_25b, df25b, sse25b = ols(X25b, alt)
# censoring sensitivity
def recode_cens_as_event():
    v = {}
    for k, (T, ev) in ttt.items():
        v[k] = (T, 1)
    return v

c2 = {}
for wd in WDS:
    for prog in ["T_norm", "T_ext"]:
        v = [ttt[(wd, prog, s)] for s in range(5)]
        c2[(wd, prog)] = rmst([a for a, _ in v], [1 for _ in v])
dw2 = {wd: c2[(wd, "T_ext")] - c2[(wd, "T_norm")] for wd in WDS}
unc = [k for k, v in ttt.items() if v[1] == 1]
res["A3_E2"] = {
    "n_e2_runs": len(e2rows), "n_curves": len(E2), "eval_step_sets": len(stepsets),
    "eval_steps_first_last": [sorted(stepsets)[0][:3], sorted(stepsets)[0][-3:]] if stepsets else None,
    "n_ttt": len(ttt), "n_censored": nc, "censored_fraction": nc / max(1, len(ttt)),
    "censored_by_cell": {f"{wd}-{prog}": sum(1 for s in range(5) if ttt[(wd, prog, s)][1] == 0) for wd in WDS for prog in ["T_norm", "T_ext"]},
    "cell_rmst": {f"{k[0]}-{k[1]}": v for k, v in cell_rmst.items()},
    "Delta_RMST_mean": mean_d, "boot_CI": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
    "p_mean_le0": float((boots <= 0).mean()),
    "H3_coef": bw.tolist(), "H3_se": sew.tolist(),
    "H3_p_quad_lt0_t_df2": float(stats.t.cdf(bw[2] / sew[2], dfw)),
    "H3_F_joint_2df": float(Fj), "H3_p_joint": float(1 - stats.f.cdf(Fj, 2, dfw)),
    "alt25_H2_intercept": float(b25[0]), "alt25_H2_se": float(se25[0]),
    "alt25_H2_p_one_sided": float(1 - stats.t.cdf(b25[0] / se25[0], df25)),
    "alt25_H3_quad": float(b25b[2]), "alt25_H3_p_one_sided_lt0": float(stats.t.cdf(b25b[2] / se25b[2], df25b)),
    "cens_as_event_mean_delta": float(np.mean(list(dw2.values()))),
    "uncensored_n": len(unc),
}

# ============================== A4: dynamics ==============================
import torch  # noqa: E402
import sys
sys.path.insert(0, str((ROOT / "code") if (ROOT / "code").exists() else (ROOT / "scripts")))
from train_lm import LM  # noqa: E402
_DECAY_NAMES = [n for n, p in LM().named_parameters() if p.ndim >= 2]

Apath = {}
for wd in WDS:
    for s in range(5):
        Apath[(wd, s)] = (G1 / f"a_wd{wd:g}_s0") if s == 0 else (G2 / f"A-{wd:g}-s{s}")
A_tnorm_ck = {}
for wd in WDS:
    for s in range(5):
        if s == 0:
            A_tnorm_ck[(wd, s)] = G1 / f"a_wd{wd:g}_s0" / "ckpt_6104.pt"
        elif wd == 0.1:
            A_tnorm_ck[(wd, s)] = G1 / f"a_wd0.1_s{s}_tnorm" / "ckpt_6104.pt"
        else:
            A_tnorm_ck[(wd, s)] = G2 / f"A-{wd:g}-s{s}" / "ckpt_6104.pt"

def decay_stats(ck1, ck2):
    m1 = ck1["model"]; m2 = ck2["model"]
    ks = [k for k in _DECAY_NAMES if k in m1]  # decay group (matches train_lm.param_norm)
    dnorm = float(torch.sqrt(sum(((m2[k].float() - m1[k].float()) ** 2).sum() for k in ks)).item())
    n1 = float(torch.sqrt(sum((m1[k].float() ** 2).sum() for k in ks)).item())
    n2 = float(torch.sqrt(sum((m2[k].float() ** 2).sum() for k in ks)).item())
    return n1, n2, dnorm, ck1.get("param_norm")


dyn = {}
for wd in WDS:
    for s in range(5):
        p6104 = A_tnorm_ck[(wd, s)]
        p24415 = Apath[(wd, s)] / "ckpt_24415.pt"
        ck1 = torch.load(p6104, map_location="cpu")
        ck2 = torch.load(p24415, map_location="cpu")
        n1, n2, dnorm, stored = decay_stats(ck1, ck2)
        dyn[f"{wd}-{s}"] = {"param_norm_6104": n1, "param_norm_24415": n2,
                             "stored_param_norm_6104": stored,
                             "delta_norm": dnorm, "relative_update": dnorm / n1,
                             "ratio": n2 / n1}
E_dyn = {}
for s in range(5):
    p6104 = A_tnorm_ck[(0.1, s)]
    p24415 = G2 / f"E-s{s}" / "ckpt_24415.pt"
    ck1 = torch.load(p6104, map_location="cpu"); ck2 = torch.load(p24415, map_location="cpu")
    n1, n2, dnorm, stored = decay_stats(ck1, ck2)
    E_dyn[f"E-{s}"] = {"param_norm_6104": n1, "param_norm_24415": n2,
                       "stored_param_norm_6104": stored,
                       "delta_norm": dnorm, "relative_update": dnorm / n1, "ratio": n2 / n1}
# training/val loss and grad_norm summaries (per wd mean over seeds)
summ = {}
for wd in WDS:
    gl = []; losses = []; valn = []; vale = []
    for s in range(5):
        rec = recs(logpath(Apath[(wd, s)]))
        for r in rec:
            if "grad_norm" in r:
                gl.append((r["step"], r["grad_norm"]))
        vd = {r["step"]: r.get("val_loss") for r in rec if "val_loss" in r}
        valn.append(vd.get(6100))
        vale.append(vd.get(24400) if vd.get(24400) is not None else vd.get(24400))
        ls = [r for r in rec if "loss" in r]
        if ls:
            losses.append((ls[0].get("loss"), ls[-1].get("loss")))
    summ[str(wd)] = {
        "grad_mean_early": float(np.mean([g for st, g in gl if st <= 1000])) if gl else None,
        "grad_mean_late": float(np.mean([g for st, g in gl if st >= 20000])) if gl else None,
        "val_6100_mean": float(np.nanmean([v for v in valn if v is not None])),
        "val_24400_mean": float(np.nanmean([v for v in vale if v is not None])),
        "train_loss_first_last_seedmean": [float(np.mean([x[0] for x in losses])), float(np.mean([x[1] for x in losses]))] if losses else None,
    }
# cumulative WD dose (analytic lr schedule)
def lr_at(s, peak=6e-4, lmin=6e-5, S=6104, warm=122, dec_start=5493):
    if s < warm:
        return peak * s / warm
    if s < dec_start:
        return peak
    if s < S:
        return lmin + (peak - lmin) * 0.5 * (1 + math.cos(math.pi * (s - dec_start) / (S - dec_start)))
    return lmin

norms = []
for s in range(6104):
    norms.append(lr_at(s))
sum_norm = sum(norms)
dose = {str(wd): {"norm_phase_sum_lr_times_wd": float(sum_norm * wd),
                  "ext_phase_sum_lr_times_wd": float(18311 * 6e-5 * wd)} for wd in WDS}
dose["E"] = {"norm_phase_sum_lr_times_wd": float(sum_norm * 0.1), "ext_phase_sum_lr_times_wd": 0.0}

res["A4_dynamics"] = {
    "A": dyn, "E": E_dyn,
    "param_norm_change_by_wd": {str(wd): {
        "mean_norm_6104": float(np.mean([dyn[f"{wd}-{s}"]["param_norm_6104"] for s in range(5)])),
        "mean_norm_24415": float(np.mean([dyn[f"{wd}-{s}"]["param_norm_24415"] for s in range(5)])),
        "mean_relative_update": float(np.mean([dyn[f"{wd}-{s}"]["relative_update"] for s in range(5)])),
    } for wd in WDS},
    "E_relative_update_mean": float(np.mean([E_dyn[f"E-{s}"]["relative_update"] for s in range(5)])),
    "summaries": summ, "dose": dose,
    "note": "param norm change is not a measure of plasticity",
}

# ============================== A6: Channel B ==============================
res["A6_channelB"] = {
    "B_rows": len(brows), "B_H6_rows": len(brows2),
    "source_cells": sorted(set(r["source_cell"] for r in brows2)),
    "lr_set": sorted(set(r["lr"] for r in brows2)),
    "post_wd_set": sorted(set(r["post_wd"] for r in brows2)),
    "H6_cells_total": 9, "H6_shared_post001_from_A": "3 cells x 5 seeds (S1-A-{0.01,0.1,1.0}-T_norm-s{seed}-lr0; seed0 from g1 e1_calib)",
    "H6_scope": "T_norm only; pre in {0.01,0.1,1.0}; post in {0,0.01,0.1}; E1 only (no E2, no T_ext; pre 0.03/0.3 excluded)",
}

(OUT / "audit_results_a1_a4_a6.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
print("wrote", OUT / "audit_results_a1_a4_a6.json")
print(json.dumps({k: (v if k not in ("A2_H6", "A3_E2", "A4_dynamics", "A6_channelB") else "see file") for k, v in res.items()}, indent=1)[:1500])
print("A2:", json.dumps({k: res["A2_H6"][k] for k in ["primary_2df_registered", "g6_3df_secondary_correct_df", "doc_4df_secondary", "g6_3df_reported_using_df37", "post_main_effect_2df"]}, indent=1))
print("A3:", json.dumps({k: res["A3_E2"][k] for k in ["n_ttt", "n_censored", "censored_fraction", "Delta_RMST_mean", "boot_CI", "H3_coef", "H3_p_quad_lt0_t_df2", "H3_F_joint_2df", "H3_p_joint", "alt25_H2_intercept", "alt25_H2_p_one_sided", "alt25_H3_quad", "alt25_H3_p_one_sided_lt0", "cens_as_event_mean_delta", "uncensored_n"]}, indent=1))
print("A4 norms by wd:", json.dumps(res["A4_dynamics"]["param_norm_change_by_wd"], indent=1))
print("A4 E rel update:", res["A4_dynamics"]["E_relative_update_mean"])
print("A6:", json.dumps(res["A6_channelB"], indent=1)[:800])
