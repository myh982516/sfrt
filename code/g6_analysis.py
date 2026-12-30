"""G6 analysis (SFRT 2.6): formal preregistered analyses + clearly-labelled exploratory.

Preregistered family (replication): H2, H3, H4, H6; H7 primary (E1, already in H7_RESULT);
H7 secondary (E2); secondary V; diagnostic E3.
Exploratory: argmin-WD shift across progress; Delta-E1(log WD) interaction.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
G1 = ROOT / "runs" / "g1"
G3 = ROOT / "runs" / "g3"
WD = [0.01, 0.03, 0.1, 0.3, 1.0]
LRS = [1e-4, 3e-4, 1e-3]
SEEDS = [0, 1, 2, 3, 4]
L_STAR = 3.1576595683638997
SESOI_E1 = 0.06420776965542793
SESOI_E2 = 2005401.6
B = 20_000_000.0
TPP = 32768
STATE_PATH = (G1 / "state.json") if (G1 / "state.json").exists() else (ROOT / "results" / "state.json")
STATE = json.loads(STATE_PATH.read_text(encoding="utf-8"))


def read_recs(p):
    out = []
    if not p.exists():
        return out
    for l in p.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(l))
        except Exception:
            pass
    return out


def last_val(outdir):
    v = [r["val_loss"] for r in read_recs(Path(outdir) / "train_log.jsonl") if "val_loss" in r]
    return v[-1] if v else None


def read_curve(outdir):
    d = {}
    for r in read_recs(Path(outdir) / "train_log.jsonl"):
        if "val_loss" in r:
            d[r["step"]] = r["val_loss"]
    return d


def parse_A(sc):
    p = sc.split("-")
    return float(p[1]), p[2]  # wd, progress


def parse_B(sc):
    p = sc.split("-")
    return float(p[1]), float(p[2])  # pre, post


def build():
    sft_csv = (ROOT / "results" / "sft_run_list.csv") if (ROOT / "results" / "sft_run_list.csv").exists() else (ROOT / "sft_run_list.csv")
    rows = list(csv.DictReader(open(sft_csv, encoding="utf-8")))
    data = {"A_e1": {}, "A_e2": {}, "E_e1": {}, "E_e2": {}, "H6": {}}
    for r in rows:
        ph, ch = r["phase"], r["channel"]
        if ph == "X":
            continue
        seed = int(r["seed"])
        lr = LRS[0] if r["lr"].strip() == "lr*" else float(r["lr"])
        if ch == "A":
            wd, prog = parse_A(r["source_cell"])
            step = 6104 if prog == "T_norm" else 24415
            if ph == "E1":
                if r["g1_calib"] == "yes":
                    v = STATE["e1_calib"].get(f"e1_wd{wd:g}_{step}_{lr:g}")
                else:
                    v = last_val(G3 / r["run_id"])
                data["A_e1"][(wd, prog, seed, lr)] = v
            elif ph == "E2":
                if r["g1_calib"] == "yes":
                    cal = f"e2_wd{wd:g}_{step}_{lr:g}"
                    data["A_e2"][(wd, prog, seed, lr)] = read_curve(G1 / cal)
                else:
                    data["A_e2"][(wd, prog, seed, lr)] = read_curve(G3 / r["run_id"])
        elif ch == "E":
            if ph == "E1":
                data["E_e1"][(seed, lr)] = last_val(G3 / r["run_id"])
            elif ph == "E2":
                data["E_e2"][(seed, lr)] = read_curve(G3 / r["run_id"])
        elif ch == "B":
            pre, post = parse_B(r["source_cell"])
            data["H6"][(pre, post, seed)] = last_val(G3 / r["run_id"])
    return data


def ttt_from_curves(curves):
    steps = sorted(set.intersection(*[set(c) for c in curves.values()]))
    env = {s: min(c[s] for c in curves.values()) for s in steps}
    for s in steps:
        if env[s] <= L_STAR:
            T = s * TPP
            return (float(T), 1) if T <= B else (B, 0.0)
    return float(B), 0.0


def km(times, events):
    t = np.asarray(times, float); e = np.asarray(events, int)
    uniq = np.unique(t); S = 1.0; out = []
    for u in uniq:
        n = int((t >= u).sum()); d = int(((t == u) & (e == 1)).sum())
        if n > 0 and d > 0:
            S *= 1 - d / n
        out.append((float(u), float(S)))
    return out


def rmst(times, events, B=B):
    t = np.asarray(times, float); e = np.asarray(events, int)
    curve = km(t, e); tot = 0.0; pt = 0.0; ps = 1.0
    for u, s in curve:
        if u >= B:
            break
        tot += ps * (u - pt); pt, ps = u, s
    tot += ps * (B - pt)
    return float(tot)


def ols(X, y):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    n, p = X.shape
    s2 = float(resid @ resid / (n - p))
    cov = s2 * np.linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(cov))
    return beta, se, s2, n - p, float(resid @ resid)


def main():
    d = build()
    res = {}
    A_e1 = d["A_e1"]; A_e2 = d["A_e2"]

    # ---------- H4: E1(T_ext) ~ poly(log WD,2) + C(seed) ----------
    rows_ = [(wd, s, A_e1[(wd, "T_ext", s, 1e-4)]) for wd in WD for s in SEEDS]
    rows_ = [r for r in rows_ if r[2] is not None]
    x = np.log10(np.array([r[0] for r in rows_])); y = np.array([r[2] for r in rows_])
    sd = np.array([r[1] for r in rows_])
    X = np.column_stack([np.ones(len(y)), x, x ** 2] + [(sd == s).astype(float) for s in SEEDS[1:]])
    beta, se, s2, dfr, sse = ols(X, y)
    tq = beta[2] / se[2]
    p_quad_one = float(1 - stats.t.cdf(tq, dfr))
    vertex = -beta[1] / (2 * beta[2]) if beta[2] != 0 else float("nan")
    means = {wd: float(np.mean([A_e1[(wd, "T_ext", s, 1e-4)] for s in SEEDS])) for wd in WD}
    best_wd = min(means, key=means.get)
    ends = (means[WD[0]] + means[WD[-1]]) / 2
    gap = ends - means[best_wd]
    res["H4"] = {"quad_coef": float(beta[2]), "se": float(se[2]), "t": float(tq), "df": int(dfr),
                 "p_one_sided_quad_gt0": p_quad_one, "vertex_log10": float(vertex),
                 "vertex_inside_5": bool(np.log10(WD[0]) < vertex < np.log10(WD[-1])),
                 "means": means, "best_wd": best_wd, "endpoints_minus_best": gap,
                 "sesoi": SESOI_E1,
                 "support": bool(p_quad_one < 0.05 and vertex > np.log10(WD[0]) and vertex < np.log10(WD[-1]) and gap >= SESOI_E1)}

    # ---------- H2/H3 via E2 (tokens-to-target, RMST) ----------
    ttt = {}  # (wd,prog,seed) -> (T,event)
    for wd in WD:
        for prog in ["T_norm", "T_ext"]:
            for s in SEEDS:
                cs = {lr: A_e2[(wd, prog, s, lr)] for lr in LRS if (wd, prog, s, lr) in A_e2}
                if len(cs) == 3 and all(cs.values()):
                    ttt[(wd, prog, s)] = ttt_from_curves(cs)
    cell_rmst = {}
    for wd in WD:
        for prog in ["T_norm", "T_ext"]:
            vals = [ttt[(wd, prog, s)] for s in SEEDS if (wd, prog, s) in ttt]
            if len(vals) == 5:
                cell_rmst[(wd, prog)] = rmst([v[0] for v in vals], [v[1] for v in vals], B)
    dw = {wd: cell_rmst[(wd, "T_ext")] - cell_rmst[(wd, "T_norm")] for wd in WD}
    mean_d = float(np.mean(list(dw.values())))
    rng = np.random.default_rng(0)
    boot = []
    for _ in range(2000):
        idx = rng.integers(0, 5, 5)
        dd = []
        for wd in WD:
            to = [ttt[(wd, p, SEEDS[i])] for i in idx for p in ["T_norm", "T_ext"]]
            # recompute cell rmst with resampled seeds (paired indices)
            for p in ["T_norm", "T_ext"]:
                pass
            vals_n = [ttt[(wd, "T_norm", SEEDS[i])] for i in idx]
            vals_e = [ttt[(wd, "T_ext", SEEDS[i])] for i in idx]
            dn = rmst([v[0] for v in vals_n], [v[1] for v in vals_n], B)
            de = rmst([v[0] for v in vals_e], [v[1] for v in vals_e], B)
            dd.append(de - dn)
        boot.append(float(np.mean(dd)))
    boot = np.array(boot)
    res["H2"] = {"Delta_RMST_by_wd": dw, "mean": mean_d,
                 "boot_95CI": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                 "p_one_sided_mean_le0": float((boot <= 0).mean()),
                 "cell_rmst": {f"{k[0]}-{k[1]}": v for k, v in cell_rmst.items()},
                 "sesoi_e2": SESOI_E2}
    xw = np.log10(np.array(WD)); yw = np.array([dw[w] for w in WD])
    Xw = np.column_stack([np.ones(5), xw, xw ** 2])
    bw, sew, s2w, dfw, ssew = ols(Xw, yw)
    tq3 = bw[2] / sew[2]
    p_q3_one = float(stats.t.cdf(tq3, dfw))  # left tail (<0)
    # 2 df joint test for (x, x^2): compare reduced (intercept only)
    F_joint = ((yw - yw.mean()) @ (yw - yw.mean()) - ssew) / 2 / s2w
    p_F = float(1 - stats.f.cdf(F_joint, 2, dfw))
    res["H3"] = {"coef": [float(b) for b in bw], "se": [float(s) for s in sew],
                 "p_one_sided_quad_lt0": p_q3_one, "F_joint_2df": float(F_joint), "p_joint": p_F}

    # ---------- H6: T_norm 3x3 pre x post, E1 ~ log10(pre)*post + C(seed) ----------
    h6 = {}
    for pre in [0.01, 0.1, 1.0]:
        for s in SEEDS:
            for post in [0.0, 0.01, 0.1]:
                if post == 0.01:
                    v = A_e1[(pre, "T_norm", s, 1e-4)]
                else:
                    v = d["H6"].get((pre, post, s))
                h6[(pre, post, s)] = v
    ok = [(k, v) for k, v in h6.items() if v is not None]
    y6 = np.array([v for _, v in ok])
    x6 = np.log10(np.array([k[0] for k, _ in ok]))
    post6 = np.array([k[1] for k, _ in ok])
    seed6 = np.array([k[2] for k, _ in ok])
    d01 = (post6 == 0.01).astype(float); d1 = (post6 == 0.1).astype(float)
    base = np.column_stack([np.ones(len(y6)), x6, d01, d1] + [(seed6 == s).astype(float) for s in SEEDS[1:]])
    inter = np.column_stack([x6 * d01, x6 * d1])
    Xred = base; Xfull = np.column_stack([base, inter])
    br, _, _, dfr6, ssr = ols(Xred, y6); bf, _, _, _, ssf = ols(Xfull, y6)
    F6 = ((ssr - ssf) / 2) / (ssf / dfr6); p6 = float(1 - stats.f.cdf(F6, 2, dfr6))
    x2 = x6 ** 2
    inter2 = np.column_stack([x2 * d01, x2 * d1])
    Xfull2 = np.column_stack([Xfull, x2, x2 * d01, x2 * d1])
    bf2, _, _, _, ssf2 = ols(Xfull2, y6)
    F62 = ((ssf - ssf2) / 3) / (ssf2 / dfr6); p62 = float(1 - stats.f.cdf(F62, 3, dfr6))
    res["H6"] = {"n": int(len(y6)), "F_2df_interaction": float(F6), "p_2df_interaction": p6,
                 "F_3df_quad_terms": float(F62), "p_3df_quad_terms": p62,
                 "coef_full": [float(b) for b in bf], "means": {f"{k[0]}-{k[1]}": float(v) for k, v in ok}}

    # ---------- H7 secondary (E2): E vs A-0.1 T_ext, tokens-to-target ----------
    e2h = {}
    for s in SEEDS:
        csE = {lr: d["E_e2"].get((s, lr)) for lr in LRS}
        if all(csE.values()):
            e2h[("E", s)] = ttt_from_curves(csE)
        csA = {lr: A_e2.get((0.1, "T_ext", s, lr)) for lr in LRS}
        if all(csA.values()):
            e2h[("A", s)] = ttt_from_curves(csA)
    if all(("E", s) in e2h and ("A", s) in e2h for s in SEEDS):
        dd = np.array([e2h[("E", s)][0] - e2h[("A", s)][0] for s in SEEDS])
        signs = np.array(list(__import__("itertools").product([-1, 1], repeat=5)))
        perm = (signs * dd).mean(axis=1)
        res["H7_E2"] = {"ttt_E": {s: e2h[("E", s)] for s in SEEDS}, "ttt_A01": {s: e2h[("A", s)] for s in SEEDS},
                         "mean_delta_tokens": float(dd.mean()),
                         "p_two_sided_signflip": float((np.abs(perm) >= abs(dd.mean())).mean()),
                         "p_one_sided_E_faster": float((perm <= dd.mean()).mean())}
    else:
        res["H7_E2"] = {"missing": True,
                        "have_E": [s for s in SEEDS if ("E", s) in e2h],
                        "have_A": [s for s in SEEDS if ("A", s) in e2h]}

    # ---------- V (secondary, LOSO at T_norm 3x3) ----------
    cells = [(pre, post) for pre in [0.01, 0.1, 1.0] for post in [0.0, 0.01, 0.1]]
    E_cell = {}
    for c in cells:
        for s in SEEDS:
            v = h6.get((c[0], c[1], s))
            if v is not None:
                E_cell[(c, s)] = v
    Vs = []
    # use only seeds with complete 3x3
    good_seeds = [s for s in SEEDS if all((c, s) in E_cell for c in cells)]
    for s in good_seeds:
        tr = [t for t in good_seeds if t != s]
        meanF = {c: np.mean([E_cell[(c, t)] for t in tr]) for c in cells}
        meanS = {c: meanF[c] for c in cells if c[1] == 0.01}
        selF = min(meanF, key=meanF.get); selS = min(meanS, key=meanS.get)
        Vs.append(E_cell[(selS, s)] - E_cell[(selF, s)])
    Vs = np.array(Vs) if Vs else np.array([])
    res["V"] = {"n": int(len(Vs)), "V_mean": float(Vs.mean()) if len(Vs) else None,
                "V_vals": Vs.tolist(),
                "ci_boot": [float(np.percentile([np.mean(np.random.default_rng(i).choice(Vs, len(Vs), replace=True)) for i in range(5000)], 2.5)),
                            float(np.percentile([np.mean(np.random.default_rng(i).choice(Vs, len(Vs), replace=True)) for i in range(5000)], 97.5))] if len(Vs) else None}

    # ---------- E3 diagnostic (LOSO regret: val loss vs E1) ----------
    # val loss at T_norm/T_ext for A cells
    def val_at(wd, prog, s):
        if s == 0:
            p = G1 / f"a_wd{wd:g}_s0" / "train_log.jsonl"
        elif wd == 0.1 and prog == "T_norm":
            p = G1 / f"a_wd0.1_s{s}_tnorm" / "train_log.jsonl"
        else:
            p = ROOT / "runs" / "g2" / f"A-{wd:g}-s{s}" / "train_log.jsonl"
        step = 6100 if prog == "T_norm" else 24400
        v = {r["step"]: r["val_loss"] for r in read_recs(p) if "val_loss" in r}
        return v.get(step)
    A_cells = [(wd, p) for wd in WD for p in ["T_norm", "T_ext"]]
    val = {}; e1c = {}
    for c in A_cells:
        for s in SEEDS:
            val[(c, s)] = val_at(c[0], c[1], s)
            e1c[(c, s)] = A_e1[(c[0], c[1], s, 1e-4)]
    regret_val = []; regret_e1 = []
    for s in SEEDS:
        tr = [t for t in SEEDS if t != s]
        mv = {c: np.mean([val[(c, t)] for t in tr if val[(c, t)] is not None]) if all(val[(c, t)] is not None for t in tr) else None for c in A_cells}
        me = {c: np.mean([e1c[(c, t)] for t in tr]) for c in A_cells}
        selv = min([c for c in A_cells if mv[c] is not None], key=lambda c: mv[c])
        sele = min(A_cells, key=lambda c: me[c])
        best = min(A_cells, key=lambda c: e1c[(c, s)])
        regret_val.append(e1c[(selv, s)] - e1c[(best, s)])
        regret_e1.append(e1c[(sele, s)] - e1c[(best, s)])
    # Spearman across 10 cells (5-seed mean)
    mv5 = np.array([np.mean([val[(c, t)] for t in SEEDS]) for c in A_cells])
    me5 = np.array([np.mean([e1c[(c, t)] for t in SEEDS]) for c in A_cells])
    rho = float(stats.spearmanr(mv5, me5).statistic)
    res["E3"] = {"regret_val_loss_mean": float(np.mean(regret_val)),
                 "regret_E1_mean": float(np.mean(regret_e1)),
                 "spearman_val_vs_e1": rho, "per_seed_val": regret_val, "per_seed_e1": regret_e1}

    # ---------- Exploratory: argmin WD shift & Delta-E1 interaction ----------
    mean_norm = {wd: np.mean([A_e1[(wd, "T_norm", s, 1e-4)] for s in SEEDS]) for wd in WD}
    mean_ext = {wd: np.mean([A_e1[(wd, "T_ext", s, 1e-4)] for s in SEEDS]) for wd in WD}
    dy = np.array([A_e1[(wd, "T_ext", s, 1e-4)] - A_e1[(wd, "T_norm", s, 1e-4)] for wd in WD for s in SEEDS])
    xd = np.log10(np.array([wd for wd in WD for s in SEEDS]))
    sd_ = np.array([s for wd in WD for s in SEEDS])
    Xd = np.column_stack([np.ones(len(dy)), xd, xd ** 2] + [(sd_ == s).astype(float) for s in SEEDS[1:]])
    bd, sed, _, dfd, _ = ols(Xd, dy)
    res["exploratory"] = {
        "argmin_WD_T_norm": min(mean_norm, key=mean_norm.get),
        "argmin_WD_T_ext": min(mean_ext, key=mean_ext.get),
        "E1_means_T_norm": mean_norm, "E1_means_T_ext": mean_ext,
        "Delta_E1_quad_coef": float(bd[2]), "t": float(bd[2] / sed[2]),
        "p_one_sided_quad_lt0": float(stats.t.cdf(bd[2] / sed[2], dfd)),
        "note": "exploratory, not preregistered; not for confirmatory claims"}

    (G3 / "g6_results.json").write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    print(json.dumps(res, indent=2, default=str)[:6000])


if __name__ == "__main__":
    main()
