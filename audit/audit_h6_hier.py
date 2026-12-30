"""Append H6 hierarchical decomposition (audit-only) to audit_results_b.json."""
import csv, json
from pathlib import Path
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
G1 = ROOT / "runs" / "g1"; G3 = ROOT / "runs" / "g3"; OUT = Path(__file__).resolve().parent
state_path = (G1 / "state.json") if (G1 / "state.json").exists() else (ROOT / "results" / "state.json")
state = json.loads(state_path.read_text(encoding="utf-8"))


def lv(run):
    p = G3 / run / "train_log.jsonl"
    return [json.loads(l)["val_loss"] for l in p.read_text(encoding="utf-8").splitlines() if "val_loss" in l][-1]


def ols(X, y):
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ b; n, p = X.shape
    return float(r @ r), n - p


def ftest(red, full, y):
    ssr, dr = ols(red, y); ssf, df = ols(full, y); q = full.shape[1] - red.shape[1]
    F = ((ssr - ssf) / q) / (ssf / df)
    return {"F": float(F), "df1": int(q), "df2": int(df), "p": float(1 - stats.f.cdf(F, q, df))}


h6 = {}
for pre in [0.01, 0.1, 1.0]:
    for s in range(5):
        for post in [0.0, 0.01, 0.1]:
            if post == 0.01:
                v = state["e1_calib"].get(f"e1_wd{pre:g}_6104_0.0001") if s == 0 else lv(f"S1-A-{pre:g}-T_norm-s{s}-lr0")
            else:
                v = lv(f"SB-B-{pre:g}-{post:g}-s{s}")
            h6[(pre, post, s)] = v
ok = list(h6.items()); y = np.array([v for _, v in ok])
x = np.log10([k[0] for k, _ in ok]); post = np.array([k[1] for k, _ in ok]); se = np.array([k[2] for k, _ in ok])
d01 = (post == 0.01) * 1.0; d1 = (post == 0.1) * 1.0; one = np.ones(len(y)); x2 = x * x
sd = [(se == s) * 1.0 for s in range(1, 5)]
A = np.column_stack([one, x, x2, d01, d1] + sd)                     # main effects
B = np.column_stack([A, x * d01, x * d1])                          # + linear x post
C = np.column_stack([A, x2 * d01, x2 * d1])                        # + quad x post
D = np.column_stack([A, x * d01, x * d1, x2 * d01, x2 * d1])       # doc 4df (hierarchical)
Bno2 = np.column_stack([one, x, d01, d1] + sd + [x * d01, x * d1])  # g6's full model (no x2 main)
g6red = np.column_stack([one, x, d01, d1] + sd)
g63 = np.column_stack([one, x, d01, d1] + sd + [x * d01, x * d1, x2, x2 * d01, x2 * d1])
res = {
    "main_effects_model_params": int(A.shape[1]),
    "g6_primary_2df_reproduce": ftest(g6red, Bno2, y),
    "linear_x_post_2df_hierarchical": ftest(A, B, y),
    "quad_x_post_2df_hierarchical": ftest(A, C, y),
    "doc_4df_hierarchical": ftest(A, D, y),
    "g6_3df_secondary_reproduce": ftest(Bno2, g63, y),
    "x2_main_effect_only_added_to_g6_full": ftest(Bno2, np.column_stack([Bno2, x2]), y),
}
p = OUT / "audit_results_b.json"
d = json.loads(p.read_text(encoding="utf-8"))
d["H6_hierarchical"] = res
p.write_text(json.dumps(d, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps(res, indent=1))
