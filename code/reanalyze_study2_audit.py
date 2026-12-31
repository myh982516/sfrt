"""Audit-grade reanalysis for Study 2 (read-only on existing logs & checkpoints).

Updates E:\SFRT\sfrt\study2_results.json with:
1. Per-checkpoint total_norm, blocks_norm, emb_norm (excluding cos/sin buffers)
2. Proper LOSO norm-scaled regret (anchored at WD=0.1 fitted lr*, not hardcoded 1e-4)
3. Cluster-aware inference: 5-WD cell-level regression (df=3) + 5 independent per-seed slopes (df=4)
   across all three 10M datasets (T_ext ood_code, T_norm ood_code, T_ext new_task/WikiText-103).
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import torch
from scipy import stats

SFRT = Path(r"E:\SFRT\sfrt")
LOCAL = Path(r"E:\SFRT\sfrt_local")
G1 = SFRT / "runs" / "g1"
G2 = SFRT / "runs" / "g2"
G3 = SFRT / "runs" / "g3"
STATE = json.loads((G1 / "state.json").read_text(encoding="utf-8"))

WDS = [0.01, 0.03, 0.1, 0.3, 1.0]
ORIG_IDX = {1e-4: 0, 3e-4: 1, 1e-3: 2}


def last_val(p: Path) -> float:
    v = [json.loads(l)["val_loss"] for l in p.read_text(encoding="utf-8").splitlines() if "val_loss" in l]
    return float(v[-1])


def ckpt_path(wd: float, seed: int, prog: str) -> Path:
    step = 6104 if prog == "T_norm" else 24415
    if seed == 0:
        return G1 / f"a_wd{wd:g}_s0" / f"ckpt_{step}.pt"
    if prog == "T_norm" and wd == 0.1:
        return G1 / f"a_wd0.1_s{seed}_tnorm" / "ckpt_6104.pt"
    return G2 / f"A-{wd:g}-s{seed}" / f"ckpt_{step}.pt"


def extract_norms(ck_path: Path) -> dict[str, float]:
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    sd = ck["model"]
    emb_sq = float((sd["emb.weight"].float() ** 2).sum())
    blk_sq = sum(float((v.float() ** 2).sum()) for k, v in sd.items() if k not in ("emb.weight", "cos", "sin") and v.ndim >= 2)
    return {
        "total_norm": float(np.sqrt(emb_sq + blk_sq)),
        "blocks_norm": float(np.sqrt(blk_sq)),
        "emb_norm": float(np.sqrt(emb_sq)),
    }


def quad_lr_star(pts: list[tuple[float, float]]) -> float:
    pts = sorted(pts, key=lambda t: t[0])
    b_lr = min(pts, key=lambda t: t[1])[0]
    idx = [p[0] for p in pts].index(b_lr)
    lo = max(0, min(idx - 1, len(pts) - 3))
    sub = pts[lo:lo + 3]
    lx = np.log10([p[0] for p in sub])
    ly = np.array([p[1] for p in sub])
    coef = np.polyfit(lx, ly, 2)
    vx = float(np.clip(-coef[1] / (2 * coef[0]), lx.min(), lx.max())) if coef[0] > 0 else np.log10(b_lr)
    return float(10 ** vx)


def analyze_dataset(name: str, prog: str, lrs: list[float], get_loss):
    norms = {(wd, s): extract_norms(ckpt_path(wd, s, prog)) for wd in WDS for s in range(5)}
    grid = {(wd, s, lr): get_loss(wd, s, lr) for wd in WDS for s in range(5) for lr in lrs}
    lrq = {(wd, s): quad_lr_star([(lr, grid[(wd, s, lr)]) for lr in lrs]) for wd in WDS for s in range(5)}

    per_ckpt = []
    for wd in WDS:
        for s in range(5):
            per_ckpt.append({
                "wd": wd, "seed": s, **norms[(wd, s)],
                "quad_lr_star": lrq[(wd, s)],
                "losses": {str(lr): grid[(wd, s, lr)] for lr in lrs},
            })

    # Regressions: (a) 25-point OLS, (b) 5-WD cell-mean OLS (df=3), (c) 5 independent per-seed slopes (df=4)
    reg_summary = {}
    for key in ("total_norm", "blocks_norm", "emb_norm"):
        lx25 = np.log10([norms[(wd, s)][key] for wd in WDS for s in range(5)])
        ly25 = np.log10([lrq[(wd, s)] for wd in WDS for s in range(5)])
        r25 = stats.linregress(lx25, ly25)

        lx5 = np.log10([np.mean([norms[(wd, s)][key] for s in range(5)]) for wd in WDS])
        ly5 = np.log10([np.mean([lrq[(wd, s)] for s in range(5)]) for wd in WDS])
        r5 = stats.linregress(lx5, ly5)

        seed_slopes = []
        for s in range(5):
            lxs = np.log10([norms[(wd, s)][key] for wd in WDS])
            lys = np.log10([lrq[(wd, s)] for wd in WDS])
            seed_slopes.append(float(stats.linregress(lxs, lys).slope))
        t_sl, p_sl = stats.ttest_1samp(seed_slopes, 0.0)

        reg_summary[key] = {
            "ols_25pt_unclustered": {"slope": float(r25.slope), "se": float(r25.stderr), "r2": float(r25.rvalue**2), "p": float(r25.pvalue)},
            "wd_cell_5pt_df3": {"slope": float(r5.slope), "se": float(r5.stderr), "r2": float(r5.rvalue**2), "p": float(r5.pvalue)},
            "per_seed_slopes_df4": {
                "values": seed_slopes,
                "mean": float(np.mean(seed_slopes)),
                "sd": float(np.std(seed_slopes, ddof=1)),
                "t_vs_0": float(t_sl),
                "p_two_sided": float(p_sl),
            },
        }

    # LOSO regret (anchored at WD=0.1 fitted lr* on 4 training seeds)
    reg_f1, reg_loso_all, reg_loso_blk = [], [], []
    for hold_s in range(5):
        tr = [s for s in range(5) if s != hold_s]
        ref_lr = float(np.mean([lrq[(0.1, s)] for s in tr]))
        ref_all = float(np.mean([norms[(0.1, s)]["total_norm"] for s in tr]))
        ref_blk = float(np.mean([norms[(0.1, s)]["blocks_norm"] for s in tr]))
        for wd in WDS:
            pts = sorted([(lr, grid[(wd, hold_s, lr)]) for lr in lrs], key=lambda t: t[0])
            oracle = min(p[1] for p in pts)
            lxs = np.log10([p[0] for p in pts])
            ys = np.array([p[1] for p in pts])
            reg_f1.append(grid[(wd, hold_s, 1e-4)] - oracle)
            for pred, bucket in [
                (ref_lr * norms[(wd, hold_s)]["total_norm"] / ref_all, reg_loso_all),
                (ref_lr * norms[(wd, hold_s)]["blocks_norm"] / ref_blk, reg_loso_blk),
            ]:
                bucket.append(float(np.interp(np.log10(pred), lxs, ys)) - oracle)

    t_all, p_all = stats.ttest_rel(reg_loso_all, reg_f1)
    t_blk, p_blk = stats.ttest_rel(reg_loso_blk, reg_f1)
    wd_summary = {}
    for wd in WDS:
        wd_summary[str(wd)] = {
            "mean_total_norm": float(np.mean([norms[(wd, s)]["total_norm"] for s in range(5)])),
            "mean_blocks_norm": float(np.mean([norms[(wd, s)]["blocks_norm"] for s in range(5)])),
            "mean_emb_norm": float(np.mean([norms[(wd, s)]["emb_norm"] for s in range(5)])),
            "mean_quad_lr_star": float(np.mean([lrq[(wd, s)] for s in range(5)])),
            "lr_means": {str(lr): float(np.mean([grid[(wd, s, lr)] for s in range(5)])) for lr in lrs},
        }
    return {
        "dataset": name,
        "status": "exploratory_post_hoc",
        "all_lrs": lrs,
        "wd_summary": wd_summary,
        "regressions": reg_summary,
        "regret_loso_vs_fixed_1e4": {
            "fixed_1e4_mean": float(np.mean(reg_f1)),
            "fixed_1e4_max": float(np.max(reg_f1)),
            "total_norm_scaled_mean": float(np.mean(reg_loso_all)),
            "total_norm_scaled_max": float(np.max(reg_loso_all)),
            "total_norm_reduction_pct": float(100.0 * (1.0 - np.mean(reg_loso_all) / np.mean(reg_f1))),
            "total_norm_paired_t": float(t_all),
            "total_norm_paired_p": float(p_all),
            "blocks_norm_scaled_mean": float(np.mean(reg_loso_blk)),
            "blocks_norm_scaled_max": float(np.max(reg_loso_blk)),
            "blocks_norm_reduction_pct": float(100.0 * (1.0 - np.mean(reg_loso_blk) / np.mean(reg_f1))),
            "blocks_norm_paired_t": float(t_blk),
            "blocks_norm_paired_p": float(p_blk),
        },
        "per_checkpoint": per_ckpt,
    }


def main():
    res_ext = analyze_dataset(
        "10M_T_ext_ood_code", "T_ext", [3e-5, 5.5e-5, 1e-4, 1.7e-4, 3e-4, 1e-3],
        lambda wd, s, lr: (
            STATE["e1_calib"][f"e1_wd{wd:g}_24415_{lr:g}"] if (lr in ORIG_IDX and s == 0)
            else last_val(G3 / f"S1-A-{wd:g}-T_ext-s{s}-lr{ORIG_IDX[lr]}" / "train_log.jsonl") if lr in ORIG_IDX
            else last_val(LOCAL / "study2_runs" / f"S2-A-{wd:g}-T_ext-s{s}-lr_{lr:g}" / "train_log.jsonl")
        ),
    )
    res_tn = analyze_dataset(
        "10M_T_norm_ood_code", "T_norm", [5.5e-5, 1e-4, 1.7e-4, 3e-4, 5e-4, 1e-3],
        lambda wd, s, lr: (
            STATE["e1_calib"][f"e1_wd{wd:g}_6104_{lr:g}"] if (lr in ORIG_IDX and s == 0)
            else last_val(G3 / f"S1-A-{wd:g}-T_norm-s{s}-lr{ORIG_IDX[lr]}" / "train_log.jsonl") if lr in ORIG_IDX
            else last_val(LOCAL / "study2_exp1_tnorm" / f"TN-A-{wd:g}-T_norm-s{s}-lr_{lr:g}" / "train_log.jsonl")
        ),
    )
    res_nt = analyze_dataset(
        "10M_T_ext_new_task_wikitext103", "T_ext", [3e-5, 5.5e-5, 1e-4, 1.7e-4, 3e-4, 1e-3],
        lambda wd, s, lr: (
            last_val(G1 / f"e2_wd{wd:g}_24415_{lr:g}" / "train_log.jsonl") if (lr in ORIG_IDX and s == 0)
            else last_val(G3 / f"S2-A-{wd:g}-T_ext-s{s}-lr{ORIG_IDX[lr]}" / "train_log.jsonl") if lr in ORIG_IDX
            else last_val(LOCAL / "study2_exp2_newtask" / f"NT-A-{wd:g}-T_ext-s{s}-lr_{lr:g}" / "train_log.jsonl")
        ),
    )

    # Write updated study2_results.json (primary T_ext ood_code + per_checkpoint + cluster-aware stats)
    (SFRT / "study2_results.json").write_text(json.dumps(res_ext, indent=2) + "\n", encoding="utf-8")
    # Write unified cluster-aware summary JSON across all 3 datasets
    unified = {"T_ext_ood_code": res_ext, "T_norm_ood_code": res_tn, "T_ext_new_task_wikitext103": res_nt}
    (SFRT / "study2_unified_audit.json").write_text(json.dumps(unified, indent=2) + "\n", encoding="utf-8")

    for label, d in unified.items():
        print(f"=== {label} ===")
        for k in ("total_norm", "blocks_norm"):
            r5 = d["regressions"][k]["wd_cell_5pt_df3"]
            ps = d["regressions"][k]["per_seed_slopes_df4"]
            r25 = d["regressions"][k]["ols_25pt_unclustered"]
            print(f"  {k:11s} | 25pt: slope={r25['slope']:.4f} R2={r25['r2']:.4f} p={r25['p']:.2e} | "
                  f"5-WD(df=3): slope={r5['slope']:.4f} R2={r5['r2']:.4f} p={r5['p']:.4e} | "
                  f"per-seed(df=4): {ps['mean']:.4f}±{ps['sd']:.4f} t={ps['t_vs_0']:.2f} p={ps['p_two_sided']:.4e}")
        rg = d["regret_loso_vs_fixed_1e4"]
        print(f"  LOSO regret | fixed_1e4={rg['fixed_1e4_mean']:.6f} -> total_norm={rg['total_norm_scaled_mean']:.6f} (-{rg['total_norm_reduction_pct']:.1f}%, p={rg['total_norm_paired_p']:.2e})")


if __name__ == "__main__":
    main()
