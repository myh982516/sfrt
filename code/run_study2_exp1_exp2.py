"""Run Study 2 Exp 1 (10M T_norm cross-stage) and Exp 2 (10M new_task WikiText-103 cross-task)."""
from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from scipy import stats

PYTHON = r"E:\ComfyUI-aki-v3.2\python\python.exe"
SFRT = Path(r"E:\SFRT\sfrt")
LOCAL = Path(r"E:\SFRT\sfrt_local")
TOK = SFRT / "data" / "tok"
TRAIN = SFRT / "scripts" / "train_lm.py"
G1 = SFRT / "runs" / "g1"
G2 = SFRT / "runs" / "g2"
G3 = SFRT / "runs" / "g3"
STUDY2_EXT = LOCAL / "study2_runs"
EXP1_OUT = LOCAL / "study2_exp1_tnorm"
EXP2_OUT = LOCAL / "study2_exp2_newtask"
EXP1_OUT.mkdir(parents=True, exist_ok=True)
EXP2_OUT.mkdir(parents=True, exist_ok=True)

WDS = [0.01, 0.03, 0.1, 0.3, 1.0]
SLOTS = {"0": 2, "1": 2}


def is_done(out: Path) -> bool:
    p = out / "train_log.jsonl"
    try:
        return p.exists() and '"event": "done"' in p.read_text(encoding="utf-8")
    except Exception:
        return False


def last_val(p: Path):
    if not p.exists():
        return None
    v = [json.loads(l)["val_loss"] for l in p.read_text(encoding="utf-8").splitlines() if "val_loss" in l]
    return v[-1] if v else None


def ckpt_path(wd: float, seed: int, prog: str) -> Path:
    step = 6104 if prog == "T_norm" else 24415
    if seed == 0:
        return G1 / f"a_wd{wd:g}_s0" / f"ckpt_{step}.pt"
    if prog == "T_norm" and wd == 0.1:
        return G1 / f"a_wd0.1_s{seed}_tnorm" / "ckpt_6104.pt"
    return G2 / f"A-{wd:g}-s{seed}" / f"ckpt_{step}.pt"


def extract_norms(ck_path: Path):
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    sd = ck["model"]
    emb_sq = float((sd["emb.weight"].float() ** 2).sum())
    blk_sq = sum(float((v.float() ** 2).sum()) for k, v in sd.items() if k not in ("emb.weight", "cos", "sin") and v.ndim >= 2)
    return float(np.sqrt(emb_sq + blk_sq)), float(np.sqrt(blk_sq)), float(np.sqrt(emb_sq))


def quad_lr_star(pts):
    pts = sorted(pts, key=lambda t: t[0])
    b_lr = min(pts, key=lambda t: t[1])[0]
    idx = [p[0] for p in pts].index(b_lr)
    lo = max(0, min(idx - 1, len(pts) - 3))
    sub = pts[lo:lo + 3]
    lx = np.log10([p[0] for p in sub]); ly = np.array([p[1] for p in sub])
    coef = np.polyfit(lx, ly, 2)
    vx = float(np.clip(-coef[1] / (2 * coef[0]), lx.min(), lx.max())) if coef[0] > 0 else np.log10(b_lr)
    return float(10 ** vx)


def run_pool(tasks):
    pending = [t for t in tasks if not is_done(t["out"])]
    print(f"[pool] total={len(tasks)} pending={len(pending)} done={len(tasks)-len(pending)}", flush=True)
    running, fails = [], []
    t0 = time.time()
    while pending or running:
        while pending:
            used = {g: sum(1 for r in running if r["gpu"] == g) for g in SLOTS}
            free = [g for g in SLOTS if used[g] < SLOTS[g]]
            if not free:
                break
            t = pending.pop(0)
            out = t["out"]
            out.mkdir(parents=True, exist_ok=True)
            for fn in ("train_log.jsonl", "stdout.log"):
                if (out / fn).exists():
                    (out / fn).unlink()
            gpu = free[0]
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = gpu
            lf = open(out / "stdout.log", "a", encoding="utf-8")
            proc = subprocess.Popen([PYTHON, str(TRAIN)] + t["argv"], env=env, stdout=lf, stderr=subprocess.STDOUT)
            running.append({"t": t, "proc": proc, "gpu": gpu, "log": lf})
            print(f"[start] {t['id']} gpu={gpu} t={time.time()-t0:.0f}s", flush=True)
        time.sleep(3)
        for r in running[:]:
            if r["proc"].poll() is not None:
                code = r["proc"].returncode
                r["log"].close()
                running.remove(r)
                print(f"[done] {r['t']['id']} code={code} elapsed={time.time()-t0:.0f}s", flush=True)
                if code != 0:
                    fails.append(r["t"]["id"])
    return fails


def run_exp1():
    print("\n================ EXP 1: 10M T_norm CROSS-STAGE SWEEP ================", flush=True)
    NEW_LRS = [5.5e-5, 1.7e-4, 5e-4]
    ALL_LRS = [5.5e-5, 1e-4, 1.7e-4, 3e-4, 5e-4, 1e-3]
    orig_idx = {1e-4: 0, 3e-4: 1, 1e-3: 2}
    tasks = []
    for wd in WDS:
        for s in range(5):
            ck = ckpt_path(wd, s, "T_norm")
            assert ck.exists(), f"Missing {ck}"
            for lr in NEW_LRS:
                rid = f"TN-A-{wd:g}-T_norm-s{s}-lr_{lr:g}"
                out = EXP1_OUT / rid
                argv = [
                    "--data", str(TOK / "sft.bin"), "--val", str(TOK / "ood_code.bin"),
                    "--out", str(out), "--wd", "0.01", "--lr", str(lr),
                    "--steps", "611", "--schedule", "sft", "--init-from", str(ck),
                    "--wrap", "--seed", "0", "--save-at", "",
                    "--eval-every", "611", "--eval-tokens", "331486",
                    "--micro-seqs", "64", "--accum", "1", "--log-every", "200",
                ]
                tasks.append({"id": rid, "out": out, "argv": argv})

    fails = run_pool(tasks)
    assert not fails, f"Exp 1 failed: {fails}"

    state = json.loads((G1 / "state.json").read_text(encoding="utf-8"))
    # Analyze T_norm alone + Joint 50-ckpt (T_norm + T_ext)
    grid_tn, norms_tn = {}, {}
    for wd in WDS:
        for s in range(5):
            norms_tn[(wd, s)] = extract_norms(ckpt_path(wd, s, "T_norm"))
            for lr in ALL_LRS:
                if lr in orig_idx:
                    v = state["e1_calib"][f"e1_wd{wd:g}_6104_{lr:g}"] if s == 0 else last_val(G3 / f"S1-A-{wd:g}-T_norm-s{s}-lr{orig_idx[lr]}" / "train_log.jsonl")
                else:
                    v = last_val(EXP1_OUT / f"TN-A-{wd:g}-T_norm-s{s}-lr_{lr:g}" / "train_log.jsonl")
                grid_tn[(wd, s, lr)] = v

    lrq_tn = {(wd, s): quad_lr_star([(lr, grid_tn[(wd, s, lr)]) for lr in ALL_LRS]) for wd in WDS for s in range(5)}
    lx_all = np.log10([norms_tn[(wd, s)][0] for wd in WDS for s in range(5)])
    lx_blk = np.log10([norms_tn[(wd, s)][1] for wd in WDS for s in range(5)])
    ly_tn = np.log10([lrq_tn[(wd, s)] for wd in WDS for s in range(5)])
    r_all = stats.linregress(lx_all, ly_tn)
    r_blk = stats.linregress(lx_blk, ly_tn)

    # Also load T_ext for joint 50-checkpoint fit
    EXT_LRS = [3e-5, 5.5e-5, 1e-4, 1.7e-4, 3e-4, 1e-3]
    norms_te, lrq_te = {}, {}
    for wd in WDS:
        for s in range(5):
            norms_te[(wd, s)] = extract_norms(ckpt_path(wd, s, "T_ext"))
            pts = []
            for lr in EXT_LRS:
                if lr in orig_idx:
                    v = state["e1_calib"][f"e1_wd{wd:g}_24415_{lr:g}"] if s == 0 else last_val(G3 / f"S1-A-{wd:g}-T_ext-s{s}-lr{orig_idx[lr]}" / "train_log.jsonl")
                else:
                    v = last_val(STUDY2_EXT / f"S2-A-{wd:g}-T_ext-s{s}-lr_{lr:g}" / "train_log.jsonl")
                pts.append((lr, v))
            lrq_te[(wd, s)] = quad_lr_star(pts)

    lx_50_all = np.concatenate([lx_all, np.log10([norms_te[(wd, s)][0] for wd in WDS for s in range(5)])])
    lx_50_blk = np.concatenate([lx_blk, np.log10([norms_te[(wd, s)][1] for wd in WDS for s in range(5)])])
    ly_50 = np.concatenate([ly_tn, np.log10([lrq_te[(wd, s)] for wd in WDS for s in range(5)])])
    r50_all = stats.linregress(lx_50_all, ly_50)
    r50_blk = stats.linregress(lx_50_blk, ly_50)

    # LOSO regret on T_norm
    reg_f1, reg_f3, reg_sc = [], [], []
    for hold_s in range(5):
        tr = [s for s in range(5) if s != hold_s]
        ref_lr = float(np.mean([lrq_tn[(0.1, s)] for s in tr]))
        ref_n = float(np.mean([norms_tn[(0.1, s)][0] for s in tr]))
        for wd in WDS:
            pts = sorted([(lr, grid_tn[(wd, hold_s, lr)]) for lr in ALL_LRS], key=lambda t: t[0])
            oracle = min(p[1] for p in pts)
            reg_f1.append(grid_tn[(wd, hold_s, 1e-4)] - oracle)
            reg_f3.append(grid_tn[(wd, hold_s, 3e-4)] - oracle)
            pred = ref_lr * (norms_tn[(wd, hold_s)][0] / ref_n)
            v_sc = float(np.interp(np.log10(pred), np.log10([p[0] for p in pts]), [p[1] for p in pts]))
            reg_sc.append(v_sc - oracle)

    wd_sum = {}
    for wd in WDS:
        wd_sum[str(wd)] = {
            "mean_norm_all": float(np.mean([norms_tn[(wd, s)][0] for s in range(5)])),
            "mean_quad_lr_star": float(np.mean([lrq_tn[(wd, s)] for s in range(5)])),
            "lr_means": {str(lr): float(np.mean([grid_tn[(wd, s, lr)] for s in range(5)])) for lr in ALL_LRS},
        }
    t_f1, p_f1 = stats.ttest_rel(reg_sc, reg_f1)
    t_f3, p_f3 = stats.ttest_rel(reg_sc, reg_f3)
    out = {
        "wd_summary": wd_sum,
        "tnorm_25_total_norm": {"slope": float(r_all.slope), "r2": float(r_all.rvalue**2), "p": float(r_all.pvalue)},
        "tnorm_25_blocks_norm": {"slope": float(r_blk.slope), "r2": float(r_blk.rvalue**2), "p": float(r_blk.pvalue)},
        "joint_50_total_norm": {"slope": float(r50_all.slope), "r2": float(r50_all.rvalue**2), "p": float(r50_all.pvalue)},
        "joint_50_blocks_norm": {"slope": float(r50_blk.slope), "r2": float(r50_blk.rvalue**2), "p": float(r50_blk.pvalue)},
        "regret_fixed_1e4": float(np.mean(reg_f1)),
        "regret_fixed_3e4": float(np.mean(reg_f3)),
        "regret_norm_scaled": float(np.mean(reg_sc)),
        "reduction_vs_1e4_pct": float(100.0 * (1.0 - np.mean(reg_sc) / np.mean(reg_f1))),
        "reduction_vs_3e4_pct": float(100.0 * (1.0 - np.mean(reg_sc) / np.mean(reg_f3))),
        "p_vs_1e4": float(p_f1),
        "p_vs_3e4": float(p_f3),
    }
    (SFRT / "study2_exp1_tnorm.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("EXP 1 SUMMARY:", json.dumps(out, indent=2), flush=True)


def run_exp2():
    print("\n================ EXP 2: 10M NEW_TASK (WIKITEXT-103) CROSS-TASK SWEEP ================", flush=True)
    NEW_LRS = [3e-5, 5.5e-5, 1.7e-4]
    ALL_LRS = [3e-5, 5.5e-5, 1e-4, 1.7e-4, 3e-4, 1e-3]
    orig_idx = {1e-4: 0, 3e-4: 1, 1e-3: 2}
    tasks = []
    for wd in WDS:
        for s in range(5):
            ck = ckpt_path(wd, s, "T_ext")
            for lr in NEW_LRS:
                rid = f"NT-A-{wd:g}-T_ext-s{s}-lr_{lr:g}"
                out = EXP2_OUT / rid
                argv = [
                    "--data", str(TOK / "new_task.bin"), "--val", str(TOK / "new_task_eval.bin"),
                    "--out", str(out), "--wd", "0.01", "--lr", str(lr),
                    "--steps", "611", "--schedule", "sft", "--init-from", str(ck),
                    "--wrap", "--seed", "0", "--save-at", "",
                    "--eval-every", "611", "--eval-tokens", "80000",
                    "--micro-seqs", "64", "--accum", "1", "--log-every", "200",
                ]
                tasks.append({"id": rid, "out": out, "argv": argv})

    fails = run_pool(tasks)
    assert not fails, f"Exp 2 failed: {fails}"

    grid_nt, norms_te = {}, {}
    for wd in WDS:
        for s in range(5):
            norms_te[(wd, s)] = extract_norms(ckpt_path(wd, s, "T_ext"))
            for lr in ALL_LRS:
                if lr in orig_idx:
                    if s == 0:
                        v = last_val(G1 / f"e2_wd{wd:g}_24415_{lr:g}" / "train_log.jsonl")
                    else:
                        v = last_val(G3 / f"S2-A-{wd:g}-T_ext-s{s}-lr{orig_idx[lr]}" / "train_log.jsonl")
                else:
                    v = last_val(EXP2_OUT / f"NT-A-{wd:g}-T_ext-s{s}-lr_{lr:g}" / "train_log.jsonl")
                grid_nt[(wd, s, lr)] = v

    lrq_nt = {(wd, s): quad_lr_star([(lr, grid_nt[(wd, s, lr)]) for lr in ALL_LRS]) for wd in WDS for s in range(5)}
    lx_all = np.log10([norms_te[(wd, s)][0] for wd in WDS for s in range(5)])
    lx_blk = np.log10([norms_te[(wd, s)][1] for wd in WDS for s in range(5)])
    ly_nt = np.log10([lrq_nt[(wd, s)] for wd in WDS for s in range(5)])
    r_all = stats.linregress(lx_all, ly_nt)
    r_blk = stats.linregress(lx_blk, ly_nt)

    reg_f1, reg_f3, reg_sc = [], [], []
    for hold_s in range(5):
        tr = [s for s in range(5) if s != hold_s]
        ref_lr = float(np.mean([lrq_nt[(0.1, s)] for s in tr]))
        ref_n = float(np.mean([norms_te[(0.1, s)][0] for s in tr]))
        for wd in WDS:
            pts = sorted([(lr, grid_nt[(wd, hold_s, lr)]) for lr in ALL_LRS], key=lambda t: t[0])
            oracle = min(p[1] for p in pts)
            reg_f1.append(grid_nt[(wd, hold_s, 1e-4)] - oracle)
            reg_f3.append(grid_nt[(wd, hold_s, 3e-4)] - oracle)
            pred = ref_lr * (norms_te[(wd, hold_s)][0] / ref_n)
            v_sc = float(np.interp(np.log10(pred), np.log10([p[0] for p in pts]), [p[1] for p in pts]))
            reg_sc.append(v_sc - oracle)

    wd_sum = {}
    for wd in WDS:
        wd_sum[str(wd)] = {
            "mean_norm_all": float(np.mean([norms_te[(wd, s)][0] for s in range(5)])),
            "mean_quad_lr_star": float(np.mean([lrq_nt[(wd, s)] for s in range(5)])),
            "lr_means": {str(lr): float(np.mean([grid_nt[(wd, s, lr)] for s in range(5)])) for lr in ALL_LRS},
        }
    t_f1, p_f1 = stats.ttest_rel(reg_sc, reg_f1)
    t_f3, p_f3 = stats.ttest_rel(reg_sc, reg_f3)
    out = {
        "wd_summary": wd_sum,
        "newtask_25_total_norm": {"slope": float(r_all.slope), "r2": float(r_all.rvalue**2), "p": float(r_all.pvalue)},
        "newtask_25_blocks_norm": {"slope": float(r_blk.slope), "r2": float(r_blk.rvalue**2), "p": float(r_blk.pvalue)},
        "regret_fixed_1e4": float(np.mean(reg_f1)),
        "regret_fixed_3e4": float(np.mean(reg_f3)),
        "regret_norm_scaled": float(np.mean(reg_sc)),
        "reduction_vs_1e4_pct": float(100.0 * (1.0 - np.mean(reg_sc) / np.mean(reg_f1))),
        "reduction_vs_3e4_pct": float(100.0 * (1.0 - np.mean(reg_sc) / np.mean(reg_f3))),
        "p_vs_1e4": float(p_f1),
        "p_vs_3e4": float(p_f3),
    }
    (SFRT / "study2_exp2_newtask.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("EXP 2 SUMMARY:", json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    run_exp1()
    run_exp2()
