"""Study 2 (10M): Pre-trained WD -> Weight Norm -> SFT Optimal LR Scaling Law.

Reuses the 25 frozen 10M T_ext (step 24415) checkpoints (5 WDs x 5 seeds) and
augments existing {1e-4, 3e-4, 1e-3} SFT runs with {3e-5, 5.5e-5, 1.7e-4}
to form a 6-point log-uniform SFT LR grid: [3e-5, 5.5e-5, 1e-4, 1.7e-4, 3e-4, 1e-3].
"""
from __future__ import annotations

import itertools
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats

PYTHON = r"E:\ComfyUI-aki-v3.2\python\python.exe"
SFRT = Path(r"E:\SFRT\sfrt")
TOK = SFRT / "data" / "tok"
TRAIN = SFRT / "scripts" / "train_lm.py"
G1 = SFRT / "runs" / "g1"
G2 = SFRT / "runs" / "g2"
G3 = SFRT / "runs" / "g3"
OUT_ROOT = Path(r"E:\SFRT\sfrt_local\study2_runs")
OUT_ROOT.mkdir(parents=True, exist_ok=True)

WDS = [0.01, 0.03, 0.1, 0.3, 1.0]
NEW_LRS = [3e-5, 5.5e-5, 1.7e-4]
ALL_LRS = [3e-5, 5.5e-5, 1e-4, 1.7e-4, 3e-4, 1e-3]
SLOTS = {"0": 2, "1": 2}


def is_done(out: Path) -> bool:
    p = out / "train_log.jsonl"
    try:
        return p.exists() and '"event": "done"' in p.read_text(encoding="utf-8")
    except Exception:
        return False


def ckpt_path(wd: float, seed: int) -> Path:
    if seed == 0:
        return G1 / f"a_wd{wd:g}_s0" / "ckpt_24415.pt"
    return G2 / f"A-{wd:g}-s{seed}" / "ckpt_24415.pt"


def build_tasks():
    tasks = []
    for wd in WDS:
        for s in range(5):
            ck = ckpt_path(wd, s)
            assert ck.exists(), f"Missing {ck}"
            for lr in NEW_LRS:
                rid = f"S2-A-{wd:g}-T_ext-s{s}-lr_{lr:g}"
                out = OUT_ROOT / rid
                argv = [
                    "--data", str(TOK / "sft.bin"),
                    "--val", str(TOK / "ood_code.bin"),
                    "--out", str(out),
                    "--wd", "0.01",
                    "--lr", str(lr),
                    "--steps", "611",
                    "--schedule", "sft",
                    "--init-from", str(ck),
                    "--wrap",
                    "--seed", "0",
                    "--save-at", "",
                    "--eval-every", "611",
                    "--eval-tokens", "331486",
                    "--micro-seqs", "64",
                    "--accum", "1",
                    "--log-every", "200",
                ]
                tasks.append({"id": rid, "out": out, "argv": argv})
    return tasks


def run_pool(tasks):
    pending = [t for t in tasks if not is_done(t["out"])]
    print(f"[study2] total={len(tasks)} pending={len(pending)} done={len(tasks)-len(pending)}", flush=True)
    running = []
    fails = []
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


def last_val(p: Path):
    if not p.exists():
        return None
    v = []
    for l in p.read_text(encoding="utf-8").splitlines():
        if "val_loss" in l:
            r = json.loads(l)
            if "val_loss" in r:
                v.append(r["val_loss"])
    return v[-1] if v else None


def saved_norm(p: Path, step: int = 24415):
    for l in p.read_text(encoding="utf-8").splitlines():
        if "param_norm" in l:
            r = json.loads(l)
            if r.get("step") == step and "param_norm" in r:
                return r["param_norm"]
    return None


def analyze():
    state = json.loads((G1 / "state.json").read_text(encoding="utf-8"))
    orig_lr_idx = {1e-4: 0, 3e-4: 1, 1e-3: 2}

    grid = {}   # (wd, seed, lr) -> val_loss
    norms = {}  # (wd, seed) -> param_norm@24415
    for wd in WDS:
        for s in range(5):
            lp = (G1 / f"a_wd{wd:g}_s0" / "train_log.jsonl") if s == 0 else (G2 / f"A-{wd:g}-s{s}" / "train_log.jsonl")
            norms[(wd, s)] = saved_norm(lp, 24415)
            for lr in ALL_LRS:
                if lr in orig_lr_idx:
                    if s == 0:
                        v = state["e1_calib"][f"e1_wd{wd:g}_24415_{lr:g}"]
                    else:
                        v = last_val(G3 / f"S1-A-{wd:g}-T_ext-s{s}-lr{orig_lr_idx[lr]}" / "train_log.jsonl")
                else:
                    v = last_val(OUT_ROOT / f"S2-A-{wd:g}-T_ext-s{s}-lr_{lr:g}" / "train_log.jsonl")
                grid[(wd, s, lr)] = v

    # Per-(wd, seed) best LR & log-quadratic fit for continuous lr*
    xs_norm, ys_best_lr, ys_quad_lr = [], [], []
    wd_summary = {}
    for wd in WDS:
        wd_norms = [norms[(wd, s)] for s in range(5)]
        lr_means = {str(lr): float(np.mean([grid[(wd, s, lr)] for s in range(5)])) for lr in ALL_LRS}
        best_lr_cell = min(ALL_LRS, key=lambda lr: lr_means[str(lr)])

        # Fit quadratic E1 ~ a + b*log10(lr) + c*log10(lr)^2 on the lowest 4 points per seed
        seed_best, seed_quad = [], []
        for s in range(5):
            pts = sorted([(lr, grid[(wd, s, lr)]) for lr in ALL_LRS], key=lambda t: t[0])
            b_lr = min(pts, key=lambda t: t[1])[0]
            seed_best.append(b_lr)
            # parabolic fit around minimum (using 4 lowest-loss points or 3 neighbors)
            idx = [p[0] for p in pts].index(b_lr)
            lo = max(0, min(idx - 1, len(pts) - 3))
            sub = pts[lo:lo + 3]
            lx = np.log10([p[0] for p in sub])
            ly = np.array([p[1] for p in sub])
            coef = np.polyfit(lx, ly, 2)
            if coef[0] > 0:
                vx = float(-coef[1] / (2 * coef[0]))
                vx = float(np.clip(vx, lx.min(), lx.max()))
                q_lr = 10 ** vx
            else:
                q_lr = b_lr
            seed_quad.append(q_lr)
            xs_norm.append(norms[(wd, s)])
            ys_best_lr.append(b_lr)
            ys_quad_lr.append(q_lr)

        wd_summary[str(wd)] = {
            "mean_norm": float(np.mean(wd_norms)),
            "lr_means": lr_means,
            "best_grid_lr": best_lr_cell,
            "min_loss": lr_means[str(best_lr_cell)],
            "mean_quad_lr_star": float(np.mean(seed_quad)),
        }

    # Regression log10(lr*) ~ a + slope * log10(norm)
    lx = np.log10(xs_norm)
    ly_g = np.log10(ys_best_lr)
    ly_q = np.log10(ys_quad_lr)
    reg_g = stats.linregress(lx, ly_g)
    reg_q = stats.linregress(lx, ly_q)

    # Regret comparison: fixed global lr*=1e-4 vs norm-scaled lr = 1e-4 * (norm / 144.03)
    # Using continuous quadratic interpolation per (wd, seed)
    regret_fixed, regret_scaled = [], []
    ref_norm = wd_summary["0.1"]["mean_norm"]
    for wd in WDS:
        for s in range(5):
            pts = sorted([(lr, grid[(wd, s, lr)]) for lr in ALL_LRS], key=lambda t: t[0])
            oracle = min(p[1] for p in pts)
            fixed_loss = grid[(wd, s, 1e-4)]
            target_lr = 1e-4 * (norms[(wd, s)] / ref_norm)
            # closest grid point & log-linear/quad interp
            lrs_arr = np.array([p[0] for p in pts])
            vals_arr = np.array([p[1] for p in pts])
            scaled_loss = float(np.interp(np.log10(target_lr), np.log10(lrs_arr), vals_arr))
            regret_fixed.append(fixed_loss - oracle)
            regret_scaled.append(scaled_loss - oracle)

    rf = np.array(regret_fixed)
    rs = np.array(regret_scaled)
    diff = rs - rf
    t_reg, p_reg = stats.ttest_rel(rs, rf)

    out = {
        "n_checkpoints": 25,
        "all_lrs": ALL_LRS,
        "wd_summary": wd_summary,
        "scaling_grid_lr": {"slope": float(reg_g.slope), "intercept": float(reg_g.intercept), "r": float(reg_g.rvalue), "r2": float(reg_g.rvalue**2), "p": float(reg_g.pvalue)},
        "scaling_quad_lr": {"slope": float(reg_q.slope), "intercept": float(reg_q.intercept), "r": float(reg_q.rvalue), "r2": float(reg_q.rvalue**2), "p": float(reg_q.pvalue)},
        "regret_fixed_1e4_mean": float(rf.mean()),
        "regret_norm_scaled_mean": float(rs.mean()),
        "regret_reduction_pct": float(100.0 * (rf.mean() - rs.mean()) / rf.mean()) if rf.mean() > 0 else 0.0,
        "regret_paired_t": float(t_reg),
        "regret_paired_p": float(p_reg),
    }
    (SFRT / "study2_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    tasks = build_tasks()
    fails = run_pool(tasks)
    print("FAILS:", fails, flush=True)
    if not fails:
        analyze()
