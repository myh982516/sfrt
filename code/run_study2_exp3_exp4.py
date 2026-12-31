"""Run Study 2 Exp 3 (100M distortion-free lr-scaled SFT) and Exp 4 (10M Per-layer Norm-Scaled SFT)."""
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
TRAIN_100M = LOCAL / "train_lm_100m.py"
TRAIN_LW = LOCAL / "train_lm_layerwise.py"
G1 = SFRT / "runs" / "g1"
G2 = SFRT / "runs" / "g2"
G3 = SFRT / "runs" / "g3"
STUDY2_RUNS = LOCAL / "study2_runs"
EXP3_OUT = LOCAL / "study2_exp3_100m"
EXP4_OUT = LOCAL / "study2_exp4_layerwise"
EXP3_OUT.mkdir(parents=True, exist_ok=True)
EXP4_OUT.mkdir(parents=True, exist_ok=True)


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


def run_pool(tasks, slots):
    pending = [t for t in tasks if not is_done(t["out"])]
    print(f"[pool] total={len(tasks)} pending={len(pending)} done={len(tasks)-len(pending)}", flush=True)
    running, fails = [], []
    t0 = time.time()
    while pending or running:
        while pending:
            used = {g: sum(1 for r in running if r["gpu"] == g) for g in slots}
            free = [g for g in slots if used[g] < slots[g]]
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
            proc = subprocess.Popen([PYTHON, str(t["script"])] + t["argv"], env=env, stdout=lf, stderr=subprocess.STDOUT)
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


def run_exp3():
    print("\n================ EXP 3: 100M LR-SCALED SFT ================", flush=True)
    ck_a0 = LOCAL / "ckpt_100m" / "A-0.1-s0_ckpt_24415.pt"
    ck_e0 = LOCAL / "ckpt_100m" / "E-s0_ckpt_24415.pt"
    ck_e1 = LOCAL / "runs100_local" / "E-s1" / "ckpt_24415.pt"
    ck_e2 = LOCAL / "runs100_local" / "E-s2" / "ckpt_24415.pt"

    specs = [
        # s0 same-platform (2080Ti fp16) paired baseline + lr-scaled
        ("E1-A-s0-lr1e4", ck_a0, 1e-4),
        ("E1-E-s0-lr1e4", ck_e0, 1e-4),
        ("E1-E-s0-lr111e4", ck_e0, 1.10904e-4),
        ("E1-E-s0-lr13e4", ck_e0, 1.3e-4),
        # s1 lr-scaled (A@1e-4 and E@1e-4 already exist on 2080Ti)
        ("E1-E-s1-lr111e4", ck_e1, 1.10958e-4),
        ("E1-E-s1-lr13e4", ck_e1, 1.3e-4),
        # s2 lr-scaled (A@1e-4 and E@1e-4 already exist on 2080Ti)
        ("E1-E-s2-lr111e4", ck_e2, 1.10941e-4),
        ("E1-E-s2-lr13e4", ck_e2, 1.3e-4),
    ]
    tasks = []
    for rid, ck, lr in specs:
        assert ck.exists(), f"Missing {ck}"
        out = EXP3_OUT / rid
        argv = [
            "--data", str(TOK / "sft.bin"), "--val", str(TOK / "ood_code.bin"),
            "--out", str(out), "--wd", "0.01", "--lr", f"{lr:.8g}",
            "--steps", "611", "--schedule", "sft", "--seq-len", "512",
            "--vocab", "8192", "--d", "768", "--layers", "10", "--heads", "12", "--ff", "3072",
            "--micro-seqs", "16", "--accum", "4", "--grad-clip", "1.0",
            "--save-at", "", "--eval-every", "611", "--eval-tokens", "331486",
            "--log-every", "200", "--init-from", str(ck), "--wrap", "--seed", "0",
        ]
        tasks.append({"id": rid, "out": out, "script": TRAIN_100M, "argv": argv})

    fails = run_pool(tasks, slots={"0": 1, "1": 1})
    assert not fails, f"Exp 3 failed: {fails}"

    res = {
        "s0": {
            "A_1e4": last_val(EXP3_OUT / "E1-A-s0-lr1e4" / "train_log.jsonl"),
            "E_1e4": last_val(EXP3_OUT / "E1-E-s0-lr1e4" / "train_log.jsonl"),
            "E_111e4": last_val(EXP3_OUT / "E1-E-s0-lr111e4" / "train_log.jsonl"),
            "E_13e4": last_val(EXP3_OUT / "E1-E-s0-lr13e4" / "train_log.jsonl"),
        },
        "s1": {
            "A_1e4": last_val(LOCAL / "runs100_local" / "E1-A-0.1-s1" / "train_log.jsonl"),
            "E_1e4": last_val(LOCAL / "runs100_local" / "E1-E-s1" / "train_log.jsonl"),
            "E_111e4": last_val(EXP3_OUT / "E1-E-s1-lr111e4" / "train_log.jsonl"),
            "E_13e4": last_val(EXP3_OUT / "E1-E-s1-lr13e4" / "train_log.jsonl"),
        },
        "s2": {
            "A_1e4": last_val(LOCAL / "runs100_local" / "E1-A-0.1-s2" / "train_log.jsonl"),
            "E_1e4": last_val(LOCAL / "runs100_local" / "E1-E-s2" / "train_log.jsonl"),
            "E_111e4": last_val(EXP3_OUT / "E1-E-s2-lr111e4" / "train_log.jsonl"),
            "E_13e4": last_val(EXP3_OUT / "E1-E-s2-lr13e4" / "train_log.jsonl"),
        },
    }
    for s, r in res.items():
        r["delta_orig"] = r["E_1e4"] - r["A_1e4"]
        r["delta_111e4"] = r["E_111e4"] - r["A_1e4"]
        r["delta_13e4"] = r["E_13e4"] - r["A_1e4"]
        r["elim_111e4_pct"] = 100.0 * (1.0 - r["delta_111e4"] / r["delta_orig"])
        r["elim_13e4_pct"] = 100.0 * (1.0 - r["delta_13e4"] / r["delta_orig"])
    summary = {
        "per_seed": res,
        "mean_delta_orig": float(np.mean([res[s]["delta_orig"] for s in ("s0", "s1", "s2")])),
        "mean_delta_111e4": float(np.mean([res[s]["delta_111e4"] for s in ("s0", "s1", "s2")])),
        "mean_delta_13e4": float(np.mean([res[s]["delta_13e4"] for s in ("s0", "s1", "s2")])),
    }
    (SFRT / "study2_exp3_100m.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("EXP 3 SUMMARY:", json.dumps(summary, indent=2), flush=True)


def run_exp4():
    print("\n================ EXP 4: 10M PER-LAYER NORM-SCALED SFT ================", flush=True)
    WDS = [0.01, 0.03, 0.1, 0.3, 1.0]
    ALL_LRS = [3e-5, 5.5e-5, 1e-4, 1.7e-4, 3e-4, 1e-3]
    orig_lr_idx = {1e-4: 0, 3e-4: 1, 1e-3: 2}
    state = json.loads((G1 / "state.json").read_text(encoding="utf-8"))

    def ck10(wd, s):
        return (G1 / f"a_wd{wd:g}_s0" / "ckpt_24415.pt") if s == 0 else (G2 / f"A-{wd:g}-s{s}" / "ckpt_24415.pt")

    # Compute LOSO reference per-tensor norms & reference base_lr at WD=0.1 (4 training seeds -> 1 held-out seed)
    # First load study2 grid to get LOSO base_lr at WD=0.1
    grid = {}
    for wd in WDS:
        for s in range(5):
            for lr in ALL_LRS:
                if lr in orig_lr_idx:
                    v = state["e1_calib"][f"e1_wd{wd:g}_24415_{lr:g}"] if s == 0 else last_val(G3 / f"S1-A-{wd:g}-T_ext-s{s}-lr{orig_lr_idx[lr]}" / "train_log.jsonl")
                else:
                    v = last_val(STUDY2_RUNS / f"S2-A-{wd:g}-T_ext-s{s}-lr_{lr:g}" / "train_log.jsonl")
                grid[(wd, s, lr)] = v

    lr_star_01 = {}
    ref_norms_01 = {}
    for s in range(5):
        pts = sorted([(lr, grid[(0.1, s, lr)]) for lr in ALL_LRS], key=lambda t: t[0])
        b_lr = min(pts, key=lambda t: t[1])[0]
        idx = [p[0] for p in pts].index(b_lr)
        lo = max(0, min(idx - 1, len(pts) - 3))
        sub = pts[lo:lo + 3]
        lx = np.log10([p[0] for p in sub]); ly = np.array([p[1] for p in sub])
        coef = np.polyfit(lx, ly, 2)
        vx = float(np.clip(-coef[1] / (2 * coef[0]), lx.min(), lx.max())) if coef[0] > 0 else np.log10(b_lr)
        lr_star_01[s] = 10 ** vx
        ck = torch.load(ck10(0.1, s), map_location="cpu", weights_only=False)
        ref_norms_01[s] = {k: float(v.float().norm().item()) for k, v in ck["model"].items() if k not in ("cos", "sin") and v.ndim >= 2}

    tasks = []
    for hold_s in range(5):
        tr = [s for s in range(5) if s != hold_s]
        base_lr = float(np.mean([lr_star_01[s] for s in tr]))
        avg_ref = {k: float(np.mean([ref_norms_01[s][k] for s in tr])) for k in ref_norms_01[0]}
        ref_file = EXP4_OUT / f"ref_norms_hold_s{hold_s}.json"
        ref_file.write_text(json.dumps(avg_ref, indent=2), encoding="utf-8")
        for wd in WDS:
            rid = f"LW-A-{wd:g}-T_ext-s{hold_s}"
            out = EXP4_OUT / rid
            argv = [
                "--data", str(TOK / "sft.bin"), "--val", str(TOK / "ood_code.bin"),
                "--out", str(out), "--wd", "0.01", "--lr", f"{base_lr:.8g}",
                "--steps", "611", "--schedule", "sft", "--init-from", str(ck10(wd, hold_s)),
                "--layerwise-norm-ref", str(ref_file),
                "--wrap", "--seed", "0", "--save-at", "",
                "--eval-every", "611", "--eval-tokens", "331486",
                "--micro-seqs", "64", "--accum", "1", "--log-every", "200",
            ]
            tasks.append({"id": rid, "out": out, "script": TRAIN_LW, "argv": argv})

    fails = run_pool(tasks, slots={"0": 2, "1": 2})
    assert not fails, f"Exp 4 failed: {fails}"

    # Evaluate actual end-to-end regret of Per-Layer Norm-Scaled SFT vs Fixed 1e-4 & Oracle
    reg_lw, reg_fixed = [], []
    by_wd = {}
    for wd in WDS:
        lw_vals, f_vals, o_vals = [], [], []
        for s in range(5):
            v_lw = last_val(EXP4_OUT / f"LW-A-{wd:g}-T_ext-s{s}" / "train_log.jsonl")
            v_f = grid[(wd, s, 1e-4)]
            v_o = min(grid[(wd, s, lr)] for lr in ALL_LRS)
            lw_vals.append(v_lw); f_vals.append(v_f); o_vals.append(v_o)
            reg_lw.append(v_lw - v_o)
            reg_fixed.append(v_f - v_o)
        by_wd[str(wd)] = {
            "fixed_1e4": float(np.mean(f_vals)),
            "layerwise_norm_scaled": float(np.mean(lw_vals)),
            "oracle_grid_min": float(np.mean(o_vals)),
            "mean_regret_lw": float(np.mean(np.array(lw_vals) - np.array(o_vals))),
        }
    t_lw, p_lw = stats.ttest_rel(reg_lw, reg_fixed)
    out = {
        "by_wd": by_wd,
        "mean_regret_fixed_1e4": float(np.mean(reg_fixed)),
        "mean_regret_layerwise": float(np.mean(reg_lw)),
        "max_regret_layerwise": float(np.max(reg_lw)),
        "reduction_vs_fixed_1e4_pct": float(100.0 * (1.0 - np.mean(reg_lw) / np.mean(reg_fixed))),
        "paired_t": float(t_lw),
        "paired_p": float(p_lw),
    }
    (SFRT / "study2_exp4_layerwise.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("EXP 4 SUMMARY:", json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    run_exp3()
    run_exp4()
