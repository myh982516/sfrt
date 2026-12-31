"""Local 2x2080Ti 10M Reference-Free Cross-Stage Self-Calibrated Per-Layer SFT (50 checkpoints)."""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy import stats

PYTHON = r"E:\ComfyUI-aki-v3.2\python\python.exe"
SFRT = Path(r"E:\SFRT\sfrt")
LOCAL = Path(r"E:\SFRT\sfrt_local")
TOK = SFRT / "data" / "tok"
TRAIN_LW = LOCAL / "train_lm_layerwise.py"
G1 = SFRT / "runs" / "g1"
G2 = SFRT / "runs" / "g2"
OUT = LOCAL / "study3_selfcal_10m"
OUT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(SFRT / "scripts"))
from train_lm import LM, Batcher  # noqa: E402
sys.path.insert(0, str(LOCAL))
from self_cal_sft import probe_grad_norm  # noqa: E402

WDS = [0.01, 0.03, 0.1, 0.3, 1.0]
SLOTS = {"0": 2, "1": 2}


def is_done(d: Path) -> bool:
    p = d / "train_log.jsonl"
    try:
        return p.exists() and '"event": "done"' in p.read_text(encoding="utf-8")
    except Exception:
        return False


def last_val(d: Path) -> float:
    v = [json.loads(l)["val_loss"] for l in (d / "train_log.jsonl").read_text(encoding="utf-8").splitlines() if "val_loss" in l]
    return float(v[-1])


def ckpt_path(wd: float, s: int, prog: str) -> Path:
    step = 6104 if prog == "T_norm" else 24415
    if s == 0:
        return G1 / f"a_wd{wd:g}_s0" / f"ckpt_{step}.pt"
    if prog == "T_norm" and wd == 0.1:
        return G1 / f"a_wd0.1_s{s}_tnorm" / "ckpt_6104.pt"
    return G2 / f"A-{wd:g}-s{s}" / f"ckpt_{step}.pt"


def main():
    unified = json.loads((SFRT / "study2_unified_audit.json").read_text(encoding="utf-8"))
    batcher = Batcher(str(TOK / "sft.bin"), 512, 16, wrap=True)
    tx, ty = batcher.get(0)
    tx, ty = tx.cuda(), ty.cuda()

    # Probe all 50 checkpoints (~30 seconds total)
    probes = {}
    for stage_key, prog in [("T_norm_ood_code", "T_norm"), ("T_ext_ood_code", "T_ext")]:
        for wd in WDS:
            for s in range(5):
                p = ckpt_path(wd, s, prog)
                ck = torch.load(p, map_location="cuda", weights_only=False)
                m = LM().cuda()
                m.load_state_dict(ck["model"])
                st = probe_grad_norm(m, tx, ty)
                probes[(prog, wd, s)] = st
                del m, ck
    torch.cuda.empty_cache()

    # Fit (c_0, beta) strictly on seed 0 ONLY (10 points), then evaluate out-of-sample on all 40 held-out checkpoints (s1..s4)!
    s0_x, s0_y = [], []
    for stage_key, prog in [("T_norm_ood_code", "T_norm"), ("T_ext_ood_code", "T_ext")]:
        for item in unified[stage_key]["per_checkpoint"]:
            if item["seed"] == 0:
                s0_x.append(math.log10(probes[(prog, item["wd"], 0)]["grad_norm"]))
                s0_y.append(math.log10(item["quad_lr_star"]))
    reg = stats.linregress(s0_x, s0_y)
    c_0 = 10 ** float(reg.intercept)
    beta = -float(reg.slope)
    print(f"[calib on seed0 only] R2={reg.rvalue**2:.4f}, beta={beta:.4f}, c_0={c_0:.4e}", flush=True)

    # Build tasks for all 50 checkpoints (reference-free per-layer scale alpha=0.80)
    tasks = []
    for prog in ("T_norm", "T_ext"):
        for wd in WDS:
            for s in range(5):
                p = ckpt_path(wd, s, prog)
                pred_lr = c_0 * (probes[(prog, wd, s)]["grad_norm"] ** (-beta))
                ck = torch.load(p, map_location="cpu", weights_only=False)
                sd = ck["model"]
                rms_vals = [float(v.float().pow(2).mean().sqrt().item()) for k, v in sd.items() if k not in ("cos", "sin") and v.ndim >= 2]
                rms_geo = math.exp(sum(math.log(r) for r in rms_vals) / len(rms_vals))
                ref_dict = {}
                for name, v in sd.items():
                    if name not in ("cos", "sin") and v.ndim >= 2:
                        cur_n = float(v.float().norm().item())
                        rms_l = float(v.float().pow(2).mean().sqrt().item())
                        scale = (rms_l / rms_geo) ** 0.80
                        ref_dict[name] = cur_n / scale
                rf = OUT / f"ref_free_{prog}_wd{wd:g}_s{s}.json"
                rf.write_text(json.dumps(ref_dict), encoding="utf-8")

                rid = f"SC-{prog}-A-{wd:g}-s{s}"
                d = OUT / rid
                argv = [
                    "--data", str(TOK / "sft.bin"), "--val", str(TOK / "ood_code.bin"),
                    "--out", str(d), "--wd", "0.01", "--lr", f"{pred_lr:.8g}",
                    "--steps", "611", "--schedule", "sft", "--init-from", str(p),
                    "--layerwise-norm-ref", str(rf),
                    "--wrap", "--seed", "0", "--save-at", "",
                    "--eval-every", "611", "--eval-tokens", "331486",
                    "--micro-seqs", "64", "--accum", "1", "--log-every", "200",
                ]
                tasks.append({"id": rid, "out": d, "argv": argv, "prog": prog, "wd": wd, "s": s, "pred_lr": pred_lr})

    pending = [t for t in tasks if not is_done(t["out"])]
    print(f"[pool] total={len(tasks)} pending={len(pending)}", flush=True)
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
            proc = subprocess.Popen([PYTHON, str(TRAIN_LW)] + t["argv"], env=env, stdout=lf, stderr=subprocess.STDOUT)
            running.append({"t": t, "proc": proc, "gpu": gpu, "log": lf})
            print(f"[start] {t['id']} gpu={gpu} lr={t['pred_lr']:.5g} t={time.time()-t0:.0f}s", flush=True)
        time.sleep(3)
        for r in running[:]:
            if r["proc"].poll() is not None:
                code = r["proc"].returncode
                r["log"].close()
                running.remove(r)
                print(f"[done] {r['t']['id']} code={code} elapsed={time.time()-t0:.0f}s", flush=True)
                if code != 0:
                    fails.append(r["t"]["id"])
    assert not fails, f"Failed: {fails}"

    # Evaluate out-of-sample (s1..s4, 40 checkpoints) and all 50 checkpoints
    lookup = {}
    for stage_key, prog in [("T_norm_ood_code", "T_norm"), ("T_ext_ood_code", "T_ext")]:
        for item in unified[stage_key]["per_checkpoint"]:
            oracle = min(item["losses"].values())
            lookup[(prog, item["wd"], item["seed"])] = {"oracle": oracle, "fixed_1e4": item["losses"]["0.0001"]}

    reg_sc_oos, reg_f1_oos = [], []
    by_stage = {"T_norm": {"sc": [], "f1": []}, "T_ext": {"sc": [], "f1": []}}
    for t in tasks:
        v = last_val(t["out"])
        lk = lookup[(t["prog"], t["wd"], t["s"])]
        r_sc = v - lk["oracle"]
        r_f1 = lk["fixed_1e4"] - lk["oracle"]
        if t["s"] != 0:
            reg_sc_oos.append(r_sc)
            reg_f1_oos.append(r_f1)
            by_stage[t["prog"]]["sc"].append(r_sc)
            by_stage[t["prog"]]["f1"].append(r_f1)

    t_oos, p_oos = stats.ttest_rel(reg_sc_oos, reg_f1_oos)
    summary = {
        "calib_seed0_only": {"c_0": c_0, "beta": beta, "r2": float(reg.rvalue**2)},
        "oos_40_ckpts": {
            "fixed_1e4_mean_regret": float(np.mean(reg_f1_oos)),
            "selfcal_mean_regret": float(np.mean(reg_sc_oos)),
            "selfcal_max_regret": float(np.max(reg_sc_oos)),
            "reduction_pct": float(100.0 * (1.0 - np.mean(reg_sc_oos) / np.mean(reg_f1_oos))),
            "paired_t": float(t_oos),
            "paired_p": float(p_oos),
        },
        "by_stage_oos": {
            st: {
                "fixed_1e4": float(np.mean(by_stage[st]["f1"])),
                "selfcal": float(np.mean(by_stage[st]["sc"])),
                "reduction_pct": float(100.0 * (1.0 - np.mean(by_stage[st]["sc"]) / np.mean(by_stage[st]["f1"]))),
            } for st in ("T_norm", "T_ext")
        },
    }
    (SFRT / "study3_selfcal_10m.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("SELFCAL_10M_DONE", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
