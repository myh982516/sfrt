"""Deep Research Tracks A & B on 2x2080Ti:
- Track A: Reference-Free SelfCalibratedAdamW on new_task (WikiText-103) across 25 T_ext checkpoints:
    1) Zero-shot transfer using ood_code (c_0, beta)
    2) Task-calibrated (seed 0 on new_task)
- Track B: Component ablation on 40 held-out (s1..s4) 10M T_norm + T_ext ood_code checkpoints:
    - G_0 only (alpha=0.0, global LR from G_0, no per-layer RMS scaling)
    vs already-completed (G_0 + per-layer alpha=0.80) and fixed 1e-4.
"""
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

PYTHON = sys.executable
SFRT = Path("<workspace>/sfrt")
LOCAL = Path("<workspace>/sfrt_local")
TOK = SFRT / "data" / "tok"
TRAIN_LW = LOCAL / "train_lm_layerwise.py"
G1 = SFRT / "runs" / "g1"
G2 = SFRT / "runs" / "g2"
OUT = LOCAL / "deep_research_runs"
OUT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(SFRT / "scripts"))
from train_lm import LM, Batcher  # noqa: E402
sys.path.insert(0, str(LOCAL))
from self_cal_sft import probe_grad_norm  # noqa: E402

WDS = [0.01, 0.03, 0.1, 0.3, 1.0]
SLOTS = {"0": 1, "1": 1}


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
    sc10 = json.loads((SFRT / "study3_selfcal_10m.json").read_text(encoding="utf-8"))

    # 1. Run probes in isolated child process so parent holds ZERO CUDA context
    probe_file = OUT / "deep_research_probes.json"
    if not probe_file.exists():
        rc = subprocess.call([PYTHON, str(LOCAL / "probe_deep_research.py")])
        assert rc == 0, "Probing failed"
    pdata = json.loads(probe_file.read_text(encoding="utf-8"))
    probes_nt = {(wd, s): pdata["new_task"][f"{wd:g}_{s}"] for wd in WDS for s in range(5)}
    probes_c = {(prog, wd, s): pdata["ood_code"][f"{prog}_{wd:g}_{s}"] for prog in ("T_norm", "T_ext") for wd in WDS for s in range(1, 5)}

    # Fit (c_0_nt, beta_nt) on new_task seed 0 ONLY (5 points)
    s0_x = [math.log10(probes_nt[(item["wd"], 0)]["grad_norm"]) for item in unified["T_ext_new_task_wikitext103"]["per_checkpoint"] if item["seed"] == 0]
    s0_y = [math.log10(item["quad_lr_star"]) for item in unified["T_ext_new_task_wikitext103"]["per_checkpoint"] if item["seed"] == 0]
    reg_nt = stats.linregress(s0_x, s0_y)
    c0_nt, beta_nt = 10 ** float(reg_nt.intercept), -float(reg_nt.slope)

    # Also zero-shot from ood_code seed 0
    c0_code = sc10["calib_seed0_only"]["c_0"]
    beta_code = sc10["calib_seed0_only"]["beta"]
    print(f"[new_task seed0 calib] R2={reg_nt.rvalue**2:.4f}, beta={beta_nt:.4f}, c0={c0_nt:.4e}", flush=True)
    print(f"[ood_code zero-shot]   beta={beta_code:.4f}, c0={c0_code:.4e}", flush=True)

    tasks = []
    # Track A1: new_task task-calibrated (s1..s4, 20 runs) + Track A2: new_task zero-shot from ood_code (s1..s4, 20 runs)
    for wd in WDS:
        for s in range(1, 5):
            p = ckpt_path(wd, s, "T_ext")
            ck = torch.load(p, map_location="cpu", weights_only=False)
            sd = ck["model"]
            rms_vals = [float(v.float().pow(2).mean().sqrt().item()) for k, v in sd.items() if k not in ("cos", "sin") and v.ndim >= 2]
            rms_geo = math.exp(sum(math.log(r) for r in rms_vals) / len(rms_vals))
            ref_dict = {}
            for name, v in sd.items():
                if name not in ("cos", "sin") and v.ndim >= 2:
                    cur_n = float(v.float().norm().item())
                    rms_l = float(v.float().pow(2).mean().sqrt().item())
                    ref_dict[name] = cur_n / ((rms_l / rms_geo) ** 0.80)
            rf = OUT / f"ref_nt_wd{wd:g}_s{s}.json"
            rf.write_text(json.dumps(ref_dict), encoding="utf-8")

            gn = probes_nt[(wd, s)]["grad_norm"]
            for tag, c0, bt in [("NT_taskcal", c0_nt, beta_nt), ("NT_zeroshot", c0_code, beta_code)]:
                lr_pred = max(1e-5, min(1e-3, c0 * (gn ** (-bt))))
                rid = f"{tag}-wd{wd:g}-s{s}"
                d = OUT / rid
                argv = [
                    "--data", str(TOK / "new_task.bin"), "--val", str(TOK / "new_task_eval.bin"),
                    "--out", str(d), "--wd", "0.01", "--lr", f"{lr_pred:.8g}",
                    "--steps", "611", "--schedule", "sft", "--init-from", str(p),
                    "--layerwise-norm-ref", str(rf),
                    "--wrap", "--seed", "0", "--save-at", "",
                    "--eval-every", "611", "--eval-tokens", "80000",
                    "--micro-seqs", "64", "--accum", "1", "--log-every", "200",
                ]
                tasks.append({"id": rid, "track": tag, "wd": wd, "s": s, "prog": "T_ext", "lr": lr_pred, "out": d, "argv": argv})

    # Track B: G_0-only (alpha=0.0, no per-layer scaling) on 40 held-out ood_code checkpoints (T_norm + T_ext, s1..s4)
    for prog in ("T_norm", "T_ext"):
        for wd in WDS:
            for s in range(1, 5):
                p = ckpt_path(wd, s, prog)
                gn = probes_c[(prog, wd, s)]["grad_norm"]
                lr_pred = max(1e-5, min(1e-3, c0_code * (gn ** (-beta_code))))
                rid = f"AB_G0only-{prog}-wd{wd:g}-s{s}"
                d = OUT / rid
                argv = [
                    "--data", str(TOK / "sft.bin"), "--val", str(TOK / "ood_code.bin"),
                    "--out", str(d), "--wd", "0.01", "--lr", f"{lr_pred:.8g}",
                    "--steps", "611", "--schedule", "sft", "--init-from", str(p),
                    "--wrap", "--seed", "0", "--save-at", "",
                    "--eval-every", "611", "--eval-tokens", "331486",
                    "--micro-seqs", "64", "--accum", "1", "--log-every", "200",
                ]
                tasks.append({"id": rid, "track": "AB_G0only", "wd": wd, "s": s, "prog": prog, "lr": lr_pred, "out": d, "argv": argv})

    pending = [t for t in tasks if not is_done(t["out"])]
    print(f"[deep_research] total={len(tasks)} pending={len(pending)}", flush=True)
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
        time.sleep(3)
        for r in running[:]:
            if r["proc"].poll() is not None:
                code = r["proc"].returncode
                r["log"].close()
                running.remove(r)
                if code != 0:
                    fails.append(r["t"]["id"])
                    print(f"[FAIL] {r['t']['id']} code={code}", flush=True)
                elif len(pending) % 10 == 0 or len(pending) < 5:
                    print(f"[progress] done={len(tasks)-len(pending)-len(running)}/{len(tasks)} elapsed={time.time()-t0:.0f}s", flush=True)
    assert not fails, f"Failed: {fails}"

    # Summarize Track A & Track B
    nt_lookup = {(it["wd"], it["seed"]): {"oracle": min(it["losses"].values()), "f1": it["losses"]["0.0001"], "f3": it["losses"]["0.0003"]}
                 for it in unified["T_ext_new_task_wikitext103"]["per_checkpoint"]}
    code_lookup = {}
    for sk, prog in [("T_norm_ood_code", "T_norm"), ("T_ext_ood_code", "T_ext")]:
        for it in unified[sk]["per_checkpoint"]:
            code_lookup[(prog, it["wd"], it["seed"])] = {"oracle": min(it["losses"].values()), "f1": it["losses"]["0.0001"]}

    nt_res = {"NT_taskcal": [], "NT_zeroshot": [], "fixed_1e4": [], "fixed_3e4": []}
    for t in tasks:
        if t["track"] in ("NT_taskcal", "NT_zeroshot"):
            v = last_val(t["out"])
            lk = nt_lookup[(t["wd"], t["s"])]
            nt_res[t["track"]].append(v - lk["oracle"])
            if t["track"] == "NT_taskcal":
                nt_res["fixed_1e4"].append(lk["f1"] - lk["oracle"])
                nt_res["fixed_3e4"].append(lk["f3"] - lk["oracle"])

    ab_res = {"G0_only": [], "fixed_1e4": []}
    for t in tasks:
        if t["track"] == "AB_G0only":
            v = last_val(t["out"])
            lk = code_lookup[(t["prog"], t["wd"], t["s"])]
            ab_res["G0_only"].append(v - lk["oracle"])
            ab_res["fixed_1e4"].append(lk["f1"] - lk["oracle"])

    t_nt1, p_nt1 = stats.ttest_rel(nt_res["NT_taskcal"], nt_res["fixed_1e4"])
    t_nt2, p_nt2 = stats.ttest_rel(nt_res["NT_zeroshot"], nt_res["fixed_1e4"])
    t_ab, p_ab = stats.ttest_rel(ab_res["G0_only"], ab_res["fixed_1e4"])

    out_json = {
        "track_A_new_task_oos20": {
            "seed0_calib_r2": float(reg_nt.rvalue**2),
            "seed0_calib_beta": beta_nt,
            "fixed_1e4_mean_regret": float(np.mean(nt_res["fixed_1e4"])),
            "fixed_3e4_mean_regret": float(np.mean(nt_res["fixed_3e4"])),
            "taskcal_mean_regret": float(np.mean(nt_res["NT_taskcal"])),
            "taskcal_reduction_vs_1e4_pct": float(100.0 * (1.0 - np.mean(nt_res["NT_taskcal"]) / np.mean(nt_res["fixed_1e4"]))),
            "taskcal_p": float(p_nt1),
            "zeroshot_mean_regret": float(np.mean(nt_res["NT_zeroshot"])),
            "zeroshot_reduction_vs_1e4_pct": float(100.0 * (1.0 - np.mean(nt_res["NT_zeroshot"]) / np.mean(nt_res["fixed_1e4"]))),
            "zeroshot_p": float(p_nt2),
        },
        "track_B_ablation_oos40": {
            "fixed_1e4_mean_regret": float(np.mean(ab_res["fixed_1e4"])),
            "G0_only_mean_regret": float(np.mean(ab_res["G0_only"])),
            "G0_only_reduction_pct": float(100.0 * (1.0 - np.mean(ab_res["G0_only"]) / np.mean(ab_res["fixed_1e4"]))),
            "G0_only_p": float(p_ab),
            "G0_plus_perlayer_alpha080_mean_regret": sc10["oos_40_ckpts"]["selfcal_mean_regret"],
            "G0_plus_perlayer_alpha080_reduction_pct": sc10["oos_40_ckpts"]["reduction_pct"],
        },
    }
    (SFRT / "deep_research_ablation.json").write_text(json.dumps(out_json, indent=2) + "\n", encoding="utf-8")
    print("DEEP_RESEARCH_AB_DONE", flush=True)
    print(json.dumps(out_json, indent=2), flush=True)


if __name__ == "__main__":
    main()
