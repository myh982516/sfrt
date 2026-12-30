"""G1 orchestrator (SFRT 2.5): LR sweep -> H1a runs (seed0 5WD + seeds 1-4 midWD T_norm) -> calibration (E1 30, E2 30, seed SD 4).

Subcommands: lr | train | calib | analyze
State: runs/g1/state.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
G1 = ROOT / "runs" / "g1"
G1.mkdir(parents=True, exist_ok=True)
TOK = ROOT / "data" / "tok"
TRAIN = Path(__file__).resolve().parent / "train_lm.py"
STATE = G1 / "state.json"
WD_LIST = [0.01, 0.03, 0.1, 0.3, 1.0]
SFT_LRS = [1e-4, 3e-4, 1e-3]
NGPU = 2


def load_state():
    if STATE.exists():
        return json.loads(STATE.read_text(encoding="utf-8"))
    return {}


def save_state(s):
    STATE.write_text(json.dumps(s, indent=2), encoding="utf-8")


def is_done(out: Path) -> bool:
    p = Path(out) / "train_log.jsonl"
    try:
        return p.exists() and '"event": "done"' in p.read_text(encoding="utf-8")
    except Exception:
        return False


def run_pool(tasks, max_conc=NGPU):
    pending = [t for t in tasks if not is_done(Path(t["out"]))]
    skipped = len(tasks) - len(pending)
    if skipped:
        print(f"[skip] {skipped} completed tasks", flush=True)
    running = []
    fails = []
    t0 = time.time()
    while pending or running:
        while pending and len(running) < max_conc:
            used = {r["gpu"] for r in running}
            free = [g for g in range(NGPU) if g not in used]
            if not free:
                break
            t = pending.pop(0)
            out = Path(t["out"])
            out.mkdir(parents=True, exist_ok=True)
            # incomplete leftovers from a killed run: clear logs so analysis is clean
            if (out / "train_log.jsonl").exists():
                (out / "train_log.jsonl").unlink()
            if (out / "stdout.log").exists():
                (out / "stdout.log").unlink()
            gpu = free[0]
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
            lf = open(out / "stdout.log", "a", encoding="utf-8")
            proc = subprocess.Popen([sys.executable, str(TRAIN)] + t["argv"], env=env,
                                    stdout=lf, stderr=subprocess.STDOUT)
            running.append({"t": t, "proc": proc, "gpu": gpu, "log": lf})
            print(f"[start] {t['name']} gpu={gpu} t={time.time()-t0:.0f}s", flush=True)
        time.sleep(3)
        for r in running[:]:
            if r["proc"].poll() is not None:
                code = r["proc"].returncode
                r["log"].close()
                running.remove(r)
                print(f"[done] {r['t']['name']} code={code} elapsed={time.time()-t0:.0f}s", flush=True)
                if code != 0:
                    fails.append(r["t"]["name"])
    return fails


def read_records(out: Path):
    recs = []
    p = out / "train_log.jsonl"
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            try:
                recs.append(json.loads(line))
            except Exception:
                pass
    return recs


# ---------------- stage: lr sweep ----------------
def stage_lr():
    tasks = []
    for lr in [3e-4, 6e-4, 1.2e-3]:
        name = f"lrsw_{lr:g}"
        out = G1 / name
        tasks.append({"name": name, "out": str(out), "argv": [
            "--data", str(TOK / "pretrain.bin"), "--val", str(TOK / "val.bin"), "--out", str(out),
            "--wd", "0.1", "--lr", str(lr), "--lr-min", str(lr / 10), "--steps", "611",
            "--lr-norm-steps", "6104", "--schedule", "wsd", "--seed", "0",
            "--save-at", "", "--eval-every", "611", "--eval-tokens", "100000",
            "--micro-seqs", "64", "--accum", "1", "--log-every", "50"]})
    fails = run_pool(tasks)
    res = {}
    for t in tasks:
        recs = read_records(Path(t["out"]))
        vl = [r["val_loss"] for r in recs if "val_loss" in r]
        res[t["name"]] = vl[-1] if vl else None
    print("lr sweep val loss:", res, flush=True)
    ok = {k: v for k, v in res.items() if v is not None}
    if not ok or fails:
        print("FAILS", fails, flush=True)
    lrs = {f"lrsw_{lr:g}": lr for lr in [3e-4, 6e-4, 1.2e-3]}
    best_name = min(ok, key=ok.get)
    eta = lrs[best_name]
    st = load_state()
    st["lr_sweep"] = {k: {"lr": lrs[k], "val_loss": ok[k]} for k in ok}
    st["eta_peak"] = eta
    save_state(st)
    print("eta_peak =", eta, flush=True)


# ---------------- stage: H1a seed0 5WD + seed SD runs ----------------
def stage_train():
    st = load_state()
    eta = st["eta_peak"]
    tasks = []
    for wd in WD_LIST:
        name = f"a_wd{wd:g}_s0"
        out = G1 / name
        tasks.append({"name": name, "out": str(out), "argv": [
            "--data", str(TOK / "pretrain.bin"), "--val", str(TOK / "val.bin"), "--out", str(out),
            "--wd", str(wd), "--lr", str(eta), "--lr-min", str(eta / 10),
            "--steps", "24415", "--lr-norm-steps", "6104", "--schedule", "wsd", "--seed", "0",
            "--save-at", "6104,24415", "--eval-every", "50", "--eval-tokens", "50000",
            "--micro-seqs", "64", "--accum", "1", "--log-every", "500"]})
    for seed in [1, 2, 3, 4]:
        name = f"a_wd0.1_s{seed}_tnorm"
        out = G1 / name
        tasks.append({"name": name, "out": str(out), "argv": [
            "--data", str(TOK / "pretrain.bin"), "--val", str(TOK / "val.bin"), "--out", str(out),
            "--wd", "0.1", "--lr", str(eta), "--lr-min", str(eta / 10),
            "--steps", "6104", "--lr-norm-steps", "6104", "--schedule", "wsd", "--seed", str(seed),
            "--save-at", "6104", "--eval-every", "50", "--eval-tokens", "50000",
            "--micro-seqs", "64", "--accum", "1", "--log-every", "500"]})
    # run big first? keep order; if stragglers, fine.
    fails = run_pool(tasks)
    print("train fails:", fails, flush=True)


# ---------------- stage: calibration ----------------
def stage_calib_e1():
    st = load_state()
    eta = st["eta_peak"]
    tasks = []
    for wd in WD_LIST:
        for step in [6104, 24415]:
            ck = G1 / f"a_wd{wd:g}_s0" / f"ckpt_{step}.pt"
            if not ck.exists():
                print("MISSING ckpt", ck, flush=True)
            for lr in SFT_LRS:
                name = f"e1_wd{wd:g}_{step}_{lr:g}"
                out = G1 / name
                tasks.append({"name": name, "out": str(out), "argv": [
                    "--data", str(TOK / "sft.bin"), "--val", str(TOK / "ood_code.bin"), "--out", str(out),
                    "--wd", "0.01", "--lr", str(lr), "--steps", "611", "--schedule", "sft",
                    "--init-from", str(ck), "--wrap", "--seed", "0",
                    "--save-at", "", "--eval-every", "611", "--eval-tokens", "331486",
                    "--micro-seqs", "64", "--accum", "1", "--log-every", "200"]})
    fails = run_pool(tasks)
    res = {}
    for t in tasks:
        recs = read_records(Path(t["out"]))
        vl = [r["val_loss"] for r in recs if "val_loss" in r]
        res[t["name"]] = vl[-1] if vl else None
    print("E1 calib:", json.dumps(res), flush=True)
    st["e1_calib"] = res
    # choose lr*: mean over 10 ckpts
    means = {}
    for lr in SFT_LRS:
        vals = []
        for wd in WD_LIST:
            for step in [6104, 24415]:
                v = res.get(f"e1_wd{wd:g}_{step}_{lr:g}")
                if v is not None:
                    vals.append(v)
        means[lr] = float(np.mean(vals)) if vals else None
    print("E1 mean by lr:", means, flush=True)
    lr_star = min(means, key=lambda k: means[k])
    st["lr_star"] = lr_star
    st["e1_mean_by_lr"] = {str(k): v for k, v in means.items()}
    st["e1_sesoi_denominator"] = means[lr_star]
    st["e1_sesoi_2pct"] = 0.02 * means[lr_star]
    save_state(st)
    print("lr* =", lr_star, "SESOI_E1 =", st["e1_sesoi_2pct"], flush=True)
    print("fails:", fails, flush=True)


def stage_calib_e2():
    st = load_state()
    lr_star = st["lr_star"]
    tasks = []
    for wd in WD_LIST:
        for step in [6104, 24415]:
            ck = G1 / f"a_wd{wd:g}_s0" / f"ckpt_{step}.pt"
            for lr in SFT_LRS:
                name = f"e2_wd{wd:g}_{step}_{lr:g}"
                out = G1 / name
                tasks.append({"name": name, "out": str(out), "argv": [
                    "--data", str(TOK / "new_task.bin"), "--val", str(TOK / "new_task_eval.bin"),
                    "--out", str(out), "--wd", "0.01", "--lr", str(lr), "--steps", "611",
                    "--schedule", "sft", "--init-from", str(ck), "--wrap", "--seed", "0",
                    "--save-at", "", "--eval-every", "12", "--eval-tokens", "80000",
                    "--micro-seqs", "64", "--accum", "1", "--log-every", "200"]})
    # seed SD E1 runs: seeds 1-4 mid wd T_norm, sft with lr_star -> ood loss
    for seed in [1, 2, 3, 4]:
        ck = G1 / f"a_wd0.1_s{seed}_tnorm" / "ckpt_6104.pt"
        name = f"e1seed_s{seed}_wd0.1_6104"
        out = G1 / name
        tasks.append({"name": name, "out": str(out), "argv": [
            "--data", str(TOK / "sft.bin"), "--val", str(TOK / "ood_code.bin"), "--out", str(out),
            "--wd", "0.01", "--lr", str(lr_star), "--steps", "611", "--schedule", "sft",
            "--init-from", str(ck), "--wrap", "--seed", "0",
            "--save-at", "", "--eval-every", "611", "--eval-tokens", "331486",
            "--micro-seqs", "64", "--accum", "1", "--log-every", "200"]})
    fails = run_pool(tasks)
    print("calib e2+seedSD fails:", fails, flush=True)


# ---------------- analyze ----------------
def analyze_e2():
    st = load_state()
    # parse all e2 runs: val_loss by step
    curves = {}
    for wd in WD_LIST:
        for step in [6104, 24415]:
            per_lr = {}
            for lr in SFT_LRS:
                name = f"e2_wd{wd:g}_{step}_{lr:g}"
                recs = read_records(G1 / name)
                pts = {r["step"]: r["val_loss"] for r in recs if "val_loss" in r}
                per_lr[lr] = pts
            if all(len(v) > 0 for v in per_lr.values()):
                steps = sorted(set.intersection(*[set(v) for v in per_lr.values()]))
                env = {s: min(per_lr[lr][s] for lr in per_lr) for s in steps}
                curves[(wd, step)] = env
    print("e2 curves:", len(curves), flush=True)
    if not curves:
        return
    # candidate target steps in 40%-70% of 611 (restricted to the actual eval grid)
    all_steps = sorted(set.intersection(*[set(c.keys()) for c in curves.values()]))
    cand = [s for s in all_steps if 0.4 * 611 <= s <= 0.7 * 611]
    best = None
    for target_step in cand:
        vals = [c[target_step] for c in curves.values()]
        if not vals:
            continue
        L = float(np.median(vals))
        ttt = []
        for c in curves.values():
            stp = None
            for s in sorted(c):
                if c[s] <= L:
                    stp = s
                    break
            ttt.append(stp if stp is not None else 611)
        med = float(np.median(ttt))
        if 0.4 * 611 <= med <= 0.7 * 611:
            if best is None or abs(med - 0.5 * 611) < abs(best["median_step"] - 0.5 * 611):
                best = {"L_star": L, "median_step": med, "target_step": target_step,
                        "median_tokens": med * 32768, "ttt": ttt}
    if best is None:
        # fallback: median loss at 50%
        target_step = 312
        vals = [c[target_step] for c in curves.values() if target_step in c]
        L = float(np.median(vals))
        ttt = []
        for c in curves.values():
            stp = None
            for s in sorted(c):
                if c[s] <= L:
                    stp = s
                    break
            ttt.append(stp if stp is not None else 611)
        best = {"L_star": L, "median_step": float(np.median(ttt)), "target_step": target_step,
                "median_tokens": float(np.median(ttt)) * 32768, "ttt": ttt}
    st["L_star"] = best["L_star"]
    st["e2_calib"] = {str(k): v for k, v in curves.items()}
    st["e2_target_median_step"] = best["median_step"]
    st["e2_target_median_tokens"] = best["median_tokens"]
    st["e2_sesoi_20pct"] = 0.2 * best["median_tokens"]
    # seed SD: E1 values for mid wd T_norm seeds 0..4
    vals = []
    lrs = st["lr_star"]
    name0 = f"e1_wd0.1_6104_{lrs:g}"
    recs = read_records(G1 / name0)
    v0 = [r["val_loss"] for r in recs if "val_loss" in r]
    if v0:
        vals.append(float(v0[-1]))
    for seed in [1, 2, 3, 4]:
        recs = read_records(G1 / f"e1seed_s{seed}_wd0.1_6104")
        v = [r["val_loss"] for r in recs if "val_loss" in r]
        if v:
            vals.append(float(v[-1]))
    if len(vals) >= 2:
        st["seed_sd_e1"] = float(np.std(vals, ddof=1))
        st["seed_e1_values"] = vals
    save_state(st)
    print(json.dumps({k: st[k] for k in ["lr_star", "e1_sesoi_2pct", "e1_sesoi_denominator"] if k in st}, indent=2), flush=True)
    print(json.dumps({k: st[k] for k in ["L_star", "e2_target_median_step", "e2_target_median_tokens", "e2_sesoi_20pct", "seed_sd_e1"] if k in st}, indent=2), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["lr", "train", "calib_e1", "calib_e2", "analyze"])
    args = ap.parse_args()
    if args.stage == "lr":
        stage_lr()
    elif args.stage == "train":
        stage_train()
    elif args.stage == "calib_e1":
        stage_calib_e1()
    elif args.stage == "calib_e2":
        stage_calib_e2()
    elif args.stage == "analyze":
        analyze_e2()


if __name__ == "__main__":
    main()
