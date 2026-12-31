"""MI308X 100M Reference-Free Self-Calibrated SFT + Cross-Stage (2 TPP vs 8 TPP) runner.

Upload self_cal_sft.py and run_mi308x_selfcal.py to /mnt/workspace/ and run:
  python run_mi308x_selfcal.py 2>&1 | tee selfcal_100m.log
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/mnt/workspace")
sys.path.insert(0, str(ROOT))
from train_lm_rocm_study2 import LM, Batcher  # noqa: E402
from self_cal_sft import probe_grad_norm  # noqa: E402

TRAIN = ROOT / "train_lm_rocm_study2.py"
RUNS = ROOT / "runs100"
OUT = RUNS / "study3_selfcal_100m"
OUT.mkdir(parents=True, exist_ok=True)


def find_bin(name: str) -> Path:
    for cand in [ROOT / name, ROOT / "data" / "tok" / name, ROOT / "sfrt" / "data" / "tok" / name]:
        if cand.exists():
            return cand
    raise FileNotFoundError(name)


SFT_BIN = find_bin("sft.bin")
OOD_BIN = find_bin("ood_code.bin")


def is_done(d: Path) -> bool:
    p = d / "train_log.jsonl"
    try:
        return p.exists() and '"event": "done"' in p.read_text(encoding="utf-8")
    except Exception:
        return False


def last_val(d: Path) -> float:
    v = [json.loads(l)["val_loss"] for l in (d / "train_log.jsonl").read_text(encoding="utf-8").splitlines() if "val_loss" in l]
    return float(v[-1])


def run_sft(rid: str, ck: Path, lr: float, lw_ref: Path | None = None) -> float:
    d = OUT / rid
    if is_done(d):
        v = last_val(d)
        print(f"[skip] {rid} val={v:.6f}", flush=True)
        return v
    d.mkdir(parents=True, exist_ok=True)
    for fn in ("train_log.jsonl", "stdout.log"):
        if (d / fn).exists():
            (d / fn).unlink()
    argv = [
        sys.executable, str(TRAIN),
        "--data", str(SFT_BIN), "--val", str(OOD_BIN), "--out", str(d),
        "--wd", "0.01", "--lr", f"{lr:.8g}", "--steps", "611", "--schedule", "sft",
        "--seq-len", "512", "--vocab", "8192", "--d", "768", "--layers", "10", "--heads", "12", "--ff", "3072",
        "--micro-seqs", "16", "--accum", "4", "--grad-clip", "1.0",
        "--save-at", "", "--eval-every", "611", "--eval-tokens", "331486",
        "--log-every", "200", "--init-from", str(ck), "--wrap", "--seed", "0",
    ]
    if lw_ref is not None:
        argv += ["--layerwise-norm-ref", str(lw_ref)]
    t0 = time.time()
    lf = open(d / "stdout.log", "w", encoding="utf-8")
    code = subprocess.call(argv, stdout=lf, stderr=subprocess.STDOUT)
    lf.close()
    assert code == 0, f"Failed {rid}"
    v = last_val(d)
    print(f"[done] {rid} lr={lr:.6g} val={v:.6f} ({time.time()-t0:.0f}s)", flush=True)
    return v


def main():
    ckpts = {
        "WD0.01_6104": RUNS / "study2_100m" / "A-0.01-s0" / "ckpt_6104.pt",
        "WD0.1_6104": RUNS / "A-0.1-s0" / "ckpt_6104.pt",
        "WD1.0_6104": RUNS / "study2_100m" / "A-1-s0" / "ckpt_6104.pt",
        "WD0.1_24415": RUNS / "A-0.1-s0" / "ckpt_24415.pt",
    }
    for k, p in ckpts.items():
        assert p.exists(), f"Missing {k}: {p}"

    # 1. Measure 1-batch fp32 grad_norm & rms_geo on all 4 100M checkpoints
    batcher = Batcher(str(SFT_BIN), 512, 16, wrap=True)
    tx, ty = batcher.get(0)
    tx, ty = tx.cuda(), ty.cuda()

    probes = {}
    for k, p in ckpts.items():
        ck = torch.load(p, map_location="cuda", weights_only=False)
        m = LM(V=8192, d=768, L=10, H=12, ff=3072, T=512).cuda()
        m.load_state_dict(ck["model"])
        st = probe_grad_norm(m, tx, ty)
        probes[k] = st
        print(f"[probe] {k:12s} | grad_norm={st['grad_norm']:.3f} | rms_geo={st['rms_geo']:.5f} | l0={st['probe_loss']:.3f}", flush=True)
        del m, ck
        torch.cuda.empty_cache()

    # 2. Anchor c_0 purely on WD0.1_6104 (1.60653e-4, gn_0.1) with exponent beta=0.50 (or test gn-predicted LR directly!)
    # Wait: let's test the pure 10M-derived power law vs anchored at WD0.1_6104 with beta=0.50 & per-layer rms^0.42
    gn_ref = probes["WD0.1_6104"]["grad_norm"]
    lr_ref = 0.00016065317359835566  # from study2_100m_results.json

    # Build reference-free per-layer scale file (target_norm = ||W_l|| * (rms_geo / rms(W_l))^alpha -> lr_scale = (rms(W_l)/rms_geo)^alpha)
    results = {"probes": probes, "selfcal_runs": {}, "ckpt24415_grid": {}}
    for k, p in ckpts.items():
        pred_lr = lr_ref * ((probes[k]["grad_norm"] / gn_ref) ** (-0.50))
        # Also write reference-free layerwise norm ref so train_lm_rocm_study2 multiplies by (rms(W_l)/rms_geo)^0.42
        ck = torch.load(p, map_location="cpu", weights_only=False)
        sd = ck["model"]
        rms_vals = [float(v.float().pow(2).mean().sqrt().item()) for v in sd.values() if v.ndim >= 2]
        rms_geo = math.exp(sum(math.log(r) for r in rms_vals) / len(rms_vals))
        # train_lm_rocm_study2 sets lr_scale = cur_n / ref_norms[name], so ref_norms[name] = cur_n / (rms_l / rms_geo)^0.42
        ref_dict = {}
        for name, v in sd.items():
            if v.ndim >= 2:
                cur_n = float(v.float().norm().item())
                rms_l = float(v.float().pow(2).mean().sqrt().item())
                scale = (rms_l / rms_geo) ** 0.42
                ref_dict[name] = cur_n / scale
        rf = OUT / f"ref_free_{k}.json"
        rf.write_text(json.dumps(ref_dict), encoding="utf-8")
        val = run_sft(f"SelfCal-{k}", p, pred_lr, lw_ref=rf)
        results["selfcal_runs"][k] = {"pred_lr": pred_lr, "val": val}

    # 3. Complete 5-LR grid on WD0.1_24415 (8 TPP) to verify cross-stage lr* shift at 100M
    for lr in [3e-5, 5.5e-5, 1e-4, 1.7e-4, 3e-4]:
        results["ckpt24415_grid"][str(lr)] = run_sft(f"Grid-WD0.1-24415-lr{lr:g}", ckpts["WD0.1_24415"], lr)

    (ROOT / "study3_selfcal_100m.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print("SELFCAL_100M_DONE", flush=True)
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
