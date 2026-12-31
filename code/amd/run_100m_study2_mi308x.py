"""MI308X 100M Study 2 runner (pre-registered in preregistration_study2.json v1.0).

Place this file and train_lm_rocm_study2.py in /mnt/workspace/, then run:
  python run_100m_study2_mi308x.py 2>&1 | tee study2_100m.log
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/mnt/workspace")
TRAIN = ROOT / "train_lm_rocm_study2.py"
RUNS = ROOT / "runs100"
OUT_S2 = RUNS / "study2_100m"
OUT_S2.mkdir(parents=True, exist_ok=True)

# Auto-detect data paths on MI308X (/mnt/workspace/ or /mnt/workspace/data/tok/)
def find_bin(name: str) -> Path:
    for cand in [ROOT / name, ROOT / "data" / "tok" / name, ROOT / "sfrt" / "data" / "tok" / name]:
        if cand.exists():
            return cand
    raise FileNotFoundError(f"Cannot find {name} under {ROOT}")

PRETRAIN_BIN = find_bin("pretrain.bin")
VAL_BIN = find_bin("val.bin")
SFT_BIN = find_bin("sft.bin")
OOD_BIN = find_bin("ood_code.bin")

WDS = [0.01, 0.1, 1.0]
LRS = [3e-5, 5.5e-5, 1e-4, 1.7e-4, 3e-4]


def is_done(out: Path) -> bool:
    p = out / "train_log.jsonl"
    try:
        return p.exists() and '"event": "done"' in p.read_text(encoding="utf-8")
    except Exception:
        return False


def last_val(out: Path) -> float:
    p = out / "train_log.jsonl"
    v = [json.loads(l)["val_loss"] for l in p.read_text(encoding="utf-8").splitlines() if "val_loss" in l]
    return float(v[-1])


def latest_ckpt(out: Path) -> Path | None:
    if not out.exists():
        return None
    cks = sorted(out.glob("ckpt_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
    return cks[-1] if cks else None


def ckpt_6104(wd: float) -> Path:
    if wd == 0.1:
        return RUNS / "A-0.1-s0" / "ckpt_6104.pt"
    return OUT_S2 / f"A-{wd:g}-s0" / "ckpt_6104.pt"


def run_pretrain_pair():
    print("\n=== STEP 1: Pretrain 100M WD=0.01 and WD=1.0 to step 6104 (2 concurrent) ===", flush=True)
    assert ckpt_6104(0.1).exists(), f"Missing frozen {ckpt_6104(0.1)}"
    procs = []
    for wd in [0.01, 1.0]:
        out = OUT_S2 / f"A-{wd:g}-s0"
        if ckpt_6104(wd).exists() and is_done(out):
            print(f"[skip] A-{wd:g}-s0 already done", flush=True)
            continue
        out.mkdir(parents=True, exist_ok=True)
        argv = [
            sys.executable, str(TRAIN),
            "--data", str(PRETRAIN_BIN), "--val", str(VAL_BIN), "--out", str(out),
            "--wd", str(wd), "--lr", "6e-4", "--lr-min", "6e-5",
            "--warmup-frac", "0.02", "--cos-frac", "0.10", "--lr-norm-steps", "6104",
            "--seed", "0", "--steps", "6104", "--schedule", "wsd",
            "--seq-len", "512", "--vocab", "8192", "--d", "768", "--layers", "10", "--heads", "12", "--ff", "3072",
            "--micro-seqs", "16", "--accum", "4", "--grad-clip", "1.0",
            "--save-at", "6104", "--save-every", "1500",
            "--eval-every", "1000", "--eval-tokens", "20000", "--log-every", "200",
        ]
        ck = latest_ckpt(out)
        if ck is not None:
            argv += ["--resume", str(ck)]
            print(f"[resume] A-{wd:g}-s0 from {ck}", flush=True)
        lf = open(out / "stdout.log", "a", encoding="utf-8")
        p = subprocess.Popen(argv, stdout=lf, stderr=subprocess.STDOUT)
        procs.append((wd, p, lf))
        print(f"[start] A-{wd:g}-s0 pid={p.pid}", flush=True)

    for wd, p, lf in procs:
        code = p.wait()
        lf.close()
        print(f"[done] A-{wd:g}-s0 code={code}", flush=True)
        assert code == 0, f"Pretrain A-{wd:g}-s0 failed with code {code}"


def inspect_anisotropy():
    print("\n=== STEP 2: 100M Anisotropic Layer Contraction (WD=0.01 / WD=1.0) ===", flush=True)
    norms = {}
    sds = {}
    for wd in WDS:
        sd = torch.load(ckpt_6104(wd), map_location="cpu", weights_only=False)["model"]
        sds[wd] = sd
        emb_sq = float((sd["emb.weight"].float() ** 2).sum())
        blk_sq = sum(float((v.float() ** 2).sum()) for k, v in sd.items() if k not in ("emb.weight", "cos", "sin") and v.ndim >= 2)
        norms[wd] = {
            "total_norm": float(np.sqrt(emb_sq + blk_sq)),
            "blocks_norm": float(np.sqrt(blk_sq)),
            "emb_norm": float(np.sqrt(emb_sq)),
            "per_tensor": {k: float(v.float().norm().item()) for k, v in sd.items() if k not in ("cos", "sin") and v.ndim >= 2},
        }
        print(f"  WD={wd:<4g} | total={norms[wd]['total_norm']:.2f} | blocks={norms[wd]['blocks_norm']:.2f} | emb={norms[wd]['emb_norm']:.2f}", flush=True)

    groups = {"emb": [], "qkv": [], "proj": [], "w1": [], "w2": [], "w3": [], "rmsnorm_gamma": []}
    for k, v0 in sds[0.01].items():
        if k in ("cos", "sin"):
            continue
        r = float(v0.float().norm().item()) / float(sds[1.0][k].float().norm().item())
        if k == "emb.weight": groups["emb"].append(r)
        elif ".qkv." in k: groups["qkv"].append(r)
        elif ".proj." in k: groups["proj"].append(r)
        elif ".w1." in k: groups["w1"].append(r)
        elif ".w2." in k: groups["w2"].append(r)
        elif ".w3." in k: groups["w3"].append(r)
        elif v0.ndim == 1: groups["rmsnorm_gamma"].append(r)
    aniso = {g: {"mean": float(np.mean(v)), "min": float(np.min(v)), "max": float(np.max(v))} for g, v in groups.items()}
    for g, st in aniso.items():
        print(f"  anisotropy {g:14s}: {st['mean']:.3f}x (min={st['min']:.3f}x, max={st['max']:.3f}x)", flush=True)
    return norms, aniso


def run_sft_serial(rid: str, ck: Path, lr: float, lw_ref: Path | None = None) -> float:
    out = OUT_S2 / rid
    if is_done(out):
        v = last_val(out)
        print(f"[skip] {rid} val={v:.6f}", flush=True)
        return v
    out.mkdir(parents=True, exist_ok=True)
    for fn in ("train_log.jsonl", "stdout.log"):
        if (out / fn).exists():
            (out / fn).unlink()
    argv = [
        sys.executable, str(TRAIN),
        "--data", str(SFT_BIN), "--val", str(OOD_BIN), "--out", str(out),
        "--wd", "0.01", "--lr", f"{lr:.8g}", "--steps", "611", "--schedule", "sft",
        "--seq-len", "512", "--vocab", "8192", "--d", "768", "--layers", "10", "--heads", "12", "--ff", "3072",
        "--micro-seqs", "16", "--accum", "4", "--grad-clip", "1.0",
        "--save-at", "", "--eval-every", "611", "--eval-tokens", "331486",
        "--log-every", "200", "--init-from", str(ck), "--wrap", "--seed", "0",
    ]
    if lw_ref is not None:
        argv += ["--layerwise-norm-ref", str(lw_ref)]
    t0 = time.time()
    lf = open(out / "stdout.log", "w", encoding="utf-8")
    code = subprocess.call(argv, stdout=lf, stderr=subprocess.STDOUT)
    lf.close()
    assert code == 0, f"SFT {rid} failed with code {code}"
    v = last_val(out)
    print(f"[done] {rid} lr={lr:.6g} val={v:.6f} ({time.time()-t0:.0f}s)", flush=True)
    return v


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


def main():
    run_pretrain_pair()
    norms, aniso = inspect_anisotropy()

    print("\n=== STEP 3: 100M 3 WD x 5 LR Grid (serial, 15 runs) ===", flush=True)
    grid = {str(wd): {} for wd in WDS}
    lr_star = {}
    for wd in WDS:
        ck = ckpt_6104(wd)
        for lr in LRS:
            grid[str(wd)][str(lr)] = run_sft_serial(f"SFT-WD{wd:g}-lr{lr:g}", ck, lr)
        lr_star[str(wd)] = quad_lr_star([(lr, grid[str(wd)][str(lr)]) for lr in LRS])
        print(f"  => WD={wd:g} fitted lr* = {lr_star[str(wd)]:.6g}", flush=True)

    print("\n=== STEP 4: Zero-tuning Per-layer & Global Norm-Scaled SFT (calibrated on WD=0.1 only) ===", flush=True)
    ref_lr = lr_star["0.1"]
    ref_norms_file = OUT_S2 / "ref_norms_wd0.1.json"
    ref_norms_file.write_text(json.dumps(norms[0.1]["per_tensor"], indent=2), encoding="utf-8")

    eval_methods = {}
    for wd in [0.01, 1.0]:
        ck = ckpt_6104(wd)
        oracle = min(grid[str(wd)].values())
        fixed_ref_lr_val = run_sft_serial(f"SFT-WD{wd:g}-fixedRefLR", ck, ref_lr)
        glob_lr = ref_lr * (norms[wd]["total_norm"] / norms[0.1]["total_norm"])
        glob_val = run_sft_serial(f"SFT-WD{wd:g}-globalNormScaled", ck, glob_lr)
        lw_val = run_sft_serial(f"SFT-WD{wd:g}-layerwiseNormScaled", ck, ref_lr, lw_ref=ref_norms_file)
        eval_methods[str(wd)] = {
            "oracle_5pt": oracle,
            "fixed_ref_lr": {"lr": ref_lr, "val": fixed_ref_lr_val, "regret": fixed_ref_lr_val - oracle},
            "global_norm_scaled": {"lr": glob_lr, "val": glob_val, "regret": glob_val - oracle},
            "layerwise_norm_scaled": {"base_lr": ref_lr, "val": lw_val, "regret": lw_val - oracle},
        }

    reg_fixed = float(np.mean([eval_methods[w]["fixed_ref_lr"]["regret"] for w in ("0.01", "1.0")]))
    reg_glob = float(np.mean([eval_methods[w]["global_norm_scaled"]["regret"] for w in ("0.01", "1.0")]))
    reg_lw = float(np.mean([eval_methods[w]["layerwise_norm_scaled"]["regret"] for w in ("0.01", "1.0")]))

    lx = np.log10([norms[wd]["total_norm"] for wd in WDS])
    ly = np.log10([lr_star[str(wd)] for wd in WDS])
    slope, intercept = np.polyfit(lx, ly, 1)

    res = {
        "prereg_sha256": "3d3ab14e5d3f4386d3ca38e30c5b66549a35e4d7f795c3e65613ed70b605a181",
        "norms": {str(wd): {k: v for k, v in norms[wd].items() if k != "per_tensor"} for wd in WDS},
        "anisotropy_001_over_100": aniso,
        "grid_losses": grid,
        "fitted_lr_star": lr_star,
        "h1_monotonic": bool(lr_star["0.01"] > lr_star["0.1"] > lr_star["1.0"]),
        "h1_loglog_slope": float(slope),
        "heldout_methods": eval_methods,
        "mean_regret_fixed_ref_lr": reg_fixed,
        "mean_regret_global_norm": reg_glob,
        "mean_regret_layerwise_norm": reg_lw,
        "h2_layerwise_reduction_pct": float(100.0 * (1.0 - reg_lw / reg_fixed)) if reg_fixed > 0 else 0.0,
        "global_reduction_pct": float(100.0 * (1.0 - reg_glob / reg_fixed)) if reg_fixed > 0 else 0.0,
        "h3_proj_gt_qkv": bool(aniso["proj"]["mean"] > aniso["qkv"]["mean"] and aniso["rmsnorm_gamma"]["mean"] < 1.0),
    }
    out_json = ROOT / "study2_100m_results.json"
    out_json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print("\n================ STUDY 2 100M FINAL SUMMARY ================", flush=True)
    print(json.dumps(res, indent=2), flush=True)
    print("STUDY2_100M_ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
