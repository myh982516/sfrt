"""Fill preregistration.json pending_g1 with G1 calibration results, freeze, and hash."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
G1 = ROOT / "runs" / "g1"
STATE_PATH = (G1 / "state.json") if (G1 / "state.json").exists() else (ROOT / "results" / "state.json")
STATE = json.loads(STATE_PATH.read_text(encoding="utf-8"))
PREREG_DIR = (ROOT / "prereg") if (ROOT / "prereg").exists() else ROOT
TOK = ROOT / "data" / "tok"
STATS = json.loads((TOK / "stats.json").read_text(encoding="utf-8"))


def main():
    pre = json.loads((PREREG_DIR / "preregistration.json").read_text(encoding="utf-8"))
    st = STATE
    pg = pre["pending_g1"]
    pg["peak_lr"] = st["eta_peak"]
    pg["min_lr"] = st["eta_peak"] / 10.0
    pg["lr_star"] = st["lr_star"]
    pg["L_star"] = st["L_star"]
    pg["ood_domain"] = "code (codeparrot-clean-valid, python)"
    pg["new_task_dataset"] = "wikitext-103 (train for SFT; validation as eval)"
    pg["retention_dataset"] = "FineWeb shard 000 tail (13-gram decontaminated)"
    pg["memory_probe_set"] = "data/tok/mem_probe.npz (1024 train + 1024 test probes; ctx 128, suf 32)"
    pg["seed_sd_estimate"] = st["seed_sd_e1"]
    pg["n_seeds_required"] = 5
    pg["data_sha256"] = {k: v["sha256"] for k, v in STATS.items() if "tokens" in v}
    pg["anchor_alpha_levels"] = None
    pre["pending_g1_notes"] = {
        "anchor_alpha_levels": "Level-3 exploratory parameter-anchoring arm (2.5 §5.7): not calibrated in G1, not part of confirmatory gate; deferred.",
        "n_seeds_required": "5 (per 2.5 §8: start 5; conditional extension to 8 under blinded seed-SD rule)",
        "seed_sd_estimate": "sample SD (ddof=1) of E1 across 5 seeds of mid-WD, T_norm, lr*: values " + str(st.get("seed_e1_values")),
    }
    pre["g1_calibration"] = {
        "eta_peak": st["eta_peak"],
        "lr_sweep": st["lr_sweep"],
        "E1_mean_by_lr": st["e1_mean_by_lr"],
        "E1_SESOI_denominator": st["e1_sesoi_denominator"],
        "E1_SESOI_2pct": st["e1_sesoi_2pct"],
        "lr_star": st["lr_star"],
        "L_star": st["L_star"],
        "E2_median_tokens_to_target": st["e2_target_median_tokens"],
        "E2_SESOI_20pct_tokens": st["e2_sesoi_20pct"],
        "seed_sd_E1": st["seed_sd_e1"],
        "seed_E1_values": st.get("seed_e1_values"),
        "H1a": json.loads((G1 / "h1a_results.json").read_text(encoding="utf-8")),
        "H1b": json.loads((G1 / "h1b_results.json").read_text(encoding="utf-8")),
    }
    pre["meta"]["status"] = "frozen_after_G1"
    pre["meta"]["frozen_date"] = "2026-12-25"
    (PREREG_DIR / "preregistration.json").write_text(json.dumps(pre, indent=2, ensure_ascii=False), encoding="utf-8")
    sha = hashlib.sha256((PREREG_DIR / "preregistration.json").read_bytes()).hexdigest()
    (G1 / "preregistration.sha256").write_text(sha + "  preregistration.json\n", encoding="utf-8")
    (PREREG_DIR / "preregistration.sha256").write_text(sha + "  preregistration.json\n", encoding="utf-8")
    print("frozen preregistration sha256:", sha)


if __name__ == "__main__":
    main()
