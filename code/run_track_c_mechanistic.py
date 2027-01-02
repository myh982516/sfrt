"""Track C: Mechanistic Representation Geometry Probes across 10M (5 WDs x 5 seeds x 2 stages) + E arm.

Measures (all in fp32 on fixed val.bin 8x512 probe batch, per repo_survey/theory.md Tier 1):
1. Effective rank of final normalized residual stream (exp(entropy(sv / sum(sv))))
2. Effective rank of tied embedding matrix (8192 x 320)
3. SwiGLU dormant neuron fraction (tau = 0.1, normalized mean abs activation <= tau)
4. Feature norm (mean row L2 norm of final residual)
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_lm import LM, Batcher  # noqa: E402

SFRT = Path("<workspace>/sfrt")
G1, G2 = SFRT / "runs" / "g1", SFRT / "runs" / "g2"
TOK = SFRT / "data" / "tok"
WDS = [0.01, 0.03, 0.1, 0.3, 1.0]


def eff_rank(mat: torch.Tensor) -> float:
    # mat: (rows, cols) fp32
    sv = torch.linalg.svdvals(mat.float().cpu())
    sv = sv[sv > 1e-12]
    p = sv / sv.sum()
    ent = -(p * torch.log(p)).sum()
    return float(torch.exp(ent).item())


@torch.no_grad()
def probe_geometry(ck_path: Path, tx: torch.Tensor, tau: float = 0.1) -> dict:
    ck = torch.load(ck_path, map_location="cuda", weights_only=False)
    m = LM().cuda()
    m.load_state_dict(ck["model"])
    m.eval()

    # Hook SwiGLU hidden activations: act = silu(w1(h2)) * w2(h2)
    swiglu_acts = []
    hooks = []
    for blk in m.blocks:
        def make_hook(store):
            def fn(_mod, inp, _out):
                h2 = inp[0].detach().float()
                # input to w3 is already silu(w1(h2)) * w2(h2)!
                store.append(h2)
            return fn
        hooks.append(blk.w3.register_forward_hook(make_hook(swiglu_acts)))

    # Forward manually up to final norm to capture final hidden state
    x = m.emb(tx)
    B, T = tx.shape
    cos, sin = m.cos[:T], m.sin[:T]
    for blk in m.blocks:
        x = blk(x, cos, sin)
    h_final = m.norm(x).detach().float()  # (B, T, D)

    for h in hooks:
        h.remove()

    # 1. Effective rank of final residual (sample up to 2048 tokens) & embedding
    h_flat = h_final.reshape(-1, h_final.shape[-1])
    if h_flat.shape[0] > 2048:
        h_flat = h_flat[:2048]
    er_resid = eff_rank(h_flat)
    er_emb = eff_rank(m.emb.weight.detach().float())
    feat_norm = float(h_flat.norm(dim=-1).mean().item())

    # 2. ReDo dormant SwiGLU fraction (per-layer normalized mean |act| <= tau)
    dormant_per_layer = []
    total_neurons = 0
    total_dormant = 0
    for act in swiglu_acts:
        # act: (B, T, ff)
        score = act.abs().mean(dim=(0, 1))
        score_norm = score / (score.mean() + 1e-9)
        d_cnt = int((score_norm <= tau).sum().item())
        n_cnt = int(score_norm.numel())
        dormant_per_layer.append(d_cnt / n_cnt)
        total_dormant += d_cnt
        total_neurons += n_cnt

    del m, ck
    return {
        "eff_rank_resid": er_resid,
        "eff_rank_emb": er_emb,
        "feature_norm": feat_norm,
        "dormant_frac_overall": total_dormant / max(1, total_neurons),
        "dormant_frac_by_layer": dormant_per_layer,
    }


def ckpt_path(wd: float, s: int, prog: str) -> Path:
    step = 6104 if prog == "T_norm" else 24415
    if s == 0:
        return G1 / f"a_wd{wd:g}_s0" / f"ckpt_{step}.pt"
    if prog == "T_norm" and wd == 0.1:
        return G1 / f"a_wd0.1_s{s}_tnorm" / "ckpt_6104.pt"
    return G2 / f"A-{wd:g}-s{s}" / f"ckpt_{step}.pt"


def main():
    batcher = Batcher(str(TOK / "val.bin"), 512, 8, wrap=True)
    tx, _ = batcher.get(0)
    tx = tx.cuda()

    by_cell = {}
    for prog in ("T_norm", "T_ext"):
        for wd in WDS:
            items = [probe_geometry(ckpt_path(wd, s, prog), tx) for s in range(5)]
            key = f"{prog}_WD{wd:g}"
            by_cell[key] = {
                "eff_rank_resid_mean": float(np.mean([x["eff_rank_resid"] for x in items])),
                "eff_rank_resid_sd": float(np.std([x["eff_rank_resid"] for x in items], ddof=1)),
                "eff_rank_emb_mean": float(np.mean([x["eff_rank_emb"] for x in items])),
                "feature_norm_mean": float(np.mean([x["feature_norm"] for x in items])),
                "dormant_frac_mean": float(np.mean([x["dormant_frac_overall"] for x in items])),
                "dormant_frac_sd": float(np.std([x["dormant_frac_overall"] for x in items], ddof=1)),
                "per_seed": items,
            }
            print(f"{key:14s} | er_resid={by_cell[key]['eff_rank_resid_mean']:.2f} | "
                  f"er_emb={by_cell[key]['eff_rank_emb_mean']:.2f} | "
                  f"feat_norm={by_cell[key]['feature_norm_mean']:.2f} | "
                  f"dormant={100*by_cell[key]['dormant_frac_mean']:.2f}%", flush=True)

    # Also compare E arm vs A-0.1 at T_ext (5 seeds)
    e_items = [probe_geometry(G2 / f"E-s{s}" / "ckpt_24415.pt", tx) for s in range(5)]
    a_items = by_cell["T_ext_WD0.1"]["per_seed"]
    diff_er = [e["eff_rank_resid"] - a["eff_rank_resid"] for e, a in zip(e_items, a_items)]
    diff_dm = [e["dormant_frac_overall"] - a["dormant_frac_overall"] for e, a in zip(e_items, a_items)]
    t_er, p_er = stats.ttest_1samp(diff_er, 0.0)
    t_dm, p_dm = stats.ttest_1samp(diff_dm, 0.0)

    out = {
        "probe": "val.bin 8x512 (4096 tokens), fp32 SVD, ReDo dormant tau=0.1",
        "by_cell": by_cell,
        "E_vs_A01_T_ext": {
            "E_eff_rank_resid_mean": float(np.mean([x["eff_rank_resid"] for x in e_items])),
            "A_eff_rank_resid_mean": float(np.mean([x["eff_rank_resid"] for x in a_items])),
            "diff_er_mean": float(np.mean(diff_er)),
            "diff_er_p": float(p_er),
            "E_dormant_mean": float(np.mean([x["dormant_frac_overall"] for x in e_items])),
            "A_dormant_mean": float(np.mean([x["dormant_frac_overall"] for x in a_items])),
            "diff_dormant_mean": float(np.mean(diff_dm)),
            "diff_dormant_p": float(p_dm),
        },
    }
    (SFRT / "track_c_geometry_10m.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("TRACK_C_DONE", flush=True)
    print("E vs A-0.1:", json.dumps(out["E_vs_A01_T_ext"], indent=2), flush=True)


if __name__ == "__main__":
    main()
