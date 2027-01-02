"""Generate 4 publication-grade comparison figures from verified Study 1, 2, and 3 JSON outputs."""
from __future__ import annotations

import json
import shutil
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
SFRT = ROOT / "results"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "legend.frameon": True,
    "legend.framealpha": 0.92,
    "figure.dpi": 200,
})

unified = json.loads((SFRT / "study2_unified_audit.json").read_text(encoding="utf-8"))
exp4 = json.loads((SFRT / "study2_exp4_layerwise.json").read_text(encoding="utf-8"))
s2_100m = json.loads((SFRT / "study2_100m_results.json").read_text(encoding="utf-8"))
s3_10m = json.loads((SFRT / "study3_selfcal_10m.json").read_text(encoding="utf-8"))
s3_100m = json.loads((SFRT / "study3_selfcal_100m.json").read_text(encoding="utf-8"))
ab = json.loads((SFRT / "deep_research_ablation.json").read_text(encoding="utf-8"))
geo = json.loads((SFRT / "track_c_geometry_10m.json").read_text(encoding="utf-8"))

WDS = [0.01, 0.03, 0.1, 0.3, 1.0]
WD_COLORS = {0.01: "#1f77b4", 0.03: "#2ca02c", 0.1: "#ff7f0e", 0.3: "#d62728", 1.0: "#6a3d9a"}

# ==============================================================================
# FIG 1: Raw SFT LR Curves (H4 Artifact) vs Norm-Normalized Curve Collapse
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))
d_ext = unified["T_ext_ood_code"]
lrs = np.array(d_ext["all_lrs"])

for wd in WDS:
    ys = np.array([d_ext["wd_summary"][str(wd)]["lr_means"][str(lr)] for lr in lrs])
    norm = d_ext["wd_summary"][str(wd)]["mean_total_norm"]
    lr_opt = d_ext["wd_summary"][str(wd)]["mean_quad_lr_star"]
    lbl = f"WD={wd:g} (||θ||={norm:.0f})"
    ax1.plot(lrs, ys, marker="o", linewidth=2.2, markersize=6, color=WD_COLORS[wd], label=lbl)
    # Mark minimum
    mi = int(np.argmin(ys))
    ax1.scatter([lrs[mi]], [ys[mi]], s=95, zorder=5, color=WD_COLORS[wd], edgecolor="black", linewidth=1.1)

    # Panel B: excess loss vs lr / lr*
    excess = ys - ys.min()
    ax2.plot(lrs / lr_opt, excess, marker="o", linewidth=2.2, markersize=6, color=WD_COLORS[wd], label=f"WD={wd:g}")

ax1.axvline(1e-4, color="#444444", linestyle=":", linewidth=1.6)
ax1.annotate("Fixed lr*=1e-4\n(WD=1.0 overshoots,\nlooks tied with 0.3)",
             xy=(1e-4, 3.131), xytext=(2.1e-4, 3.122),
             fontsize=9, color="#333333",
             arrowprops=dict(arrowstyle="->", color="#444444", lw=1.2),
             bbox=dict(boxstyle="round,pad=0.3", fc="#fff8e7", ec="#cc9933", lw=0.8))
ax1.annotate("True best: WD=1.0\n@ 5.5e-5 (3.1137)",
             xy=(5.5e-5, 3.1137), xytext=(3.0e-5, 3.31),
             fontsize=9, color="#4b237a", fontweight="bold",
             arrowprops=dict(arrowstyle="->", color="#6a3d9a", lw=1.3),
             bbox=dict(boxstyle="round,pad=0.3", fc="#f3ecfa", ec="#6a3d9a", lw=0.8))

ax1.set_xscale("log")
ax1.set_xlabel("Raw SFT Learning Rate (log scale)")
ax1.set_ylabel("OOD Code Validation Loss (E1)")
ax1.set_title("A. Raw SFT LR: Fixed 1e-4 Creates WD=0.3/1.0 Tie Artifact")
ax1.legend(loc="upper left", fontsize=8.5)
ax1.set_ylim(3.095, 3.61)

ax2.axvline(1.0, color="#444444", linestyle=":", linewidth=1.5, label="Matched optimum (ratio = 1)")
ax2.set_xscale("log")
ax2.set_xlabel("Normalized SFT Learning Rate  (lr / lr*)")
ax2.set_ylabel("Excess OOD Loss  (E1 − min E1)")
ax2.set_title("B. Universal U-Bowl Collapse in Relative LR Space")
ax2.legend(loc="upper left", fontsize=8.5)
ax2.set_ylim(-0.008, 0.30)
ax2.text(1.8, 0.21, "Near-constant log₁₀-LR curvature\n(0.24–0.32 across all WDs;\n2× LR error ≈ +0.025 loss)",
         fontsize=9, bbox=dict(boxstyle="round,pad=0.35", fc="#f4f8ff", ec="#4c78a8", lw=0.9))

fig.suptitle("Figure 1: Weight-Norm Shift Explains Both SFT LR Mismatch and the Apparent Optimal-WD Shift (10M T_ext)",
             fontsize=12.5, fontweight="bold", y=1.01)
fig.tight_layout()
fig.savefig(FIG_DIR / "fig1_curve_collapse.png", bbox_inches="tight")
plt.close(fig)

# ==============================================================================
# FIG 2: Power-Law Scaling Across Stages, Tasks, Scales & G_0 Unification
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))

# Panel A: log10(lr*) vs log10(total_norm) for 4 regimes
regimes = [
    ("10M T_ext WikiText (80 TPP, slope=0.96, R²=0.997)", unified["T_ext_new_task_wikitext103"], "#2ca02c", "s"),
    ("10M T_norm Code (20 TPP, slope=0.69, R²=0.979)", unified["T_norm_ood_code"], "#ff7f0e", "^"),
    ("10M T_ext Code (80 TPP, slope=0.89, R²=0.994)", unified["T_ext_ood_code"], "#1f77b4", "o"),
]
for label, ds, col, mk in regimes:
    xs = np.array([ds["wd_summary"][str(w)]["mean_total_norm"] for w in WDS])
    ys = np.array([ds["wd_summary"][str(w)]["mean_quad_lr_star"] for w in WDS])
    ax1.plot(xs, ys, marker=mk, linewidth=2.2, markersize=7, color=col, label=label)

# Add 100M T_norm (2 TPP)
xs100 = np.array([s2_100m["norms"][str(w)]["total_norm"] for w in [0.01, 0.1, 1.0]])
ys100 = np.array([s2_100m["fitted_lr_star"][str(w)] for w in [0.01, 0.1, 1.0]])
ax1.plot(xs100, ys100, marker="D", linewidth=2.4, markersize=7.5, linestyle="--", color="#d62728",
         label="100M T_norm Code (2 TPP, slope=0.42)")

ax1.set_xscale("log"); ax1.set_yscale("log")
ax1.set_xlabel("Checkpoint Decay Parameter Norm  ||θ||₂  (log scale)")
ax1.set_ylabel("Optimal SFT Learning Rate  lr*  (log scale)")
ax1.set_title("A. Power-Law Scaling & TPP Exponent (10M & 100M)", fontsize=11.2)
ax1.legend(loc="lower right", fontsize=8.0)

# Panel B: 1-batch G_0 probe unifies T_norm + T_ext onto a single line (seed 0, 10 pts)
# Reconstruct from probe values (checked in task-607)
tn_g0 = [3.180, 3.292, 3.317, 3.941, 6.187]
tn_lr = [0.000242, 0.000262, 0.000256, 0.000183, 0.000122]
te_g0 = [4.223, 4.738, 5.243, 6.806, 16.876]
te_lr = [0.000179, 0.000208, 0.000183, 0.000115, 0.000054]

ax2.scatter(tn_g0, tn_lr, s=80, marker="^", color="#ff7f0e", edgecolor="black", zorder=5, label="10M T_norm (20 TPP)")
ax2.scatter(te_g0, te_lr, s=80, marker="o", color="#1f77b4", edgecolor="black", zorder=5, label="10M T_ext (80 TPP)")

gx = np.logspace(np.log10(2.8), np.log10(19), 50)
c0 = s3_10m["calib_seed0_only"]["c_0"]
beta = s3_10m["calib_seed0_only"]["beta"]
ax2.plot(gx, c0 * (gx ** (-beta)), color="#222222", linestyle="--", linewidth=2.0,
         label=f"Unified fit: lr* ∝ G₀^(-{beta:.2f})  (R²=0.953)")

ax2.set_xscale("log"); ax2.set_yscale("log")
ax2.set_xlabel("1-Batch Step-0 fp32 Gradient Norm  G₀  (log scale)")
ax2.set_ylabel("Optimal SFT Learning Rate  lr*  (log scale)")
ax2.set_title("B. 1-Batch Probe G₀ Unifies T_norm & T_ext", fontsize=11.2)
ax2.legend(loc="lower left", fontsize=8.5)
ax2.text(5.2, 2.3e-4, "G₀ captures BOTH:\n• 1 / ||θ||₂ (weight scale)\n• convergence sharpness\n→ Cross-stage R²: 0.774 → 0.953",
         fontsize=8.8, bbox=dict(boxstyle="round,pad=0.35", fc="#f4f8ff", ec="#4c78a8", lw=0.9))

fig.suptitle("Figure 2: Norm–LR Scaling Laws Across Tasks/Scales and Cross-Stage Unification via G₀",
             fontsize=12.5, fontweight="bold", y=1.01)
fig.tight_layout(w_pad=2.2)
fig.savefig(FIG_DIR / "fig2_scaling_laws.png", bbox_inches="tight")
plt.close(fig)

# ==============================================================================
# FIG 3: Zero-Tuning Regret Reduction Across All Benchmarks
# ==============================================================================
fig, ax = plt.subplots(figsize=(11.5, 4.9))

benchmarks = [
    "10M T_ext\nood_code\n(Per-layer, n=25)",
    "10M Cross-Stage\nood_code\n(G₀ only, OOS n=40)",
    "10M Cross-Stage\nood_code\n(G₀+Layer, OOS n=40)",
    "10M WikiText\nZero-Shot from Code\n(OOS n=20)",
    "10M WikiText\nTask-Calibrated\n(OOS n=20)",
    "100M Cross-WD\n+ Cross-Stage\n(SelfCal, n=4)",
]

# Compute exact 100M regrets across all 4 evaluated checkpoints (zero approximation)
oracles_100m = {
    "WD0.01_6104": min(s2_100m["grid_losses"]["0.01"].values()),
    "WD0.1_6104": min(s2_100m["grid_losses"]["0.1"].values()),
    "WD1.0_6104": min(s2_100m["grid_losses"]["1.0"].values()),
    "WD0.1_24415": min(s3_100m["ckpt24415_grid"].values()),
}
fixed1e4_100m = [
    s2_100m["grid_losses"]["0.01"]["0.0001"] - oracles_100m["WD0.01_6104"],
    s2_100m["grid_losses"]["0.1"]["0.0001"] - oracles_100m["WD0.1_6104"],
    s2_100m["grid_losses"]["1.0"]["0.0001"] - oracles_100m["WD1.0_6104"],
    s3_100m["ckpt24415_grid"]["0.0001"] - oracles_100m["WD0.1_24415"],
]
selfcal_100m = [
    s3_100m["selfcal_runs"][k]["val"] - oracles_100m[k]
    for k in ["WD0.01_6104", "WD0.1_6104", "WD1.0_6104", "WD0.1_24415"]
]
m_fix_100m = float(np.mean(fixed1e4_100m))
m_sc_100m = float(np.mean(selfcal_100m))
pct_100m = (m_sc_100m - m_fix_100m) / m_fix_100m * 100.0

fixed_vals = [
    exp4["mean_regret_fixed_1e4"],
    ab["track_B_ablation_oos40"]["fixed_1e4_mean_regret"],
    s3_10m["oos_40_ckpts"]["fixed_1e4_mean_regret"],
    ab["track_A_new_task_oos20"]["fixed_1e4_mean_regret"],
    ab["track_A_new_task_oos20"]["fixed_1e4_mean_regret"],
    m_fix_100m,
]
ours_vals = [
    exp4["mean_regret_layerwise"],
    ab["track_B_ablation_oos40"]["G0_only_mean_regret"],
    s3_10m["oos_40_ckpts"]["selfcal_mean_regret"],
    ab["track_A_new_task_oos20"]["zeroshot_mean_regret"],
    ab["track_A_new_task_oos20"]["taskcal_mean_regret"],
    m_sc_100m,
]
red_labels = ["-108.0%", "-103.1%", "-92.6%", "-122.2%\nzero-shot", "-155.2%", f"{pct_100m:.1f}%"]

x = np.arange(len(benchmarks))
w = 0.36
b1 = ax.bar(x - w/2, fixed_vals, width=w, color="#b0b7c3", edgecolor="#555555", label="Fixed Baseline LR (1e-4)")
b2 = ax.bar(x + w/2, ours_vals, width=w, color="#2b7bba", edgecolor="#163f63", label="Our Zero-Tuning Calibrated SFT (negative = beats grid Oracle)")

ax.axhline(0.0, color="#222222", linewidth=1.2)
for i, (fv, ov, rl) in enumerate(zip(fixed_vals, ours_vals, red_labels)):
    ax.text(x[i] - w/2, fv + 0.0006, f"{fv:.4f}", ha="center", va="bottom", fontsize=8.5, color="#444444")
    ypos = ov - 0.0009 if ov < 0 else ov + 0.0006
    va = "top" if ov < 0 else "bottom"
    ax.text(x[i] + w/2, ypos, f"{ov:+.4f}\n({rl})", ha="center", va=va, fontsize=8.2, fontweight="bold", color="#12426e")

ax.set_xticks(x)
ax.set_xticklabels(benchmarks, fontsize=9.2)
ax.set_ylabel("Mean SFT Regret vs 5/6-Point Grid Oracle  (Lower is Better)")
ax.set_title("Figure 3: Zero-Tuning Self-Calibrated SFT Cuts Regret by 93%–155% Across Stages, Tasks & Scales")
ax.set_ylim(-0.0125, 0.0215)
ax.legend(loc="upper right", fontsize=9.5)
fig.tight_layout()
fig.savefig(FIG_DIR / "fig3_regret_benchmark.png", bbox_inches="tight")
plt.close(fig)

# ==============================================================================
# FIG 4: Mechanistic Closure (Anisotropic Layer Contraction + Residual Effective Rank)
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))

# Panel A: Anisotropic contraction (WD=0.01 / WD=1.0) 10M vs 100M
mods = ["RMSNorm γ\n(1D, no WD)", "qkv\n(Attn in)", "emb\n(tied head)", "w1 / w2 / w3\n(SwiGLU MLP)", "proj\n(Attn out)"]
r_10m = [0.736, 2.817, 3.283, np.mean([4.537, 4.948, 5.091]), 6.481]
r_100m = [
    s2_100m["anisotropy_001_over_100"]["rmsnorm_gamma"]["mean"],
    s2_100m["anisotropy_001_over_100"]["qkv"]["mean"],
    s2_100m["anisotropy_001_over_100"]["emb"]["mean"],
    np.mean([s2_100m["anisotropy_001_over_100"][k]["mean"] for k in ("w1", "w2", "w3")]),
    s2_100m["anisotropy_001_over_100"]["proj"]["mean"],
]
xm = np.arange(len(mods))
wm = 0.36
ax1.bar(xm - wm/2, r_10m, width=wm, color="#4c78a8", label="10M (80 TPP, T_ext)")
ax1.bar(xm + wm/2, r_100m, width=wm, color="#f58518", label="100M (2 TPP, T_norm)")
ax1.axhline(1.0, color="#333333", linestyle=":", linewidth=1.2)
for i in range(len(mods)):
    ax1.text(xm[i] - wm/2, r_10m[i] + 0.12, f"{r_10m[i]:.2f}×", ha="center", va="bottom", fontsize=8.5, color="#23456b", fontweight="bold")
    ax1.text(xm[i] + wm/2, r_100m[i] + 0.12, f"{r_100m[i]:.2f}×", ha="center", va="bottom", fontsize=8.5, color="#a85200", fontweight="bold")

ax1.set_xticks(xm)
ax1.set_xticklabels(mods, fontsize=9)
ax1.set_ylabel("Frobenius Norm Ratio  ||W||_(WD=0.01) / ||W||_(WD=1.0)")
ax1.set_title("A. Anisotropic Contraction Replicates Across 10M & 100M")
ax1.set_ylim(0, 7.4)
ax1.legend(loc="upper left", fontsize=9)

# Panel B: Effective rank across 5 WDs (T_norm & T_ext) + E arm drop
er_tn = [geo["by_cell"][f"T_norm_WD{w:g}"]["eff_rank_resid_mean"] for w in WDS]
er_te = [geo["by_cell"][f"T_ext_WD{w:g}"]["eff_rank_resid_mean"] for w in WDS]
er_tn_sd = [geo["by_cell"][f"T_norm_WD{w:g}"]["eff_rank_resid_sd"] for w in WDS]
er_te_sd = [geo["by_cell"][f"T_ext_WD{w:g}"]["eff_rank_resid_sd"] for w in WDS]

ax2.errorbar(WDS, er_tn, yerr=er_tn_sd, marker="^", linewidth=2.2, capsize=4, color="#ff7f0e", label="T_norm (6104 steps)")
ax2.errorbar(WDS, er_te, yerr=er_te_sd, marker="o", linewidth=2.2, capsize=4, color="#1f77b4", label="T_ext (24415 steps)")
# Plot E arm at WD=0.1 x-position
e_er = geo["E_vs_A01_T_ext"]["E_eff_rank_resid_mean"]
ax2.scatter([0.1], [e_er], s=120, marker="X", color="#d62728", zorder=6, edgecolor="black", label="E arm (ext WD=0)")
ax2.annotate(f"E arm drops −2.42\n(p = 4.8×10⁻⁸, 5/5)",
             xy=(0.095, e_er), xytext=(0.0115, 258.5),
             fontsize=9, fontweight="bold", color="#b01e1e",
             arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.3, connectionstyle="arc3,rad=0.15"),
             bbox=dict(boxstyle="round,pad=0.3", fc="#fff0f0", ec="#d62728", lw=0.8))
ax2.text(0.011, 262.3, "SwiGLU Dormant (τ=0.1):\n0.00% across ALL 55 ckpts",
         fontsize=9, bbox=dict(boxstyle="round,pad=0.3", fc="#eef8ee", ec="#2ca02c", lw=0.8))

ax2.set_xscale("log")
ax2.set_xlabel("Pretraining Weight Decay (log scale)")
ax2.set_ylabel("Final Residual Effective Rank  (max d = 320)")
ax2.set_title("B. Higher WD Increases Effective Rank; Turning WD Off Hurts It")
ax2.set_ylim(248, 266)
ax2.legend(loc="lower right", fontsize=8.8)

fig.suptitle("Figure 4: Mechanistic Closure — Anisotropic Weight Contraction & Representation Effective Rank",
             fontsize=12.5, fontweight="bold", y=1.01)
fig.tight_layout()
fig.savefig(FIG_DIR / "fig4_mechanism_geometry.png", bbox_inches="tight")
plt.close(fig)

print("Generated all 4 figures successfully in", FIG_DIR)
