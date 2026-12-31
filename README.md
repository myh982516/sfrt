# SFRT — a pre-registered 10M boundary study of weight-decay schedules and plasticity

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25720423.svg)](https://doi.org/10.5281/zenodo.25720423)

**Version**: v1.2.0 · 2027-01-01 · **Study 1 complete** (10M + 100M H7 refuted) + **Study 2 complete** (10M norm–LR scaling & 100M pre-registered validation) + **Study 3** (reference-free, cross-stage self-calibrated per-layer SFT: `code/self_cal_sft.py`).

This package is a **pre-registered negative/boundary study** of how weight decay (WD) interacts with training
progress and post-training (SFT) WD. Model: 10M params, FineWeb 0.8B tokens (80 tok/param), 5 seeds. The
pre-registered primary hypothesis (H7: E vs A-0.1, extension-phase WD=0 vs WD=0.1, OOD loss after SFT) was
**not supported and pointed in the opposite direction**: Δ = +0.009376 (5/5 seeds same sign, E worse),
one-sided exact sign-flip p=1.00 in the pre-registered direction (two-sided 0.0625; paired t(4)=9.98,
two-sided p≈5.7e-4), 95% CI (t) [+0.00677,+0.01198], effect 0.29% ≪ SESOI 2% (0.0642).
H2–H6 (replication family) showed no robust support. The only robust signal is that OOD loss decreases with
WD at T_norm (boundary optimum at WD=1.0) and that the extension benefit is largest at WD=0.3 / smallest at
WD=1.0 — consistent with prior literature ("higher WD better; optimum may shift"), i.e. replication, not a new law.

## Summary of Results (v1.1.0)
- **Study 1 (10M + 100M H7)**: Both the 10M primary study (`Δ=+0.0094`, 5/5 seeds worse, `p=1.00`, 0.29% ≪ 2% SESOI) and the 100M 5-seed fixed-token bridge (`Δ=+0.0080`, 5/5 seeds worse, `p=1.00`, 0.29% ≪ 2% SESOI) **refute** the pre-registered H7 prediction.
- **Study 2 (Weight-Norm–SFT LR Scaling & Per-Layer Adaptive SFT)**:
  - **10M (post-hoc exploratory, 483 SFT runs)**: Optimal SFT LR scales strongly with checkpoint weight norm (`R²=0.935–0.995` across `ood_code` & `WikiText-103`, `T_norm` & `T_ext`), cutting LOSO regret by **80%–93%**. Per-layer norm-scaled SFT cuts mean regret by **108.0%** (`-0.00085` vs 6-point discrete oracle, `p=4.2e-7`).
  - **100M pre-registered cross-scale validation (`prereg/preregistration_study2.json`, 2 TPP)**: **S2-H1 passed** (`lr*` strictly monotonic `1.68e-4 > 1.61e-4 > 1.08e-4`, log-log slope `0.417`), **S2-H3 passed** (anisotropic contraction `proj 3.30× > qkv 2.65×`, `RMSNorm γ` expands `0.862×`), while **S2-H2 failed** because linear exponent `1.0` over-scales at 2 TPP where the actual exponent is `0.417`.
- **Study 3 (Reference-Free Self-Calibrated Per-Layer SFT, `code/self_cal_sft.py`)**: Uses a single 1-batch fp32 gradient-norm probe (`G_0`) and per-layer dimensionless `rms(W_l) / rms_geo(W)` with **zero external reference checkpoints**. Across 40 out-of-sample 10M checkpoints (`T_norm` + `T_ext`), mean regret drops by **92.65%** (`p=1.08e-8`); across 100M (`WD=0.01/0.1/1.0` & `2→8 TPP`), mean regret is **`-0.000035`** (matching/beating the 5-point grid oracle). See `docs/STUDY3_SELFCAL_REPORT_2027-01-01.md`.

### Drop-in Usage (`code/self_cal_sft.py`)
```python
from code.self_cal_sft import build_self_calibrated_adamw
opt, base_lr, probe_stats = build_self_calibrated_adamw(model, sample_tx, sample_ty, alpha=0.80, wd=0.01)
# In training loop: for g in opt.param_groups: g["lr"] = current_sched_lr * g.get("lr_scale", 1.0)
```

## Layout
- `docs/` — reports (`CONCLUSIONS_FINAL_2026-12-31.md`, `FINAL_REPORT.md` v1.0.2, `H7_100M_RESULT_2026-12-30.md`, `E1C_RESCALE_RESULT_2026-12-31.md`, `STUDY2_FINAL_REPORT_2026-12-31.md`, `PREREG_100M_ADDENDUM_2026-12-29.md`, …)
- `prereg/` — `preregistration.json` (10M 2.6.1, unchanged), `preregistration_100m.json` (100M v1.1), `preregistration_study2.json` (Study 2 100M v1.0, sha256 `3d3ab14e…`)
- `code/` — training/eval/analysis scripts + Study 2 sweeps & `train_lm_layerwise.py`
- `code/amd/` — ROCm/bf16 MI300X/MI308X variants (`train_lm_rocm.py`, `train_lm_rocm_study2.py`, `run_100m_study2_mi308x.py`)
- `configs/` — `pilot_10m.yaml`
- `results/` — frozen Study 1 & Study 2 JSONs/CSVs (`h7_primary.json`, `h7_100m.json`, `study2_results.json`, `study2_unified_audit.json`, `study2_100m_results.json`, …)
- `audit/` — SFRT 1.0 Final Independent Audit report + recomputation scripts/JSONs
- `requirements.txt` — Python dependencies for training, evaluation, and analysis scripts
- `SHA256SUMS` — hashes of all files in this package

## Reproduce (outline)
Data: FineWeb `sample/10BT` via hf-mirror; tokenizer BPE-8192; 13-gram decontamination; see `docs/data_spec.md`,
`code/download_data.ps1`, `code/tokenize_data.py`, `code/decontam.py` (SHA in `results/state.json`/docs).
Training: `code/train_lm.py` (10M config; 5 seeds; WSD warmup 2%, peak 6e-4, min 6e-5, T_norm=6104,
T_ext=24415 steps, batch 32768 tokens/step; micro 64×512; fp16 AMP). Evaluation: `eval_lm.py`, SFT grid
(611 steps, post_wd=0.01, lr grid {1e-4,3e-4,1e-3}). Analysis: `g6_analysis.py`, `analyze_h7.py`,
`survival_analysis.py`. Audit: `audit/`.

Frozen artifacts (checkpoints 111 files ≈10.85 GB, tokenized data ≈1.7 GB) are **not in this package** —
available from the authors / Zenodo deposit (see `ZENODO_METADATA.md`).

## Get a DOI / cite
See `CITATION.cff`. Zenodo Concept DOI (always resolves to latest): `10.5281/zenodo.25720423` (<https://doi.org/10.5281/zenodo.25720423>); v1.0.4 DOI: `10.5281/zenodo.25788226` (<https://doi.org/10.5281/zenodo.25788226>).
Code license: MIT (`LICENSE`). Docs: CC-BY-4.0 (`LICENSE_DOCS`). Data: original sources' licenses; this package
does not redistribute raw datasets.

## Notes
- Pre-registration 2.6.1 was not modified after G1/G2; all post-hoc corrections are in `docs/AUDIT_RESPONSE_v1.0.1.md`
  and in v1.0.2 sections of the reports.
- **Gradient-accumulation disclosure** (also in `docs/SCALE_DESIGN_100M.md` §7): in the archived `code/train_lm.py` and `code/amd/train_lm_rocm.py`, microbatch
  losses are summed over `--accum` microbatches before `clip_grad_norm_(..., 1.0)` rather than divided by `--accum`.
  While AdamW is largely scale-invariant up to `eps`, this scales the effective mean-gradient clipping threshold to
  `grad_clip / accum` (e.g., `0.5` for `accum=2`, `0.25` for `accum=4`). The archived loop is left unmodified to stay
  faithful to the frozen 10M/100M runs.
- The 100M Study 1 bridge (5/5 seeds) and Study 2 cross-scale validation are both complete (`docs/CONCLUSIONS_FINAL_2026-12-31.md`).
- Absolute local paths were sanitized to `<workspace>`/`<home>`; personal credentials/cookies are not included.

## Contact
`myh982516` (GitHub) · Issues: <https://github.com/myh982516/sfrt/issues> · Affiliation: Independent researcher
