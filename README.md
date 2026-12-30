# SFRT — a pre-registered 10M boundary study of weight-decay schedules and plasticity

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25720423.svg)](https://doi.org/10.5281/zenodo.25720423)

**Version**: v1.0.4 (content: v1.0.2 audit-revised) · 2026-12-30 · 10M study complete; 100M bridge in progress (no confirmatory results claimed here).

This package is a **pre-registered negative/boundary study** of how weight decay (WD) interacts with training
progress and post-training (SFT) WD. Model: 10M params, FineWeb 0.8B tokens (80 tok/param), 5 seeds. The
pre-registered primary hypothesis (H7: E vs A-0.1, extension-phase WD=0 vs WD=0.1, OOD loss after SFT) was
**not supported and pointed in the opposite direction**: Δ = +0.009376 (5/5 seeds same sign, E worse),
one-sided exact sign-flip p=1.00 in the pre-registered direction (two-sided 0.0625; paired t(4)=9.98,
two-sided p≈5.7e-4), 95% CI (t) [+0.00677,+0.01198], effect 0.29% ≪ SESOI 2% (0.0642).
H2–H6 (replication family) showed no robust support. The only robust signal is that OOD loss decreases with
WD at T_norm (boundary optimum at WD=1.0) and that the extension benefit is largest at WD=0.3 / smallest at
WD=1.0 — consistent with prior literature ("higher WD better; optimum may shift"), i.e. replication, not a new law.

## Layout
- `docs/` — reports (FINAL_REPORT v1.0.2, G6_RESULTS v1.0.2, H7_RESULT, audit, summaries, scale design for 100M; plus 100M addendum `PREREG_100M_ADDENDUM_2026-12-29.md`, `STUDY_DESIGN_FINAL_2026-12-30.md`, `CONCLUSIONS_CURRENT_2026-12-30.md`, `PROJECT_SUMMARY_FULL_2026-12-29.md`)
- `prereg/` — `preregistration.json` (2.6.1, sha256 `7c6a3ae8…`, unchanged), `preregistration_100m.json` (v1.1, new)
- `code/` — training/eval/analysis scripts (`train_lm.py`, `eval_lm.py`, `g6_analysis.py`, `analyze_h7.py`, …)
- `code/amd/` — ROCm/bf16 MI300X variant (`train_lm_rocm.py`) used for the 100M bridge
- `configs/` — `pilot_10m.yaml`
- `results/` — frozen analysis outputs (`g6_results.json`, `h7_primary.json`, `completeness.json`,
  `run_list.csv`, `sft_run_list.csv`, 100M run/SFT lists, `state.json`)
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
- The 100M bridge (100.68M params, same 0.8B tokens → 2→8 TPP, A-0.1 vs E, 5 seeds, MI300X bf16) is in progress;
  design and pre-registration are included (`docs/SCALE_DESIGN_100M.md`, `prereg/preregistration_100m.json`);
  no 100M results are claimed here.
- Absolute local paths were sanitized to `<workspace>`/`<home>`; personal credentials/cookies are not included.

## Contact
`myh982516` (GitHub) · Issues: <https://github.com/myh982516/sfrt/issues> · Affiliation: Independent researcher
