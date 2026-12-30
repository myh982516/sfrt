# arXiv submission notes (draft)

- **Primary category**: cs.LG (cross-list: stat.ML)
- **Title**: *A pre-registered boundary study of weight-decay schedules and plasticity in 10M-parameter language models*
- **Comments**: technical report; v1 covers the 10M study; v2 will add the 100M bridge.
- **License**: CC-BY 4.0 (arXiv default choice)
- **Status**: submit now (v1, 10M) or after the 100M bridge; first-time cs.LG submissions may require endorsement.
- **Author**: `myh982516` (handle; arXiv requires a real author name — update before submission) · **Affiliation**: Independent researcher · **Contact**: GitHub Issues (<https://github.com/myh982516/sfrt/issues>; fill real email before submission)
- **Preprint version plan**: v1 = 10M (audit-revised v1.0.2); v2 = +100M bridge.

## Abstract

Whether weight decay (WD) should differ across pretraining and post-training remains contested.
We report a pre-registered boundary study at the 10M-parameter scale (6-layer, d=320, FineWeb 0.8B tokens,
80 tokens/parameter, 5 seeds). The pre-registered primary question is whether WD during an extended
pretraining phase affects downstream OOD loss: we compare a model trained with WD=0.1 throughout
(A-0.1) with a prefix-identical arm that switches to WD=0 during the extension (E). After a 611-step SFT,
the pre-registered paired sign-flip test does not support the prediction that E improves OOD loss:
Delta=+0.0094 (5/5 seeds positive, E worse), one-sided p=1.00 in the predicted direction (two-sided
0.0625; paired t=9.98, df=4, p=5.7e-4), 95% CI [+0.0068,+0.0120], 0.29% relative — within a 2%
smallest-effect-of-interest (SESOI). A replication family of four pre-registered hypotheses about
WD x progress and WD x post-training interactions (H2–H6) found no robust support (H3 is sensitive to
specification: p=0.069 vs 0.019). An independent audit reproduced the primary numbers exactly and fixed
four documentation-level issues. The only stable pattern replicates prior work: lower OOD loss with higher
WD at early checkpoints, and an extension benefit that is largest at WD=0.3 and smallest at WD=1.0.
We release code, pre-registration and frozen analysis outputs; a 100M bridge is in progress.

## Paper outline (maps to `docs/NEGATIVE_RESULT_REPORT.md`)
1. Introduction — question, prior work (Han 2026 etc.), pre-registration (2.6.1) and primary question.
2. Methods — model/data/schedule/arms/endpoints/stats (SESOI, exact sign-flip, paired t; Holm family).
3. Results — H7 (primary), H1a/H1b checks, H2–H6, V/E3 diagnostics, exploratory.
4. Audit and corrections (0 blocking / 4 important / 8 minor) — what was recomputed and changed.
5. Discussion — boundary (10M, 80 tok/param), replication vs new law, limitations.
6. Release — repository, Zenodo DOI, reproduction commands.
7. Appendix — pre-registration, deviation table, full tables/CI.

## Checklist before submission
- [ ] write the paper from the outline; embed the 5 tables from `docs/G6_RESULTS.md`/`docs/FINAL_REPORT.md`
- [ ] fill author/affiliation; arXiv endorsement if needed
- [ ] add Zenodo DOI to Data/Code availability
- [ ] declare no external funding/competing interests as applicable
- [ ] snapshot the exact README + SHA256SUMS version submitted
