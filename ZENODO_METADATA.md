# Zenodo deposit metadata (draft)

- **Upload type**: Publication / Preprint (`.zenodo.json` for the GitHub release snapshot) + optional Dataset record (for frozen large artifacts)
- **Title**: SFRT — a pre-registered 10M boundary study of weight-decay schedules and plasticity
- **Version**: 1.0.3 (v1.0.2 audit-revised content + Zenodo metadata)
- **Publication date**: 2026-12-28
- **Creators**: myh982516 (Independent researcher); no ORCID
- **Description**: Pre-registered 10M boundary study (FineWeb 0.8B tokens, 80 tokens/parameter, 5 seeds) of
  weight-decay schedules across training progress and SFT. Primary hypothesis (extension-phase WD timing)
  not supported (0.29% effect vs 2% SESOI, direction opposite); replication family H2–H6 no robust support;
  independent audit included; 100M bridge designated and in progress. See `README.md`.
- **Keywords**: weight decay; pretraining; plasticity; language models; pre-registration; negative result; replication
- **License**: code MIT (`LICENSE`, also declared in `.zenodo.json` single-license field); docs/JSON CC-BY-4.0 (`LICENSE_DOCS`); data: following source dataset licences (do not upload raw corpora unless licences permit and attribution is given).
- **Language**: English
- **Related identifiers**:
  - `https://github.com/myh982516/sfrt` (isSupplementTo)
  - arXiv:**PENDING** (isSupplementedBy)
- **DOI**: `10.5281/zenodo.25788226`
- **Recommended files**
  - this package (zip) — docs, pre-registration, code, configs, small JSONs, audit
  - `results/`: g6_results.json, h7_primary.json, completeness.json, run lists, state.json (already inside)
  - optional large: `data/tok/*.bin` (≈1.7 GB), tokenizer `spm.model` (0.36 MB)
  - optional checkpoints: `runs/g1`+`runs/g2` ckpt (≈12.4 GB), or only 10 T_ext ckpts (≈1.2 GB)
  - optional: 100M bridge `runs100/` (when complete)
- **Reservation**: use GitHub–Zenodo integration: release tag `v1.0.3` → Zenodo DOI; then add data as a separate
  version/record with the same DOI family.
- **Access**: open access.
