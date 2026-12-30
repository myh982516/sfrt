# Zenodo deposit metadata (draft)

- **Upload type**: Publication / Preprint (`.zenodo.json` for the GitHub release snapshot) + optional Dataset record (for frozen large artifacts)
- **Title**: SFRT — a pre-registered 10M boundary study of weight-decay schedules and plasticity
- **Version**: 1.0.4 (10M audit-revised content + 100M disclosure docs + refreshed SHA256SUMS)
- **Publication date**: 2026-12-30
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
- **Concept DOI (always latest)**: `10.5281/zenodo.25720423`
- **Version DOIs**: `v1.0.4` → `10.5281/zenodo.25788226`; `v1.0.3` → `10.5281/zenodo.25720424`
- **Recommended files**
  - this package (zip) — docs, pre-registration, code, configs, small JSONs, audit
  - `results/`: g6_results.json, h7_primary.json, completeness.json, run lists, state.json (already inside)
  - optional large: `data/tok/*.bin` (≈1.7 GB), tokenizer `spm.model` (0.36 MB)
  - optional checkpoints: `runs/g1`+`runs/g2` ckpt (≈12.4 GB), or only 10 T_ext ckpts (≈1.2 GB)
  - optional: 100M bridge `runs100/` (when complete)
- **Versioning**: GitHub–Zenodo integration mints a new version DOI on each release tag; `.zenodo.json` omits `version` so Zenodo uses the GitHub release tag automatically. Large datasets can be added as a separate record in the same family.
- **Access**: open access.
