# Uni-MOSAIC: Calibrated Cross-Sensor Gating for Optical–SAR Earth Observation

Official code for **Calibrated Cross-Sensor Gating for Cloud-Degraded and Missing Modalities in Optical–SAR Earth Observation** (Yash Mittal and Uttam Kumar, IIIT Bangalore).

> Builds on the dual-encoder [MOSAIC](https://github.com/ymittal23/MOSAIC) parent model (IEEE DSAA 2026) by adding a unified bidirectional cross-attention fusion pathway, learned absence embeddings, real-cloud degradation training, coverage-calibrated gate supervision, physiography-aware soft contrastive alignment (PASA), six-index cross-modal alignment (CM-GIAL), and a tile-disjoint BigEarthNet-MM geographic-split benchmark.

---

## Key Findings

1. **Modality dropout teaches sensor presence, not observation quality.** A dropout-trained gate reacts sharply to the learned `[MISSING_OPT]` token (`0.592 -> 0.361`), yet remains flat under genuine cloud cover (`+0.015` drift toward overcast).
2. **A responsive gate is not yet a useful one; it must be calibrated.** Continuous real-cloud compositing makes the gate monotonically responsive (`0.565 -> 0.139`), yet clamping at `0.5` on identical weights beats it at every coverage level. Supervising gate scale via $w_O^\star(c) = (1 - c) / (2 - c)$ improves EuroSAT accuracy over clamping by **+1.62 pts** at 90% coverage and **+3.80 pts** at total overcast with no clean-sky loss, and transfers to labelled native-cloud BigEarthNet-MM scenes (`46.16` vs. `44.92` clamped, matching `46.33` SAR-only) without a test-time cloud mask.
3. **Regional shift dominates loss refinements.** Uniformly shuffled pretraining batches contain only `1.05%` same-region negative pairs, explaining null gains for PASA and CM-GIAL, whereas our tile-disjoint BigEarthNet-MM climate-zone split reveals a **27.7-point mAP drop** on unseen regions.

---

## Repository Structure

```text
Uni-MOSAIC/
├── configs/
│   └── pretrain_uni.yaml               # Continual pretraining configuration
├── src/
│   ├── pretrain.py                     # Base MOSAIC trainer & utilities
│   ├── pretrain_uni.py                 # Uni-MOSAIC training (dropout, cloud-aug, calibrated gate)
│   ├── utils.py
│   ├── models/
│   │   ├── encoder.py                  # Dual ViT-B/16 encoders (12-band S2, VV/VH S1)
│   │   ├── mosaic.py                   # Uni-MOSAIC gated cross-attention fusion model
│   │   └── classifier.py
│   ├── losses/
│   │   ├── contrastive.py              # InfoNCE and PASA soft contrastive alignment
│   │   └── miacl.py                    # 6-index CM-GIAL (NDVI, NDWI, EVI, NDBI, NDSI, NBR)
│   ├── data/                           # SEN12MS-CR (memmap), real cloud bank, EuroSAT, BigEarthNet-MM
│   └── eval/                           # Feature extraction, k-NN/linear probes, retrieval, cloud sweeps
├── scripts/
│   ├── build_sen12ms_cache.py          # Build globally shuffled uint8 memmap cache
│   ├── build_cloud_bank.py             # Extract real cloud alpha/radiance bank from SEN12MS-CR
│   ├── cloud_sweep_multidraw.py        # Multi-draw EuroSAT cloud coverage sweep (Figure 1b)
│   ├── gate_response_curve.py          # Optical gate weight vs. coverage (Figure 1a)
│   ├── mcnemar_gate.py                 # Paired exact McNemar tests (adaptive vs. clamped)
│   ├── mcnemar_table1.py               # Pairwise Bonferroni McNemar audit (Table 2)
│   ├── fusion_policy_baselines.py      # Coverage-rule & hard mask-switching policy baselines
│   ├── native_cloud_eval.py            # Held-out uncomposited SEN12MS-CR native-cloud test (Table 1)
│   ├── ben_cloudy_cache.py             # Cache BigEarthNet-MM clear/cloudy CORINE features
│   ├── ben_cloudy_eval.py              # Labelled native-cloud BigEarthNet-MM evaluation
│   ├── ben_cross_region_probe.py       # Tile-disjoint BigEarthNet-MM MGRS region split (Table 3)
│   ├── export_region_splits.py         # Export deterministic MGRS region split lists
│   ├── measure_batch_collisions.py     # Same-region / region-season false-negative rate audit
│   ├── pretrain_overlap_audit.py       # SEN12MS-CR vs. EuroSAT/BigEarthNet footprint overlap audit
│   ├── croma_eurosat_eval.py           # Matched CROMA-B baseline on paired EuroSAT
│   ├── plot_gate_figure.py             # Generate Figure 1 (gate response & cloud-sweep accuracy)
│   └── verify_paper_numbers.py         # Cross-check reported metrics against experiment JSONs
├── requirements.txt
└── .gitignore
```

---

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

---

## Data Preparation

Place (or symlink) the public datasets under `data/`:

- `data/sen12ms_cr/` — [SEN12MS-CR](https://mediatum.ub.tum.de/1554803) (all four seasons, 12-band Sentinel-2 + VV/VH Sentinel-1)
- `data/eurosat/EuroSAT_MS/` & `data/eurosat_sar/EuroSAT-SAR/` — Paired EuroSAT Sentinel-2 + Sentinel-1
- `data/bigearthnet/` — [BigEarthNet-MM](https://bigearthnet.net/) (CDLA-Permissive-1.0)

Build the shuffled pretraining cache and real cloud-mask bank:

```bash
python scripts/build_sen12ms_cache.py --root data/sen12ms_cr --cache-dir data/sen12ms_cache
python scripts/build_cloud_bank.py --root data/sen12ms_cr
```

---

## Training & Evaluation

### 1. Continual Pretraining

```bash
# Dropout-only arm (10 epochs warm-started from MOSAIC-MS12)
python src/pretrain_uni.py --config configs/pretrain_uni.yaml

# Ablations
python src/pretrain_uni.py --config configs/pretrain_uni.yaml --gamma 0          # Without PASA
python src/pretrain_uni.py --config configs/pretrain_uni.yaml --indices base     # Without CM-GIAL
python src/pretrain_uni.py --config configs/pretrain_uni.yaml --no-fusion        # Without fusion
# Cloud-augmented continuation (+10 epochs from dropout-only checkpoint)
python src/pretrain_uni.py --config configs/pretrain_uni.yaml \
  --warm-start <path/to/dropout_checkpoint.pt> \
  --cloud-aug --frozen-teacher --cloud-weight 1.0 --anchor-weight 20.0

# Supervised-gate (calibrated) continuation (+10 epochs with coverage supervision)
python src/pretrain_uni.py --config configs/pretrain_uni.yaml \
  --warm-start <path/to/dropout_checkpoint.pt> \
  --cloud-aug --frozen-teacher --cloud-weight 1.0 --anchor-weight 20.0 \
  --gate-supervision 20.0
```

### 2. Core Evaluations

```bash
# Missing-modality EuroSAT evaluation (Table 2)
python -m src.eval.uni_eval --checkpoint <path/to/checkpoint.pt>

# Composited real-cloud sweep & gate response (Figure 1)
python scripts/cloud_sweep_multidraw.py --help
python scripts/gate_response_curve.py --help

# Native-cloud validation on SEN12MS-CR (Table 1) and BigEarthNet-MM
python scripts/native_cloud_eval.py --help
python scripts/ben_cloudy_cache.py --help
python scripts/ben_cloudy_eval.py --help

# Tile-disjoint BigEarthNet-MM MGRS geographic split (Table 3)
python scripts/ben_cross_region_probe.py --help
python scripts/export_region_splits.py --help

# Batch collision & pretraining footprint overlap audits
python scripts/measure_batch_collisions.py --help
python scripts/pretrain_overlap_audit.py --help
```

---

## Checkpoints & Archival Artifacts

Pretrained weights and deterministic split artifact bundles will be archived with a permanent DOI upon publication.

## License

Code is released for academic research use. Downstream datasets retain their respective licenses (Copernicus Sentinel data; BigEarthNet-MM under CDLA-Permissive-1.0).
