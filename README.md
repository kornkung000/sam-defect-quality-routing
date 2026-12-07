# Domain-Invariant Quality-Aware Review Routing for Zero-Shot Promptable Industrial Defect Segmentation

Official reproducibility repository (**v1.0.0**) accompanying our manuscript (*Computers in Industry*).

This repository lets reviewers, research supervisors, and industrial AOI engineers verify every table, statistical test, calibration diagram, downstream YOLO11n-seg result, and quantitative figure **on any standard CPU workstation in seconds without downloading the 8.5 GB third-party raw images**, and includes a **live single-pass Tier 1-Light (`T1-L` / `T1-L-noArea`) mask quality scorer demo** you can run immediately on synthetic fixtures or your own masks.

---

## Quick Start (Reviewer 2-Minute CPU Verification)

```bash
git clone https://github.com/kornkung000/sam-defect-quality-routing.git
cd sam-defect-quality-routing
pip install -r requirements.txt

# 1. Verify all key tables, LOCO/KSDD2 AUROCs, calibration, OK-stress & YOLO11n-seg p-values
python reproduce_all.py --quick --figures

# 2. Run the live single-pass T1-L / T1-L-noArea quality scorer on synthetic examples
python scripts/demo_t1l_scorer.py --example

# 3. Run the automated verification suite (works with pytest or standard unittest)
python -m unittest discover -s tests -v
# or with pytest installed: python -m pytest tests/test_reproducibility.py -v
```

### Expected Outcomes
- `reproduce_all.py --quick --figures` verifies:
  - **14,948** main pairs (2,846 images) + **1,536** held-out KSDD2 pairs (356 images) with exact discrete raster solidity strictly in `[0, 1]`.
  - Four-backbone baseline error rates: `62.3%` SAM 2.1-S, `57.7%` SAM 2.1-L, `48.4%` vanilla SAM 1 ViT-B, `47.6%` HQ-SAM ViT-B; KSDD2 `24.7%` (SAM 1) vs. `35.1%` (HQ-SAM).
  - Live-fitted scale-invariant `T1-L-noArea` zero-shot KSDD2 transfer (`0.884` HQ-SAM GBDT; `0.881` SAM 2.1-S GBDT; `0.894` SAM 2.1-S LR).
  - HQ-SAM `T1-L` vs. 7-feature MetaSeg LOCO comparison and 10-bin ECE / Brier improvements over Platt-calibrated stability (`sPlatt`).
  - `1,419`-scan OK stress routing (`88.3%` erroneous precision and `61.8%` true-defect error recall via `15%/15%` Two-Stage Routing at `77.4%` OK).
  - Downstream `YOLO11n-seg` (`N = 137`) paired tests recomputed directly from `hitl_downstream_v12.csv` (`0.462` mAP50, Holm `p = 0.0036` vs. multi-draw random on 10-seed HQ-SAM; `0.212` mAP50–95, raw `p = 0.026` / Holm `p = 0.077` vs. native confidence on 5-seed SAM 2.1-S).
- `reproduced_figures/` contains newly rendered quantitative charts (`fig_v12_*.png` / `.pdf`).

---

## Testing Your Own Segmentation Mask

Score any binary pseudo-mask PNG paired with its prompt box `[x1, y1, x2, y2]` and SAM/SAM 2.1 native scores (`--conf`, `--stability`):

```bash
python scripts/demo_t1l_scorer.py \
  --mask examples/bg_flood_mask.png \
  --box 140,140,240,240 \
  --conf 0.84 \
  --stability 0.91 \
  --backbone hq \
  --mode noArea
```

---

## Repository Layout

| Path | Contents |
|---|---|
| `reproduce_all.py` | Single-command CPU verification (`--quick`, `--figures`, `--full-bootstrap`) |
| `scripts/demo_t1l_scorer.py` | Standalone discrete raster feature extractor + live `T1-L` / `T1-L-noArea` scorer |
| `scripts/analyze_v10.py`, `analyze_v11.py`, `analyze_v12.py` | Full LOCO, cross-dataset, KSDD2 transfer, MetaSeg, Platt calibration & 10,000-rep CIs |
| `scripts/v12_ok_stress_fixed.py` | `1,419`-OK prevalence stress audit & budget-matched Two-Stage Routing |
| `scripts/make_figs_v12.py`, `make_qualitative_v12.py` | Publication figure & deterministic 4×5 qualitative grid generators |
| `scripts/v11_timing_pilot_tool.py` | Interactive stopwatch CLI for calibrating plant-floor unit timings `(t_box, t_edit, t_click, t_poly)` |
| `scripts/v12_sam1_and_metaseg.py`, `v12_setting_b_upgrade.py`, `v10_*.py`, `v11_*.py` | GPU inference, SAM 1 ViT-B control, MetaSeg logit extraction & downstream `YOLO11n-seg` scripts |
| `scripts/verify_datasets.py` | Checks local MVTec AD / VisA / Magnetic Tile / KSDD2 folder structure before GPU runs |
| `results_v10/`, `results_v11/`, `results_v12/` | Released split manifests, per-region CSVs (14,948 main + 1,536 KSDD2), latency, OK-stress, MetaSeg & YOLO logs |
| `examples/` | Original MIT-licensed 400×400 synthetic PNG fixtures & box metadata |
| `tests/test_reproducibility.py` | Automated `pytest` verification suite |

---

## Re-Running Raw GPU Inference (Optional)

Raw benchmark images (~8.5 GB across MVTec AD, VisA, Magnetic Tile, and KolektorSDD2) remain under their original third-party research licenses and are not redistributed here. See [`DATA_SETUP.md`](DATA_SETUP.md) for official download URLs, directory structure, `requirements-gpu.txt`, and `python scripts/verify_datasets.py`.

## Full Bootstrap Verification

To re-execute the full 10,000-replicate cluster-bootstrap statistical pipeline (~3–5 minutes on CPU):

```bash
python reproduce_all.py --full-bootstrap --figures
```

## License

Code, demo fixtures (`examples/`), and analysis artifacts authored in this repository are released under the [MIT License](LICENSE). Third-party benchmark datasets retain their original licenses (summarised in [`DATA_SETUP.md`](DATA_SETUP.md)).
