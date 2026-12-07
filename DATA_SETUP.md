# Benchmark Dataset Setup (Optional — Raw GPU Re-Inference Only)

All tables, statistical tests, calibration metrics, downstream YOLO11n-seg comparisons, and quantitative figures in the paper can be reproduced **without downloading raw images** using `python reproduce_all.py --quick --figures` and verified via `pytest`.

If you wish to re-run frozen SAM / SAM 2.1 / HQ-SAM GPU inference, YOLO11n-seg downstream training, or the interactive qualitative grid renderer (`scripts/make_qualitative_v12.py`), download the four public benchmarks from their official sources below. Due to upstream third-party licensing (approx. 8.5 GB total), raw images are not mirrored in this repository.

## 1. Official Sources & Licenses

| Dataset | Scope in Study | License | Official Download |
|---|---|---|---|
| **MVTec AD** | 15 categories; 1,258 defective test images (1,593 regions) + 467 normal (`test/good`) | CC BY-NC-SA 4.0 | https://www.mvtec.com/company/research/datasets/mvtec-ad |
| **VisA** | 12 categories; 1,200 defective test images (1,712 regions) | CC BY-NC-SA 4.0 | https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar (https://github.com/amazon-science/spot-diff) |
| **Magnetic Tile (MT)** | 5 defect types; 388 defective images (432 regions) + 952 `MT_Free` | Research use (original authors) | https://github.com/abin24/Magnetic-tile-defect-datasets. |
| **KolektorSDD2 (KSDD2)** | External steel hold-out; 356 defective commutator images (384 regions) | Research use (original authors) | https://www.vicos.si/resources/kolektorsdd2/ |

## 2. Expected Local Directory Layout

Place the extracted archives under `../industrial_benchmark/` (or pass a custom path to `scripts/verify_datasets.py`):

```text
industrial_benchmark/
├── mvtec_ad_full/        # bottle, cable, capsule, ..., zipper (each with test/ + ground_truth/)
├── visa_raw/VisA/        # pcb1..pcb4, candle, capsules, cashew, ...
├── magnetic_tile_raw/    # MT_Blowhole, MT_Break, MT_Crack, MT_Fray, MT_Uneven, MT_Free
└── ksdd2_raw/            # train/ + test/ images & _GT masks
```

Verify your directory layout and exact image counts before launching GPU inference:

```bash
python scripts/verify_datasets.py --root ../industrial_benchmark
```

## 3. Model Checkpoints (GPU Inference Only)

- **SAM 2.1-S (`sam2.1_s.pt`) & SAM 2.1-L (`sam2.1_l.pt`)**: Ultralytics SAM 2.1 weights (46.1M / 224.4M parameters).
- **HQ-SAM ViT-B & Vanilla SAM 1 ViT-B (`sam_hq_vit_b.pth`)**: Official HQ-SAM ViT-B checkpoint from https://github.com/SysCV/sam-hq (`sam1` control disables HQ token & early ViT fusion hooks at identical weights).
