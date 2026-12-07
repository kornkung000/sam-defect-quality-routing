"""Live Single-Pass Tier 1-Light (T1-L / T1-L-noArea) Mask Quality & Review Router Demo.

Extracts exact discrete raster geometry cues (Table 2 of PaperV13) directly from any
binary segmentation mask PNG and bounding box [x1, y1, x2, y2], combines them with
native predicted-IoU (`conf`) and logit stability (`stability`), and scores the
error probability P(IoU < 0.5) using fixed-hyperparameter GBDT or Logistic Regression
trained on the released MVTec AD + VisA + Magnetic Tile logs (`results_v10/tiers/tiers_main.csv`).

Usage:
  python scripts/demo_t1l_scorer.py --example
  python scripts/demo_t1l_scorer.py --mask examples/bg_flood_mask.png --box 140,140,240,240 --conf 0.81 --stability 0.88
  python scripts/demo_t1l_scorer.py --generate-examples
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
T1L_FEATURES = ["fill_box", "inside_frac", "area_img_frac", "n_cc", "solidity", "conf", "stability"]
T1L_NOAREA_FEATURES = ["fill_box", "inside_frac", "n_cc", "solidity", "conf", "stability"]


def discrete_raster_solidity(mask_bin: np.ndarray) -> float:
    """Exact discrete raster convexity: largest 8-CC area / filled convex-hull union area."""
    mb = (mask_bin > 0).astype(np.uint8)
    n_cc, cc, stats, _ = cv2.connectedComponentsWithStats(mb)
    if n_cc <= 1:
        return 0.0
    big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    comp = (cc == big).astype(np.uint8)
    cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return 0.0
    hull = cv2.convexHull(np.vstack(cnts))
    hull_mask = np.zeros_like(comp, dtype=np.uint8)
    cv2.fillConvexPoly(hull_mask, hull, 1)
    hull_area = int(np.maximum(hull_mask, comp).sum())
    return float(stats[big, cv2.CC_STAT_AREA] / max(1, hull_area))


def extract_t1l_features(
    mask: np.ndarray,
    box: tuple[int, int, int, int],
    conf: float,
    stability: float,
) -> dict[str, float]:
    """Compute exact 7-feature Tier 1-Light vector from a binary mask and [x1, y1, x2, y2] box."""
    if mask.ndim == 3:
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
    h, w = mask.shape
    x1, y1, x2, y2 = [int(v) for v in box]
    x1, y1 = max(0, min(w - 1, x1)), max(0, min(h - 1, y1))
    x2, y2 = max(x1 + 1, min(w, x2)), max(y1 + 1, min(h, y2))

    bm = np.zeros((h, w), dtype=bool)
    bm[y1:y2, x1:x2] = True
    mb = mask > 0

    area = int(mb.sum())
    inter = int((mb & bm).sum())
    n_cc, _, _, _ = cv2.connectedComponentsWithStats(mb.astype(np.uint8))

    return {
        "fill_box": float(inter / max(1, int(bm.sum()))),
        "inside_frac": float(inter / max(1, area)),
        "area_img_frac": float(area / float(h * w)),
        "n_cc": float(max(0, n_cc - 1)),
        "solidity": discrete_raster_solidity(mb),
        "conf": float(conf),
        "stability": float(stability),
    }


def fit_router(
    backbone: str = "hq",
    mode: str = "noArea",
    classifier: str = "gbdt",
    train_csv: Path | None = None,
):
    """Fit fixed-hyperparameter PaperV13 T1-L / T1-L-noArea router on released main benchmark logs."""
    csv_path = train_csv or (ROOT / "results_v10" / "tiers" / "tiers_main.csv")
    df = pd.read_csv(csv_path)
    prefix = "hq" if backbone == "hq" else "sam"
    feat_names = T1L_NOAREA_FEATURES if mode == "noArea" else T1L_FEATURES
    cols = [f"{prefix}_{c}" for c in feat_names]

    X = df[cols].to_numpy(dtype=float)
    med = np.nanmedian(X, axis=0)
    med[~np.isfinite(med)] = 0.0
    for j in range(X.shape[1]):
        bad = ~np.isfinite(X[:, j])
        X[bad, j] = med[j]
    y = (df[f"{prefix}_iou_full"].to_numpy(dtype=float) < 0.5).astype(int)

    if classifier == "lr":
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.5))
    else:
        model = HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.05,
            max_leaf_nodes=15,
            min_samples_leaf=20,
            l2_regularization=1.0,
            random_state=0,
        )
    model.fit(X, y)
    return model, med, feat_names


def score_mask(
    mask_path: Path,
    box: tuple[int, int, int, int],
    conf: float = 0.85,
    stability: float = 0.90,
    backbone: str = "hq",
    mode: str = "noArea",
    classifier: str = "gbdt",
    threshold: float = 0.50,
    fitted: tuple | None = None,
) -> dict:
    """Score a single binary mask PNG and return extracted features, risk P(IoU<0.5), and routing action."""
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(f"Could not read mask image: {mask_path}")
    feats = extract_t1l_features(mask, box, conf=conf, stability=stability)
    model, med, feat_names = fitted if fitted is not None else fit_router(backbone=backbone, mode=mode, classifier=classifier)
    vec = np.array([[feats[k] for k in feat_names]], dtype=float)
    for j in range(vec.shape[1]):
        if not np.isfinite(vec[0, j]):
            vec[0, j] = med[j]
    risk = float(model.predict_proba(vec)[0, 1])
    action = "ROUTE TO HUMAN QC" if risk >= threshold else "AUTO-ACCEPT PSEUDO-MASK"
    return {
        "mask": mask_path.name,
        "box": list(box),
        "backbone": backbone,
        "mode": mode,
        "classifier": classifier,
        "features": feats,
        "risk_iou_lt_0_5": risk,
        "action": action,
    }


def generate_examples(out_dir: Path | None = None) -> Path:
    """Create 3 original MIT-licensed synthetic industrial mask+box test fixtures (400x400 px)."""
    ex_dir = out_dir or (ROOT / "examples")
    ex_dir.mkdir(parents=True, exist_ok=True)
    h, w = 400, 400

    # 1. Clean elongated surface scratch neatly inside coarse prompt box
    clean = np.zeros((h, w), dtype=np.uint8)
    cv2.line(clean, (145, 165), (255, 235), 255, thickness=14)
    cv2.imwrite(str(ex_dir / "clean_defect_mask.png"), clean)

    # 2. Loose-box background flooding extending well outside prompt box
    flood = np.zeros((h, w), dtype=np.uint8)
    cv2.rectangle(flood, (30, 30), (370, 370), 255, thickness=-1)
    cv2.imwrite(str(ex_dir / "bg_flood_mask.png"), flood)

    # 3. Fragmented speckled false pseudo-mask (low solidity, many components)
    frag = np.zeros((h, w), dtype=np.uint8)
    rng = np.random.default_rng(2026)
    for _ in range(18):
        cx = int(rng.integers(95, 305))
        cy = int(rng.integers(95, 305))
        rx = int(rng.integers(3, 8))
        ry = int(rng.integers(2, 6))
        cv2.ellipse(frag, (cx, cy), (rx, ry), 0, 0, 360, 255, thickness=-1)
    cv2.imwrite(str(ex_dir / "fragmented_mask.png"), frag)

    meta = [
        {
            "file": "clean_defect_mask.png",
            "description": "Compact surface scratch aligned with prompt box (expected: low risk, AUTO-ACCEPT)",
            "box": [120, 140, 280, 260],
            "conf": 0.92,
            "stability": 0.96,
        },
        {
            "file": "bg_flood_mask.png",
            "description": "Background flooding leaking outside prompt box despite high native confidence (expected: high risk, ROUTE TO HUMAN QC)",
            "box": [140, 140, 240, 240],
            "conf": 0.84,
            "stability": 0.91,
        },
        {
            "file": "fragmented_mask.png",
            "description": "Fragmented grain noise with multiple disconnected components inside box (expected: high risk, ROUTE TO HUMAN QC)",
            "box": [80, 80, 320, 320],
            "conf": 0.72,
            "stability": 0.85,
        },
    ]
    (ex_dir / "boxes.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    (ex_dir / "README.md").write_text(
        "# Synthetic Industrial Mask Examples (MIT-Licensed)\n\n"
        "Original 400x400 binary PNG fixtures mimicking the three core failure/success modes analysed in PaperV13:\n"
        "1. `clean_defect_mask.png` — compact defect inside prompt box\n"
        "2. `bg_flood_mask.png` — coarse-box background flooding (`inside_frac` drop)\n"
        "3. `fragmented_mask.png` — fragmented speckled noise (`n_cc` high, `solidity` low)\n\n"
        "Run live T1-L quality scoring:\n\n```bash\npython scripts/demo_t1l_scorer.py --example\n```\n",
        encoding="utf-8",
    )
    return ex_dir


def main() -> None:
    ap = argparse.ArgumentParser(description="Live Tier 1-Light mask quality & QC routing demo")
    ap.add_argument("--generate-examples", action="store_true", help="Generate synthetic PNG fixtures under examples/")
    ap.add_argument("--example", action="store_true", help="Run T1-L scorer on all fixtures in examples/")
    ap.add_argument("--mask", type=Path, help="Path to binary segmentation mask PNG")
    ap.add_argument("--box", type=str, help="Prompt bounding box as x1,y1,x2,y2 pixel coordinates")
    ap.add_argument("--conf", type=float, default=0.85, help="Native predicted-IoU score from SAM/SAM 2.1")
    ap.add_argument("--stability", type=float, default=0.90, help="Logit stability Stab(M) from Eq. (1)")
    ap.add_argument("--backbone", choices=["hq", "sam"], default="hq", help="hq = HQ-SAM ViT-B, sam = SAM 2.1-S")
    ap.add_argument("--mode", choices=["noArea", "full"], default="noArea", help="noArea = 6 scale-invariant cues; full = 7 cues")
    ap.add_argument("--classifier", choices=["gbdt", "lr"], default="gbdt", help="Router classifier family")
    ap.add_argument("--threshold", type=float, default=0.50, help="Risk threshold for human QC routing")
    a = ap.parse_args()

    if a.generate_examples:
        ex_dir = generate_examples()
        print(f"Generated synthetic examples -> {ex_dir}")
        if not a.example and not a.mask:
            return

    fitted = fit_router(backbone=a.backbone, mode=a.mode, classifier=a.classifier)

    if a.example:
        ex_dir = ROOT / "examples"
        if not (ex_dir / "boxes.json").is_file():
            generate_examples(ex_dir)
        cases = json.loads((ex_dir / "boxes.json").read_text(encoding="utf-8"))
        print(f"=== Live T1-L Router Demo (backbone={a.backbone}, mode={a.mode}, clf={a.classifier}) ===")
        for c in cases:
            res = score_mask(
                ex_dir / c["file"],
                tuple(c["box"]),
                conf=c["conf"],
                stability=c["stability"],
                backbone=a.backbone,
                mode=a.mode,
                classifier=a.classifier,
                threshold=a.threshold,
                fitted=fitted,
            )
            f = res["features"]
            print(
                f"\n[{c['file']}] {c['description']}\n"
                f"  fill_box={f['fill_box']:.3f}  inside_frac={f['inside_frac']:.3f}  "
                f"area_img_frac={f['area_img_frac']:.4f}  n_cc={int(f['n_cc'])}  "
                f"solidity={f['solidity']:.3f}  conf={f['conf']:.2f}  stab={f['stability']:.2f}\n"
                f"  => Predicted P(IoU < 0.5) = {res['risk_iou_lt_0_5']:.3f}  |  Action: {res['action']}"
            )
        return

    if not a.mask or not a.box:
        ap.error("Provide --example, --generate-examples, or both --mask and --box x1,y1,x2,y2.")

    box_vals = tuple(int(x.strip()) for x in a.box.split(","))
    if len(box_vals) != 4:
        ap.error("--box must have 4 comma-separated integers: x1,y1,x2,y2")
    res = score_mask(
        a.mask,
        box_vals,
        conf=a.conf,
        stability=a.stability,
        backbone=a.backbone,
        mode=a.mode,
        classifier=a.classifier,
        threshold=a.threshold,
        fitted=fitted,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
