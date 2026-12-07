"""Full-data and box-stress evaluation for the V6 industrial segmentation study.

Run with the repository virtual environment. Results are append-only so an interrupted
long benchmark can be resumed without discarding completed image-condition pairs.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import random
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parent
BENCH = WORK / "industrial_benchmark"
OUT = ROOT / "results_v6" / "stage1"
SAM_CKPT = ROOT / "models" / "sam2.1_s.pt"
HQ_CKPT = ROOT / "models" / "hq_sam_vit_b.pth"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from benchmark_2labelai_research import compute_mask_metrics  # noqa: E402
from benchmark_v2_q1 import gt_regions, pad_box, sam_call, union_masks  # noqa: E402
from label_ai import LabelAI  # noqa: E402
import mask_prompts  # noqa: E402
from quality_estimator_v2 import region_features  # noqa: E402

CONDITIONS = ("pad10", "pad30", "pad50", "jitter")
METHODS = ("sam_box", "sam_box_click", "hq_sam_box", "lite_no_rollback", "lite_no_clahe",
           "lite_single_seed", "lite_rollback_50", "lite_rollback_90", "lite")
IMAGE_FIELDS = ["id", "suite", "category", "defect", "condition", "n_regions", "box_coverage",
                "iou", "dice", "bf1", "cpr", "pred_empty", "failure_iou_lt_0_5"]
REGION_FIELDS = ["id", "suite", "category", "defect", "condition", "region", "method", "box",
                 "center_shift_x_frac", "center_shift_y_frac", "box_gt_coverage", "region_iou",
                 "mask_empty", "confidence", "latency_prompt_ms", "latency_image_encode_amortized_ms",
                 "latency_total_ms", "error"]
LATENCY_FIELDS = ["id", "suite", "category", "condition", "region", "method", "image_encode_ms",
                  "prompt_ms", "feature_ms", "total_ms"]
FEATURE_FAST = ("fill_box", "inside_frac", "area_img_frac", "n_cc", "solidity", "edge_ratio", "lab_contrast")


def sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _read_mask(path: Path) -> np.ndarray:
    m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise ValueError(f"unreadable mask: {path}")
    return (m > 0).astype(np.uint8) * 255


def load_visa() -> list[dict]:
    root = BENCH / "visa_raw" / "VisA"
    split = root / "split_csv" / "1cls.csv"
    if not split.is_file():
        raise FileNotFoundError(split)
    rows = []
    with split.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["split"].lower() != "test" or row["label"].lower() != "anomaly" or not row.get("mask"):
                continue
            image = root / row["image"]
            mask = root / row["mask"]
            rows.append({"id": f"visa_{row['object']}_{image.stem}", "suite": "VisA", "category": row["object"],
                         "defect": "anomaly", "image_path": str(image), "mask_path": str(mask)})
    if len(rows) != 1200:
        raise ValueError(f"VisA expected 1200 standard test anomalies, found {len(rows)}")
    by_category = {category: sum(r["category"] == category for r in rows) for category in {r["category"] for r in rows}}
    if len(by_category) != 12 or set(by_category.values()) != {100}:
        raise ValueError(f"VisA expected 100 test anomalies per category, got {by_category}")
    return rows


def _mvtec_root(path: Path) -> Path | None:
    candidates = [path]
    if path.exists():
        candidates.extend(p for p in path.rglob("*") if p.is_dir() and p.name not in {"test", "ground_truth"})
    expected = {"bottle", "cable", "capsule", "hazelnut", "metal_nut", "pill", "screw", "toothbrush",
                "transistor", "zipper", "carpet", "grid", "leather", "tile", "wood"}
    for candidate in candidates:
        cats = {p.name for p in candidate.iterdir() if p.is_dir()} if candidate.exists() else set()
        if expected.issubset(cats) and all((candidate / c / "test").is_dir() and (candidate / c / "ground_truth").is_dir() for c in expected):
            return candidate
    return None


def load_mvtec_full() -> list[dict]:
    source = BENCH / "mvtec_ad_full"
    root = _mvtec_root(source)
    if root is None:
        return []
    rows = []
    for category in sorted(p for p in root.iterdir() if p.is_dir()):
        test_root, mask_root = category / "test", category / "ground_truth"
        for defect in sorted(p for p in test_root.iterdir() if p.is_dir() and p.name.lower() != "good"):
            for image in sorted(p for p in defect.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}):
                candidates = [mask_root / defect.name / f"{image.stem}_mask.png", mask_root / defect.name / f"{image.stem}.png"]
                mask = next((p for p in candidates if p.is_file()), None)
                if mask is None:
                    raise FileNotFoundError(f"No MVTec ground-truth mask for {image}")
                gt = _read_mask(mask)
                if not gt.any():
                    continue
                rows.append({"id": f"mvtec_{category.name}_{defect.name}_{image.stem}", "suite": "MVTec_AD",
                             "category": category.name, "defect": defect.name,
                             "image_path": str(image), "mask_path": str(mask)})
    cats = {r["category"] for r in rows}
    if len(cats) != 15:
        raise ValueError(f"MVTec full data should contain 15 defective categories; found {len(cats)}")
    return rows


def load_mvtec_sample() -> list[dict]:
    root = BENCH / "mvtec_stratified_300"
    manifest = root / "manifest.json"
    if not manifest.is_file():
        return []
    rows = []
    for row in json.loads(manifest.read_text(encoding="utf-8")):
        rows.append({"id": f"mvtec_sample_{row['id']}", "suite": "MVTec_AD_sample_300", "category": row["category"],
                     "defect": row["defect"], "image_path": str(root / row["image"]), "mask_path": str(root / row["mask"])})
    return rows


def load_magnetic_tile() -> list[dict]:
    root = BENCH / "magnetic_tile_raw" / "Magnetic-tile-defect-datasets.-master"
    rows = []
    for category in sorted(p for p in root.iterdir() if p.is_dir() and p.name != "MT_Free"):
        image_dir = category / "Imgs"
        for image in sorted(image_dir.glob("*.jpg")):
            mask = image.with_suffix(".png")
            if not mask.is_file():
                continue
            gt = _read_mask(mask)
            if not gt.any():
                continue
            rows.append({"id": f"mt_{category.name}_{image.stem}", "suite": "Magnetic_Tile", "category": category.name,
                         "defect": category.name, "image_path": str(image), "mask_path": str(mask)})
    if len(rows) != 388:
        raise ValueError(f"Expected 388 Magnetic Tile defective images with nonempty masks, found {len(rows)}")
    return rows


def load_samples(dataset_filter: set[str] | None) -> tuple[list[dict], dict]:
    visa, magnetic, mvtec = load_visa(), load_magnetic_tile(), load_mvtec_full()
    if not mvtec:
        mvtec = load_mvtec_sample()
    data = {"VisA": visa, "Magnetic_Tile": magnetic,
            "MVTec_AD" if mvtec and mvtec[0]["suite"] == "MVTec_AD" else "MVTec_AD_sample_300": mvtec}
    if dataset_filter:
        data = {k: v for k, v in data.items() if k in dataset_filter}
    coverage = {k: {"n_images": len(v), "n_categories": len({s['category'] for s in v}),
                    "categories": sorted({s['category'] for s in v}),
                    "image_counts_by_category": dict(sorted(Counter(s["category"] for s in v).items())),
                    "complete_standard_split": k != "MVTec_AD_sample_300"}
                for k, v in data.items()}
    return [s for group in data.values() for s in group], coverage


def _clip_box(box: list[float], w: int, h: int) -> list[int]:
    x1, y1, x2, y2 = box
    x1, x2 = sorted((int(round(x1)), int(round(x2))))
    y1, y2 = sorted((int(round(y1)), int(round(y2))))
    x1, y1 = max(0, min(w - 1, x1)), max(0, min(h - 1, y1))
    x2, y2 = max(x1 + 1, min(w, x2)), max(y1 + 1, min(h, y2))
    return [x1, y1, x2, y2]


def make_boxes(gt: np.ndarray, condition: str, seed_text: str) -> tuple[list[list[int]], list[dict]]:
    h, w = gt.shape
    regions = gt_regions(gt)
    boxes, meta = [], []
    rng = random.Random(int(hashlib.sha256(seed_text.encode()).hexdigest()[:8], 16))
    for b in regions:
        x1, y1, x2, y2 = b
        bw, bh = max(1, x2 - x1), max(1, y2 - y1)
        sx = sy = 0.0
        if condition == "jitter":
            sx = rng.choice((-1, 1)) * rng.uniform(0.15, 0.35)
            sy = rng.choice((-1, 1)) * rng.uniform(0.15, 0.35)
            left, right, top, bottom = (rng.uniform(0.10, 0.45) for _ in range(4))
            raw = [x1 + sx * bw - left * bw, y1 + sy * bh - top * bh,
                   x2 + sx * bw + right * bw, y2 + sy * bh + bottom * bh]
            # Preserve the requested translated center while retaining independently
            # sampled side expansions (otherwise asymmetric expansion shifts it again).
            target_cx, target_cy = (x1 + x2) / 2 + sx * bw, (y1 + y2) / 2 + sy * bh
            fix_x = target_cx - (raw[0] + raw[2]) / 2
            fix_y = target_cy - (raw[1] + raw[3]) / 2
            box = [raw[0] + fix_x, raw[1] + fix_y, raw[2] + fix_x, raw[3] + fix_y]
        else:
            frac = {"pad10": 0.10, "pad30": 0.30, "pad50": 0.50}[condition]
            px, py = max(4, int(bw * frac)), max(4, int(bh * frac))
            box = [x1 - px, y1 - py, x2 + px, y2 + py]
        box = _clip_box(box, w, h)
        region = np.zeros((h, w), np.uint8)
        region[y1:y2, x1:x2] = gt[y1:y2, x1:x2]
        bx1, by1, bx2, by2 = box
        inside = np.zeros((h, w), bool)
        inside[by1:by2, bx1:bx2] = True
        actual_sx = ((box[0] + box[2]) / 2 - (x1 + x2) / 2) / bw
        actual_sy = ((box[1] + box[3]) / 2 - (y1 + y2) / 2) / bh
        meta.append({"box_gt_coverage": float(((region > 0) & inside).sum() / max(1, (region > 0).sum())),
                     "center_shift_x_frac": actual_sx, "center_shift_y_frac": actual_sy})
        boxes.append(box)
    return boxes, meta


def mask_iou(pred: np.ndarray, gt: np.ndarray) -> float:
    p, g = pred > 0, gt > 0
    union = int((p | g).sum())
    return float((p & g).sum() / union) if union else 0.0


def append_rows(path: Path, fields: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists() and path.stat().st_size > 0
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if not exists:
            writer.writeheader()
        writer.writerows(rows)
        f.flush()


def load_hq_model():
    if not HQ_CKPT.is_file():
        raise FileNotFoundError(f"HQ-SAM checkpoint missing: {HQ_CKPT}")
    import torch
    from segment_anything_hq import SamPredictor, sam_model_registry
    model = sam_model_registry["vit_b"](checkpoint=str(HQ_CKPT))
    model.to(device="cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return SamPredictor(model)


def hq_predict(predictor, image_bgr: np.ndarray, box: list[int]) -> tuple[np.ndarray, float, float]:
    t0 = time.perf_counter()
    masks, scores, _ = predictor.predict(box=np.asarray(box, dtype=np.float32), multimask_output=False)
    ms = (time.perf_counter() - t0) * 1000.0
    mask = masks[0].astype(np.uint8) * 255 if len(masks) else np.zeros(image_bgr.shape[:2], np.uint8)
    conf = float(scores[0]) if len(scores) else 0.0
    return mask, conf, ms


def fast_subset_features(image: np.ndarray, box: list[int], mask: np.ndarray) -> dict[str, float]:
    h, w = mask.shape
    x1, y1, x2, y2 = box
    boxmask = np.zeros((h, w), bool)
    boxmask[y1:y2, x1:x2] = True
    m = mask > 0
    n_cc, cc, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8))
    solidity = 0.0
    if n_cc > 1:
        big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        contours, _ = cv2.findContours((cc == big).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            hull = cv2.convexHull(max(contours, key=cv2.contourArea))
            solidity = float(stats[big, cv2.CC_STAT_AREA] / max(1.0, cv2.contourArea(hull)))
    fill = float((m & boxmask).sum() / max(1, boxmask.sum()))
    inside = float((m & boxmask).sum() / max(1, m.sum()))
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gm = cv2.magnitude(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1))
    edge = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    edge_ratio = float(gm[edge].mean() / max(1e-3, gm[boxmask].mean())) if edge.any() else 0.0
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)
    band = cv2.dilate(m.astype(np.uint8), np.ones((19, 19), np.uint8)) > 0
    band &= ~m
    contrast = float(np.linalg.norm(lab[m].mean(0) - lab[band].mean(0))) if m.any() and band.any() else 0.0
    return {"fill_box": fill, "inside_frac": inside, "area_img_frac": float(m.mean()),
            "n_cc": float(max(0, n_cc - 1)), "solidity": solidity, "edge_ratio": edge_ratio,
            "lab_contrast": contrast}


def lite_variant(ai: LabelAI, image: np.ndarray, box: list[int], variant: str):
    """Run a single controlled component ablation and restore all global hooks."""
    original_clahe = LabelAI.__dict__["_clahe_enhance"]
    original_rollback = LabelAI.__dict__["_should_rollback_layer2"]
    original_seed_fn = mask_prompts.extract_shape_adaptive_seeds
    rollback_fn = original_rollback.__func__
    if variant == "lite_no_rollback":
        LabelAI._should_rollback_layer2 = staticmethod(lambda *a, **kw: False)
    elif variant == "lite_no_clahe":
        LabelAI._clahe_enhance = staticmethod(lambda im: im)
    elif variant == "lite_single_seed":
        # Historical single interior distance-transform seed, with no topology-aware
        # multi-positive or hole/bay negative anchors.
        def single_seed(region, max_pos=5, max_neg=3, saliency_map=None, roi_mask=None):
            reg = (region > 0).astype(np.uint8)
            if not reg.any():
                return [], [], {}
            dist = cv2.distanceTransform(reg, cv2.DIST_L2, 5)
            _, _, _, pt = cv2.minMaxLoc(dist)
            return [[float(pt[0]), float(pt[1])]], [], {"shape_class": "single_dt"}
        mask_prompts.extract_shape_adaptive_seeds = single_seed
    elif variant in {"lite_rollback_50", "lite_rollback_90"}:
        threshold = 0.50 if variant.endswith("50") else 0.90
        LabelAI._should_rollback_layer2 = staticmethod(
            lambda m1, m2, bad, min_l1_px=16, max_shrink_frac=threshold:
            rollback_fn(m1, m2, bad, min_l1_px=min_l1_px, max_shrink_frac=max_shrink_frac))
    try:
        return ai.segment_cross_domain(image, box, profile="micro_defect")
    finally:
        LabelAI._clahe_enhance = original_clahe
        LabelAI._should_rollback_layer2 = original_rollback
        mask_prompts.extract_shape_adaptive_seeds = original_seed_fn


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="*", default=None,
                        help="Optional exact suite names: VisA Magnetic_Tile MVTec_AD MVTec_AD_sample_300")
    parser.add_argument("--conditions", nargs="*", choices=CONDITIONS, default=list(CONDITIONS))
    parser.add_argument("--max-images", type=int, default=0, help="Debug only; 0 runs every available image")
    parser.add_argument("--resume", action="store_true", help="Skip image-condition keys already in per-image CSV")
    parser.add_argument("--check-data", action="store_true", help="Validate and print dataset coverage without loading models")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out", type=Path, default=None, help="Output directory (default results_v6/stage1)")
    parser.add_argument("--shard", default=None, help="k/n: process only samples whose index mod n equals k")
    parser.add_argument("--skip-ledger", type=Path, nargs="*", default=[],
                        help="Extra completed_image_conditions.jsonl files whose pairs are skipped")
    parser.add_argument("--per-category", type=int, default=0,
                        help="Keep only the first N images of each suite/category (latency subset)")
    args = parser.parse_args()
    global OUT
    if args.out is not None:
        OUT = args.out.resolve()
    samples, coverage = load_samples(set(args.datasets) if args.datasets else None)
    if args.check_data:
        print(json.dumps(coverage, indent=2), flush=True)
        if "MVTec_AD" not in coverage:
            raise SystemExit("Full 15-category MVTec AD is not present")
        return
    if args.max_images:
        samples = samples[:args.max_images]
    if args.per_category:
        seen: Counter = Counter()
        kept = []
        for s in samples:
            key = (s["suite"], s["category"])
            if seen[key] < args.per_category:
                kept.append(s)
                seen[key] += 1
        samples = kept
    if args.shard:
        k, n = (int(x) for x in args.shard.split("/"))
        samples = [s for i, s in enumerate(samples) if i % n == k]
    if not samples:
        raise RuntimeError("No input images found for requested dataset filter")
    if not SAM_CKPT.is_file():
        raise FileNotFoundError(SAM_CKPT)

    image_csv = OUT / "per_image.csv"
    region_csv = OUT / "per_region.csv"
    latency_csv = OUT / "latency_per_region.csv"
    features_csv = OUT / "lite_features.csv"
    ledger = OUT / "completed_image_conditions.jsonl"
    done = set()
    ledgers = ([ledger] if args.resume and ledger.is_file() else []) + [p for p in args.skip_ledger if p.is_file()]
    for lp in ledgers:
        for line in lp.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
                done.add((row["id"], row["condition"]))
            except (ValueError, KeyError):
                continue

    import torch
    # GPU kernels run asynchronously; synchronise around encoder timing so that encoding is not
    # charged to the first prompt call that happens to copy results back to the CPU.
    cuda_sync = torch.cuda.synchronize if torch.cuda.is_available() else (lambda: None)
    ai = LabelAI(model_path=SAM_CKPT, default_domain_mode="agnostic", color_distance="opencv8")
    sam_pred = ai._ensure_predictor()
    if args.max_images:
        print(f"SAM 2.1 predictor initialized on {ai.device}; loading frozen HQ-SAM", flush=True)
    hq_pred = load_hq_model()
    if args.max_images:
        print("Both model predictors initialized; beginning debug run", flush=True)
    run_meta = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(), "seed": args.seed,
        "coverage": coverage, "conditions": args.conditions, "methods": METHODS,
        "box_design": {"pad10": "GT component bounding rectangle with 10% symmetric expansion, minimum 4 px per axis",
                       "pad30": "GT component bounding rectangle with 30% symmetric expansion, minimum 4 px per axis",
                       "pad50": "GT component bounding rectangle with 50% symmetric expansion, minimum 4 px per axis",
                       "jitter": "independent random side expansion 10-45% of defect span and independent center shift 15-35% of span; RNG keyed by image ID"},
        "checkpoint_sha256": {"sam2_1_small": sha256(SAM_CKPT), "hq_sam_vit_b": sha256(HQ_CKPT)},
        "checkpoint_sources": {"sam2_1_small": "repository models/sam2.1_s.pt",
                               "hq_sam_vit_b": "https://huggingface.co/lkeab/hq-sam/resolve/main/sam_hq_vit_b.pth"},
        "software": {"torch": torch.__version__, "cuda": torch.version.cuda,
                     "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
                     "opencv": cv2.__version__, "segment_anything_hq": importlib.metadata.version("segment-anything-hq"),
                     "timm": importlib.metadata.version("timm")},
        "ablation_definitions": {"lite": "default 70% Layer-2 shrink rollback", "lite_no_rollback": "rollback disabled",
                                 "lite_rollback_50": "rollback at >50% shrink", "lite_rollback_90": "rollback at >90% shrink",
                                 "lite_no_clahe": "CLAHE enhancement disabled", "lite_single_seed": "single positive distance-transform seed; no topology-aware or negative anchors"},
        "features_23": ["conf_2l", "layer2", "rollback", "rule_flag", "n_rule_reasons", "fill_box", "inside_frac",
                        "area_img_frac", "n_cc", "solidity", "agree_box", "agree_click", "agree_box_click",
                        "mm_stability", "mm_conf_spread", "conf_box", "conf_click", "sal_in", "sal_out",
                        "sal_enrich", "sal_f1", "lab_contrast", "edge_ratio"],
        "fast_feature_subset": list(FEATURE_FAST),
        "latency_definition": "per-region prompt latency plus per-image encoder time amortized over regions; full23 also includes SAM box/click/multimask auxiliary inference and 23-feature CPU extraction",
        "resume": args.resume, "debug_max_images": args.max_images or None,
        "timing_note": "torch.cuda.synchronize() around SAM 2.1 and HQ-SAM image encoding (added 2026-12-04 for the latency subset run)",
        "shard": args.shard, "per_category": args.per_category or None,
        "skip_ledgers": [str(p) for p in args.skip_ledger],
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "run_metadata.json").write_text(json.dumps(run_meta, indent=2), encoding="utf-8")
    started = time.perf_counter()
    total = len(samples) * len(args.conditions)
    processed = 0
    for si, sample in enumerate(samples, start=1):
        if args.max_images:
            print(f"Loading debug image {sample['id']}", flush=True)
        image = cv2.imread(sample["image_path"])
        gt = _read_mask(Path(sample["mask_path"]))
        if image is None:
            raise ValueError(f"Unreadable image: {sample['image_path']}")
        if image.shape[:2] != gt.shape:
            gt = cv2.resize(gt, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
        h, w = gt.shape
        regions = gt_regions(gt)
        for condition in args.conditions:
            if (sample["id"], condition) in done:
                continue
            boxes, boxmeta = make_boxes(gt, condition, f"{args.seed}:{sample['id']}:{condition}")
            if not boxes:
                continue
            image_masks: dict[str, list[np.ndarray]] = {m: [] for m in METHODS}
            region_rows, latency_rows, feature_rows = [], [], []

            # SAM 2.1 shared image encoding for the box, box+center, and feature baselines.
            baseline = {}
            with ai.lock:
                sam_pred.reset_image()
                cuda_sync()
                t0 = time.perf_counter()
                sam_pred.set_image(image)
                cuda_sync()
                sam_encode_amortized_ms = (time.perf_counter() - t0) * 1000.0 / len(boxes)
                for ri, box in enumerate(boxes):
                    if args.max_images:
                        print(f"  {condition} region {ri+1}/{len(boxes)}: SAM box, click, and multimask", flush=True)
                    x1, y1, x2, y2 = box
                    t0 = time.perf_counter()
                    try:
                        out = sam_call(sam_pred, image, bboxes=[box], multimask_output=False)
                        m_box, c_box = out[0] if out else (np.zeros_like(gt), 0.0)
                        e_box = ""
                    except Exception as exc:
                        m_box, c_box, e_box = np.zeros_like(gt), 0.0, f"{type(exc).__name__}: {exc}"
                    box_ms = (time.perf_counter() - t0) * 1000.0

                    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                    t0 = time.perf_counter()
                    try:
                        out = sam_call(sam_pred, image, bboxes=[box], points=[[cx, cy]], labels=[1], multimask_output=False)
                        m_click, c_click = out[0] if out else (np.zeros_like(gt), 0.0)
                        e_click = ""
                    except Exception as exc:
                        m_click, c_click, e_click = np.zeros_like(gt), 0.0, f"{type(exc).__name__}: {exc}"
                    click_ms = (time.perf_counter() - t0) * 1000.0

                    # Full 23-feature extraction needs prompt disagreement and multimask stability.
                    t0 = time.perf_counter()
                    try:
                        mm_list = sam_call(sam_pred, image, bboxes=[box], multimask_output=True)
                        mm_error = ""
                    except Exception as exc:
                        mm_list, mm_error = [], f"{type(exc).__name__}: {exc}"
                    mm_ms = (time.perf_counter() - t0) * 1000.0
                    baseline[ri] = {"box": m_box, "box_conf": c_box, "box_error": e_box, "box_ms": box_ms,
                                    "click": m_click, "click_conf": c_click, "click_error": e_click,
                                    "click_ms": click_ms, "multimask": mm_list, "multimask_ms": mm_ms,
                                    "multimask_error": mm_error}
                    image_masks["sam_box"].append(m_box)
                    image_masks["sam_box_click"].append(m_click)

                # Frozen HQ-SAM ViT-B shares one RGB image encoding over all boxes.
                if args.max_images:
                    print("  HQ-SAM image encoding and box prompts", flush=True)
                hq_pred.reset_image()
                cuda_sync()
                t0 = time.perf_counter()
                hq_pred.set_image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
                cuda_sync()
                hq_encode_amortized_ms = (time.perf_counter() - t0) * 1000.0 / len(boxes)
                for ri, box in enumerate(boxes):
                    try:
                        m_hq, c_hq, hq_ms = hq_predict(hq_pred, image, box)
                        e_hq = ""
                    except Exception as exc:
                        m_hq, c_hq, hq_ms, e_hq = np.zeros_like(gt), 0.0, (time.perf_counter() - t0) * 1000.0, f"{type(exc).__name__}: {exc}"
                    baseline[ri].update({"hq": m_hq, "hq_conf": c_hq, "hq_error": e_hq, "hq_ms": hq_ms})
                    image_masks["hq_sam_box"].append(m_hq)

            for ri, box in enumerate(boxes):
                    x1, y1, x2, y2 = box
                    region_gt = np.zeros_like(gt)
                    gx1, gy1, gx2, gy2 = regions[ri]
                    region_gt[gy1:gy2, gx1:gx2] = gt[gy1:gy2, gx1:gx2]
                    base = baseline[ri]
                    for method, mask, conf, prompt_ms, enc_ms, error in (
                        ("sam_box", base["box"], base["box_conf"], base["box_ms"], sam_encode_amortized_ms, base["box_error"]),
                        ("sam_box_click", base["click"], base["click_conf"], base["click_ms"], sam_encode_amortized_ms, base["click_error"]),
                        ("hq_sam_box", base["hq"], base["hq_conf"], base["hq_ms"], hq_encode_amortized_ms, base["hq_error"]),
                    ):
                        local_pred = mask[y1:y2, x1:x2]
                        local_gt = region_gt[y1:y2, x1:x2]
                        riou = mask_iou(local_pred, local_gt)
                        region_rows.append({**sample, "condition": condition, "region": ri, "method": method,
                                            "box": json.dumps(box), **boxmeta[ri], "region_iou": riou,
                                            "mask_empty": int(not (mask > 0).any()), "confidence": conf,
                                            "latency_prompt_ms": prompt_ms, "latency_image_encode_amortized_ms": enc_ms,
                                            "latency_total_ms": prompt_ms + enc_ms, "error": error})
                        latency_rows.append({**sample, "condition": condition, "region": ri, "method": method,
                                             "image_encode_ms": enc_ms, "prompt_ms": prompt_ms,
                                             "feature_ms": 0.0, "total_ms": prompt_ms + enc_ms})
                    m_box, c_box, box_ms = base["box"], base["box_conf"], base["box_ms"]
                    m_click, c_click, click_ms = base["click"], base["click_conf"], base["click_ms"]
                    mm_list, mm_ms, mm_error = base["multimask"], base["multimask_ms"], base["multimask_error"]

                    # Lite: method under study, then a controlled no-rollback rerun.
                    t0 = time.perf_counter()
                    try:
                        m_lite, p_lite = ai.segment_cross_domain(image, box, profile="micro_defect")
                        c_lite = float(p_lite.get("quality_score", 0.0))
                        e_lite = ""
                    except Exception as exc:
                        m_lite, p_lite, c_lite = np.zeros_like(gt), {}, 0.0
                        e_lite = f"{type(exc).__name__}: {exc}"
                    lite_ms = (time.perf_counter() - t0) * 1000.0
                    image_masks["lite"].append(m_lite)
                    if args.max_images:
                        print("  Lite and no-rollback ablation", flush=True)
                    t0 = time.perf_counter()
                    try:
                        m_norb, p_norb = lite_variant(ai, image, box, "lite_no_rollback")
                        c_norb, e_norb = float(p_norb.get("quality_score", 0.0)), ""
                    except Exception as exc:
                        m_norb, p_norb, c_norb = np.zeros_like(gt), {}, 0.0
                        e_norb = f"{type(exc).__name__}: {exc}"
                    norb_ms = (time.perf_counter() - t0) * 1000.0
                    image_masks["lite_no_rollback"].append(m_norb)

                    ablation_outputs = {}
                    for variant in ("lite_no_clahe", "lite_single_seed", "lite_rollback_50", "lite_rollback_90"):
                        if args.max_images:
                            print(f"  {variant}", flush=True)
                        ta = time.perf_counter()
                        try:
                            ma, pa = lite_variant(ai, image, box, variant)
                            ca, ea = float(pa.get("quality_score", 0.0)), ""
                        except Exception as exc:
                            ma, pa, ca = np.zeros_like(gt), {}, 0.0
                            ea = f"{type(exc).__name__}: {exc}"
                        elapsed_a = (time.perf_counter() - ta) * 1000.0
                        image_masks[variant].append(ma)
                        ablation_outputs[variant] = (ma, pa, ca, ea, elapsed_a)

                    for method, mask, conf, prompt_ms, error in (
                        ("lite", m_lite, c_lite, lite_ms, e_lite),
                        ("lite_no_rollback", m_norb, c_norb, norb_ms, e_norb),
                        *((variant, vals[0], vals[2], vals[4], vals[3]) for variant, vals in ablation_outputs.items()),
                    ):
                        local_pred = mask[y1:y2, x1:x2]
                        local_gt = region_gt[y1:y2, x1:x2]
                        region_rows.append({**sample, "condition": condition, "region": ri, "method": method,
                                            "box": json.dumps(box), **boxmeta[ri], "region_iou": mask_iou(local_pred, local_gt),
                                            "mask_empty": int(not (mask > 0).any()), "confidence": conf,
                                            "latency_prompt_ms": prompt_ms, "latency_image_encode_amortized_ms": 0.0,
                                            "latency_total_ms": prompt_ms, "error": error})
                        latency_rows.append({**sample, "condition": condition, "region": ri,
                                             "method": "lite_refinement" if method == "lite" else method,
                                             "image_encode_ms": 0.0, "prompt_ms": prompt_ms,
                                             "feature_ms": 0.0, "total_ms": prompt_ms})

                    # Measure genuinely separate feature extraction costs: fast subset has no auxiliary SAM calls;
                    # full23 adds box/click/multimask prompts and computes all 23 listed features.
                    tf = time.perf_counter()
                    fast = fast_subset_features(image, box, m_lite)
                    fast_ms = (time.perf_counter() - tf) * 1000.0
                    tf = time.perf_counter()
                    try:
                        full = region_features(image, box, m_lite, m_box, m_click, mm_list)
                        feature_error = ""
                    except Exception as exc:
                        full = {k: 0.0 for k in ("fill_box", "inside_frac", "area_img_frac", "n_cc", "solidity", "agree_box",
                                                   "agree_click", "agree_box_click", "mm_stability", "mm_conf_spread", "conf_box",
                                                   "conf_click", "sal_in", "sal_out", "sal_enrich", "sal_f1", "lab_contrast", "edge_ratio")}
                        feature_error = f"{type(exc).__name__}: {exc}"
                    full_cpu_ms = (time.perf_counter() - tf) * 1000.0
                    target = np.zeros_like(gt)
                    target[y1:y2, x1:x2] = region_gt[y1:y2, x1:x2]
                    pred_local = np.zeros_like(gt)
                    pred_local[y1:y2, x1:x2] = m_lite[y1:y2, x1:x2]
                    region_y = mask_iou(pred_local, target)
                    frow = {**sample, "condition": condition, "region": ri, "region_iou": region_y,
                            "conf_2l": c_lite, "layer2": int(p_lite.get("layer", 1) == 2),
                            "rollback": int(bool(p_lite.get("rollback_triggered"))),
                            "rule_flag": int(bool(p_lite.get("suspected_background") or p_lite.get("hitl_queued") or not (m_lite > 0).any())),
                            "n_rule_reasons": len(p_lite.get("audit_reasons") or []), "conf_box": c_box, "conf_click": c_click,
                            **full, **{f"fast_{k}": float(v) for k, v in fast.items()}, "fast_feature_ms": fast_ms,
                            "full_feature_cpu_ms": full_cpu_ms, "aux_sam_box_ms": box_ms, "aux_sam_click_ms": click_ms,
                            "aux_sam_multimask_ms": mm_ms, "full23_total_ms": lite_ms + sam_encode_amortized_ms + box_ms + click_ms + mm_ms + full_cpu_ms,
                            "fast_subset_total_ms": lite_ms + fast_ms, "feature_error": feature_error or mm_error}
                    feature_rows.append(frow)
                    latency_rows.extend([
                        {**sample, "condition": condition, "region": ri, "method": "full23_pipeline", "image_encode_ms": sam_encode_amortized_ms,
                         "prompt_ms": lite_ms + box_ms + click_ms + mm_ms, "feature_ms": full_cpu_ms,
                         "total_ms": frow["full23_total_ms"]},
                        {**sample, "condition": condition, "region": ri, "method": "fast_subset_pipeline", "image_encode_ms": 0.0,
                         "prompt_ms": lite_ms, "feature_ms": fast_ms, "total_ms": frow["fast_subset_total_ms"]},
                    ])

            image_rows = []
            for method, masks in image_masks.items():
                combined = union_masks(gt.shape, masks)
                met = compute_mask_metrics(combined, gt)
                image_rows.append({"id": sample["id"], "suite": sample["suite"], "category": sample["category"],
                                   "defect": sample["defect"], "condition": condition, "method": method,
                                   "n_regions": len(boxes), "box_coverage": float(np.mean([m["box_gt_coverage"] for m in boxmeta])),
                                   **met, "pred_empty": int(not (combined > 0).any()),
                                   "failure_iou_lt_0_5": int(met["iou"] < 0.5)})
            append_rows(image_csv, [*IMAGE_FIELDS, "method"], image_rows)
            append_rows(region_csv, REGION_FIELDS, region_rows)
            append_rows(latency_csv, LATENCY_FIELDS, latency_rows)
            append_rows(features_csv, list(dict.fromkeys(k for row in feature_rows for k in row)), feature_rows)
            with ledger.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"id": sample["id"], "condition": condition}) + "\n")
                f.flush()
            processed += 1
            elapsed = time.perf_counter() - started
            print(f"[{processed}/{total}] {sample['suite']} {sample['id']} {condition}; {elapsed/60:.1f} min", flush=True)

    run_meta["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    run_meta["elapsed_seconds_this_invocation"] = time.perf_counter() - started
    run_meta["processed_image_conditions_this_invocation"] = processed
    (OUT / "run_metadata.json").write_text(json.dumps(run_meta, indent=2), encoding="utf-8")
    print(f"Saved results to {OUT}", flush=True)


if __name__ == "__main__":
    main()
