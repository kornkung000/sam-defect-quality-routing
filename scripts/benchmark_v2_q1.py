"""Benchmark v2 (Q1 revision) for 2labelai.

Fixes the methodological gaps of benchmark_2labelai_research.py:
  * every quality number is measured against the human GT mask (no self-referential "clean pass");
  * per-image results are saved (CSV/JSON) so statistics can be recomputed;
  * prompts: Setting A = one coarse box per defect region (simulated human box, stated explicitly),
             Setting B = fully automatic boxes from a detector trained on a small human-labelled seed split;
  * stronger baselines (SAM multimask-best, larger SAM, GrabCut), component ablations
    (no rollback, no CLAHE, legacy single-point seeding), rollback-threshold and box-padding sensitivity;
  * downstream YOLO11n-seg utility with a realistic seed/pool/test protocol and 3 training seeds.

Phases:  python scripts/benchmark_v2_q1.py --phase cross|auto|all
Outputs: test-results/v2/*.json|csv  (analysis: scripts/analyze_v2_q1.py)
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import shutil
import sys
import time
from pathlib import Path

os.environ["YOLO_AUTOINSTALL"] = "false"

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_ROOT = REPO_ROOT.parent / "industrial_benchmark"
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import mask_prompts  # noqa: E402
from label_ai import LabelAI  # noqa: E402
from mask_prompts import audit_mask_background  # noqa: E402
from benchmark_2labelai_research import (  # noqa: E402
    compute_mask_metrics,
    load_industrial_dataset,
    _mask_to_yolo_seg_lines,
)

OUT_DIR = REPO_ROOT / "test-results" / "v2"
SAM_CKPT = REPO_ROOT / "models" / "sam2.1_s.pt"
YOLO_SEG_CKPT = REPO_ROOT / "models" / "yolo11n-seg.pt"
PROFILE = "micro_defect"
ROLLBACK_SWEEP = (0.50, 0.60, 0.70, 0.80, 0.90)


# ----------------------------------------------------------------------------- helpers
def gt_regions(gt: np.ndarray, merge_px: int = 15, min_area: int = 10):
    """Split the GT mask into defect regions (nearby fragments merged), one coarse box per region."""
    g = (gt > 0).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * merge_px + 1, 2 * merge_px + 1))
    merged = cv2.dilate(g, k)
    n, cc = cv2.connectedComponents(merged)
    regs = []
    for i in range(1, n):
        part = (cc == i) & (g > 0)
        if int(part.sum()) < min_area:
            continue
        ys, xs = np.where(part)
        regs.append((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))
    if not regs and g.any():
        ys, xs = np.where(g > 0)
        regs.append((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))
    return regs


def pad_box(b, w, h, pad_frac=0.35, min_pad=24):
    x1, y1, x2, y2 = b
    bw, bh = max(1, x2 - x1), max(1, y2 - y1)
    px, py = max(min_pad, int(bw * pad_frac)), max(min_pad, int(bh * pad_frac))
    return [max(0, x1 - px), max(0, y1 - py), min(w, x2 + px), min(h, y2 + py)]


def sam_call(pred, img, **kw):
    """Run the shared SAM predictor; returns list of (mask_uint8, conf)."""
    r = pred(**kw)[0]
    out = []
    if r.masks is None or len(r.masks.data) == 0:
        return out
    for i in range(len(r.masks.data)):
        m = (r.masks.data[i].cpu().numpy() > 0.5).astype(np.uint8) * 255
        if m.shape != img.shape[:2]:
            m = cv2.resize(m, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        c = float(r.boxes.conf[i].cpu()) if r.boxes is not None and len(r.boxes.conf) > i else 0.5
        out.append((m, c))
    return out


def grabcut_box(img, box, iters=3):
    h, w = img.shape[:2]
    x1, y1, x2, y2 = box
    if x2 - x1 < 3 or y2 - y1 < 3:
        return np.zeros((h, w), np.uint8)
    pad = 16
    cx1, cy1, cx2, cy2 = max(0, x1 - pad), max(0, y1 - pad), min(w, x2 + pad), min(h, y2 + pad)
    crop = img[cy1:cy2, cx1:cx2]
    m = np.zeros(crop.shape[:2], np.uint8)
    rect = (x1 - cx1, y1 - cy1, max(2, x2 - x1), max(2, y2 - y1))
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(crop, m, rect, bgd, fgd, iters, cv2.GC_INIT_WITH_RECT)
    except cv2.error:
        return np.zeros((h, w), np.uint8)
    fg = np.where((m == cv2.GC_FGD) | (m == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    full = np.zeros((h, w), np.uint8)
    full[cy1:cy2, cx1:cx2] = fg
    return full


def _legacy_single_point_seeds(region, max_pos=5, max_neg=3, saliency_map=None, roi_mask=None):
    """Ablation: replace shape-adaptive seeding with the legacy ellipse-closing + DIST_L2 single peak."""
    reg = (region > 0).astype(np.uint8)
    if not reg.any():
        return [], [], {}
    reg = cv2.morphologyEx(reg, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    dist = cv2.distanceTransform(reg, cv2.DIST_L2, 5)
    _, _, _, pt = cv2.minMaxLoc(dist)
    return [[float(pt[0]), float(pt[1])]], [], {"shape_class": "legacy"}


class RollbackRecorder:
    """Captures (M_L1, M_L2, geo_bad) at the rollback decision so any threshold can be applied offline."""

    def __init__(self):
        self.rec = None

    def __call__(self, layer1_mask, layer2_mask, layer1_geo_bad, min_l1_px=16, max_shrink_frac=0.70):
        self.rec = (np.asarray(layer1_mask > 0).copy(), np.asarray(layer2_mask > 0).copy(), bool(layer1_geo_bad))
        return False


def run_2labelai_recorded(ai: LabelAI, img, box, recorder: RollbackRecorder):
    """One 2labelai pass with rollback disabled but recorded. Returns dict of variant masks + flags."""
    recorder.rec = None
    m_nrb, prov = ai.segment_cross_domain(img, box, profile=PROFILE)
    flag_nrb = bool(prov.get("suspected_background") or prov.get("hitl_queued") or cv2.countNonZero(m_nrb) == 0)
    out = {"no_rollback": (m_nrb, flag_nrb, float(prov.get("quality_score", 0.0))), "layer": prov.get("layer", 1)}
    rec = recorder.rec
    for t in ROLLBACK_SWEEP:
        key = f"rb{int(t * 100)}"
        if rec is None:
            out[key] = (m_nrb, flag_nrb, out["no_rollback"][2], False)
            continue
        m1, m2, geo_bad = rec
        l1, l2 = int(m1.sum()), int(m2.sum())
        fire = (not geo_bad) and l1 >= 16 and l2 < (1.0 - t) * l1
        if fire:
            out[key] = (m1.astype(np.uint8) * 255, True, out["no_rollback"][2], True)
        else:
            out[key] = (m_nrb, flag_nrb, out["no_rollback"][2], False)
    return out


def union_masks(shape, masks):
    u = np.zeros(shape, np.uint8)
    for m in masks:
        u = np.maximum(u, (m > 0).astype(np.uint8) * 255)
    return u


# ----------------------------------------------------------------------------- Setting A
def phase_cross(ai: LabelAI, limit=None):
    """Setting A: one coarse (padded) box per GT defect region, all methods share the same boxes."""
    samples = load_industrial_dataset()
    if limit:
        samples = samples[:limit]
    pred = ai._ensure_predictor()
    recorder = RollbackRecorder()
    orig_rb = LabelAI.__dict__["_should_rollback_layer2"]
    orig_clahe = LabelAI.__dict__["_clahe_enhance"]
    orig_seed = mask_prompts.extract_shape_adaptive_seeds

    big_sam = None
    for name in ("sam2.1_l.pt", "sam2.1_b.pt"):
        p = REPO_ROOT / "models" / name
        if p.exists():
            from ultralytics import SAM
            big_sam = (name.replace(".pt", ""), SAM(str(p)))
            break

    rows = []
    t_start = time.time()
    for idx, s in enumerate(samples):
        img = cv2.imread(s["image_path"])
        gt = (cv2.imread(s["mask_path"], cv2.IMREAD_GRAYSCALE) > 0).astype(np.uint8) * 255
        if img is None:
            continue
        h, w = gt.shape
        regs = gt_regions(gt)
        res = {}  # method -> dict(masks=[], flags=[], confs=[], ms=float)

        def add(method, mask, flag=None, conf=None, ms=0.0):
            d = res.setdefault(method, {"masks": [], "flags": [], "confs": [], "ms": 0.0})
            d["masks"].append(mask)
            if flag is not None:
                d["flags"].append(bool(flag))
            if conf is not None:
                d["confs"].append(float(conf))
            d["ms"] += ms

        for pad_frac in (0.35, 0.10, 0.60):
            tag = "" if pad_frac == 0.35 else f"@pad{int(pad_frac * 100)}"
            boxes = [pad_box(b, w, h, pad_frac=pad_frac, min_pad=24 if pad_frac >= 0.35 else 6) for b in regs]
            with ai.lock:
                pred.reset_image()
                t0 = time.perf_counter()
                pred.set_image(img)
                enc_ms = (time.perf_counter() - t0) * 1000.0
                for bi, box in enumerate(boxes):
                    t0 = time.perf_counter()
                    o = sam_call(pred, img, bboxes=[box], multimask_output=False)
                    ms = (time.perf_counter() - t0) * 1000.0 + (enc_ms if bi == 0 else 0.0)
                    m, c = o[0] if o else (np.zeros((h, w), np.uint8), 0.0)
                    bad, _, _ = audit_mask_background(img, m, detector_boxes=[box], profile=PROFILE)
                    add("sam_box" + tag, m, bad, c, ms)
                    cx, cy = (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0
                    t0 = time.perf_counter()
                    o = sam_call(pred, img, bboxes=[box], points=[[cx, cy]], labels=[1], multimask_output=False)
                    m, c = o[0] if o else (np.zeros((h, w), np.uint8), 0.0)
                    bad, _, _ = audit_mask_background(img, m, detector_boxes=[box], profile=PROFILE)
                    add("sam_click" + tag, m, bad, c, (time.perf_counter() - t0) * 1000.0)
                    if not tag:
                        t0 = time.perf_counter()
                        o = sam_call(pred, img, bboxes=[box], multimask_output=True)
                        if o:
                            m, c = max(o, key=lambda z: z[1])
                        else:
                            m, c = np.zeros((h, w), np.uint8), 0.0
                        bad, _, _ = audit_mask_background(img, m, detector_boxes=[box], profile=PROFILE)
                        add("sam_multimask", m, bad, c, (time.perf_counter() - t0) * 1000.0)

            for box in boxes:
                # full 2labelai (rollback recorded -> no_rollback + threshold sweep)
                LabelAI._should_rollback_layer2 = staticmethod(recorder)
                try:
                    t0 = time.perf_counter()
                    v = run_2labelai_recorded(ai, img, box, recorder)
                    ms = (time.perf_counter() - t0) * 1000.0
                finally:
                    LabelAI._should_rollback_layer2 = orig_rb
                if not tag:
                    m, f, c = v["no_rollback"]
                    add("2labelai_norb", m, f, c, ms)
                    for t in ROLLBACK_SWEEP:
                        m, f, c, fired = v[f"rb{int(t * 100)}"]
                        add(f"2labelai_rb{int(t * 100)}", m, f, c, ms)
                        if t == 0.70:
                            res["2labelai_rb70"].setdefault("rollbacks", 0)
                            res["2labelai_rb70"]["rollbacks"] += int(fired)
                            res["2labelai_rb70"].setdefault("layer2", 0)
                            res["2labelai_rb70"]["layer2"] += int(v["layer"] == 2)
                else:
                    m, f, c, _ = v["rb70"]
                    add("2labelai" + tag, m, f, c, ms)

            if tag:
                continue
            # ablations + extra baselines (default padding only)
            for box in boxes:
                LabelAI._clahe_enhance = staticmethod(lambda image: image)
                LabelAI._should_rollback_layer2 = staticmethod(recorder)
                try:
                    v = run_2labelai_recorded(ai, img, box, recorder)
                finally:
                    LabelAI._clahe_enhance = orig_clahe
                    LabelAI._should_rollback_layer2 = orig_rb
                m, f, c, _ = v["rb70"]
                add("abl_no_clahe", m, f, c)

                mask_prompts.extract_shape_adaptive_seeds = _legacy_single_point_seeds
                LabelAI._should_rollback_layer2 = staticmethod(recorder)
                try:
                    v = run_2labelai_recorded(ai, img, box, recorder)
                finally:
                    mask_prompts.extract_shape_adaptive_seeds = orig_seed
                    LabelAI._should_rollback_layer2 = orig_rb
                m, f, c, _ = v["rb70"]
                add("abl_legacy_seed", m, f, c)

                t0 = time.perf_counter()
                add("grabcut", grabcut_box(img, box), None, None, (time.perf_counter() - t0) * 1000.0)

                if big_sam is not None:
                    t0 = time.perf_counter()
                    r = big_sam[1].predict(img, bboxes=[box], verbose=False, save=False)[0]
                    if r.masks is not None and len(r.masks.data):
                        m = (r.masks.data[0].cpu().numpy() > 0.5).astype(np.uint8) * 255
                        if m.shape != (h, w):
                            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
                    else:
                        m = np.zeros((h, w), np.uint8)
                    add(big_sam[0] + "_box", m, None, None, (time.perf_counter() - t0) * 1000.0)

        for method, d in res.items():
            u = union_masks((h, w), d["masks"])
            met = compute_mask_metrics(u, gt)
            rows.append({
                "id": s["id"], "suite": s["suite"], "category": s["category"], "method": method,
                "n_regions": len(regs), "gt_area_frac": round(float((gt > 0).mean()), 6),
                "iou": round(met["iou"], 5), "dice": round(met["dice"], 5), "bf1": round(met["bf1"], 5),
                "pred_empty": int(cv2.countNonZero(u) == 0),
                "flagged": int(any(d["flags"])) if d["flags"] else "",
                "conf_min": round(min(d["confs"]), 4) if d["confs"] else "",
                "ms": round(d["ms"], 2),
                "rollbacks": d.get("rollbacks", ""), "layer2_regions": d.get("layer2", ""),
            })
        if (idx + 1) % 25 == 0:
            el = time.time() - t_start
            print(f"[A] {idx + 1}/{len(samples)}  {el / 60:.1f} min elapsed", flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_csv(OUT_DIR / "settingA_per_image.csv", rows)
    print(f"[A] saved {len(rows)} rows", flush=True)


# ----------------------------------------------------------------------------- Setting B + downstream
def split_seed_pool_test(samples, seed=42):
    rng = random.Random(seed)
    by_cat = {}
    for s in samples:
        by_cat.setdefault(s["category"], []).append(s)
    seed_train, seed_val, pool, test = [], [], [], []
    for cat, lst in sorted(by_cat.items()):
        lst = list(lst)
        rng.shuffle(lst)
        n_test = max(2, round(len(lst) * 0.20))
        n_seed = max(2, round(len(lst) * 0.20))
        test += lst[:n_test]
        seed_candidates = lst[n_test:n_test + n_seed]
        n_val = max(1, round(len(seed_candidates) * 0.20))
        seed_val += seed_candidates[:n_val]
        seed_train += seed_candidates[n_val:]
        pool += lst[n_test + n_seed:]
    return seed_train, seed_val, pool, test


def write_yolo_split(root: Path, split: str, items, masks_by_id):
    (root / "images" / split).mkdir(parents=True, exist_ok=True)
    (root / "labels" / split).mkdir(parents=True, exist_ok=True)
    for it in items:
        dst = root / "images" / split / (it["id"] + Path(it["image_path"]).suffix)
        if not dst.exists():
            shutil.copy2(it["image_path"], dst)
        m = masks_by_id[it["id"]]
        (root / "labels" / split / f"{it['id']}.txt").write_text("\n".join(_mask_to_yolo_seg_lines(m)), encoding="utf-8")


def train_eval_yolo(data_root: Path, train_items, val_items, test_yaml: Path, run_name, seed, epochs, imgsz, work):
    from ultralytics import YOLO
    yaml = data_root / "data.yaml"
    yaml.write_text(f"path: {data_root.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: defect\n", encoding="utf-8")
    t0 = time.perf_counter()
    model = YOLO(str(YOLO_SEG_CKPT))
    model.train(data=str(yaml), epochs=epochs, imgsz=imgsz, batch=16, seed=seed, deterministic=True,
                project=str(work / "runs"), name=run_name, exist_ok=True, verbose=False, workers=0, plots=False)
    train_sec = time.perf_counter() - t0
    wdir = work / "runs" / run_name / "weights"
    best = wdir / "best.pt" if (wdir / "best.pt").exists() else wdir / "last.pt"
    ev = YOLO(str(best)).val(data=str(test_yaml), split="test", imgsz=imgsz, batch=16, verbose=False, workers=0, plots=False)
    return {"train_sec": round(train_sec, 1), "seg_map50": round(float(ev.seg.map50), 4),
            "seg_map50_95": round(float(ev.seg.map), 4), "box_map50": round(float(ev.box.map50), 4)}, best


def phase_auto(ai: LabelAI, epochs=30, imgsz=512, seeds=(0, 1, 2), det_epochs=60, run_downstream=True):
    from ultralytics import YOLO
    import datetime
    import platform
    import torch

    samples = load_industrial_dataset()
    seed_train, seed_val, pool, test = split_seed_pool_test(samples)
    print(f"[B] seed_train={len(seed_train)} seed_val={len(seed_val)} pool={len(pool)} test={len(test)}", flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    run_id = datetime.datetime.now().strftime("auto_%Y%m%d_%H%M%S")
    work = OUT_DIR / f"{run_id}_work"
    work.mkdir(parents=True)
    split_manifest = {
        "seed_train": [s["id"] for s in seed_train], "seed_val": [s["id"] for s in seed_val],
        "pool": [s["id"] for s in pool], "test": [s["id"] for s in test], "work_dir": str(work),
    }
    (OUT_DIR / "settingB_splits.json").write_text(json.dumps(split_manifest, indent=1), encoding="utf-8")
    metadata = {
        "run_id": run_id,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "seed": 42,
        "training_seeds": list(seeds) if run_downstream else [],
        "detector_epochs": det_epochs,
        "downstream_epochs": epochs if run_downstream else None,
        "downstream_skipped": not run_downstream,
        "image_size": imgsz,
        "split_counts": {"seed_train": len(seed_train), "seed_val": len(seed_val), "pool": len(pool), "test": len(test)},
    }
    (OUT_DIR / f"{run_id}_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    gts = {s["id"]: (cv2.imread(s["mask_path"], cv2.IMREAD_GRAYSCALE) > 0).astype(np.uint8) * 255 for s in samples}

    # shared human-GT test split
    test_root = work / "human_test"
    write_yolo_split(test_root, "test", test, gts)
    test_yaml = work / "test.yaml"
    test_yaml.write_text(f"path: {test_root.as_posix()}\ntrain: images/test\nval: images/test\ntest: images/test\nnames:\n  0: defect\n", encoding="utf-8")

    # 1) seed detector/segmenter trained only on seed_train and selected on disjoint seed_val.
    det_root = work / "seed_detector"
    write_yolo_split(det_root, "train", seed_train, gts)
    write_yolo_split(det_root, "val", seed_val, gts)
    yaml = det_root / "data.yaml"
    yaml.write_text(f"path: {det_root.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: defect\n", encoding="utf-8")
    YOLO(str(YOLO_SEG_CKPT)).train(data=str(yaml), epochs=det_epochs, imgsz=imgsz, batch=16, seed=0, deterministic=True,
                                   project=str(work / "runs"), name="seed_detector", exist_ok=True, verbose=False, workers=0, plots=False)
    det_dir = work / "runs" / "seed_detector" / "weights"
    det_ckpt = det_dir / "best.pt" if (det_dir / "best.pt").exists() else det_dir / "last.pt"
    det = YOLO(str(det_ckpt))

    # Separate, deterministic nominal-image diagnostic. These images are never used
    # for model fitting or threshold selection; this is not a blind external test.
    free_img_dir = BENCH_ROOT / "magnetic_tile_raw" / "Magnetic-tile-defect-datasets.-master" / "MT_Free" / "Imgs"
    free_paths = sorted(free_img_dir.glob("*.jpg"))
    normal_rng = random.Random(42)
    normal_paths = sorted(normal_rng.sample(free_paths, min(120, len(free_paths)))) if free_paths else []
    normal_rows = []
    pred = ai._ensure_predictor()
    recorder = RollbackRecorder()
    orig_rb = LabelAI.__dict__["_should_rollback_layer2"]
    for idx, image_path in enumerate(normal_paths):
        img = cv2.imread(str(image_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        r = det.predict(img, conf=0.25, imgsz=imgsz, max_det=10, verbose=False, save=False)[0]
        dboxes = []
        ymask = np.zeros((h, w), np.uint8)
        if r.boxes is not None and len(r.boxes):
            for b in r.boxes.xyxy.cpu().numpy():
                dboxes.append(pad_box([int(b[0]), int(b[1]), int(np.ceil(b[2])), int(np.ceil(b[3]))], w, h, 0.15, 8))
            if r.masks is not None:
                for mm in r.masks.data.cpu().numpy():
                    mm = cv2.resize((mm > 0.5).astype(np.uint8) * 255, (w, h), interpolation=cv2.INTER_NEAREST)
                    ymask = np.maximum(ymask, mm)
        sam_masks, label_masks, label_flags = [], [], []
        with ai.lock:
            pred.reset_image()
            pred.set_image(img)
            for box in dboxes:
                o = sam_call(pred, img, bboxes=[box], multimask_output=False)
                sam_masks.append(o[0][0] if o else np.zeros((h, w), np.uint8))
        for box in dboxes:
            LabelAI._should_rollback_layer2 = staticmethod(recorder)
            try:
                v = run_2labelai_recorded(ai, img, box, recorder)
            finally:
                LabelAI._should_rollback_layer2 = orig_rb
            label_masks.append(v["rb70"][0])
            label_flags.append(bool(v["rb70"][1]))
        masks = {
            "auto_yolo": ymask,
            "auto_sam_box": union_masks((h, w), sam_masks),
            "auto_2labelai": union_masks((h, w), label_masks),
        }
        for method, mask in masks.items():
            normal_rows.append({
                "id": image_path.stem, "suite": "Magnetic_Tile", "category": "MT_Free",
                "method": method, "pred_nonempty": int(cv2.countNonZero(mask) > 0),
                "pred_area_fraction": round(float(cv2.countNonZero(mask) / (h * w)), 7),
                "n_det_boxes": len(dboxes),
                "review_flag": int(not dboxes or any(label_flags)) if method == "auto_2labelai" else "",
            })
        if (idx + 1) % 25 == 0:
            print(f"[B-normal] evaluated {idx + 1}/{len(normal_paths)}", flush=True)
    if normal_rows:
        write_csv(OUT_DIR / "settingB_normal_diagnostic.csv", normal_rows)

    recorder = RollbackRecorder()
    orig_rb = LabelAI.__dict__["_should_rollback_layer2"]
    labels = {k: {} for k in ("auto_yolo", "auto_sam_box", "auto_2labelai", "box_sam", "box_2labelai")}
    quality_rows = []
    for idx, s in enumerate(pool + test):
        img = cv2.imread(s["image_path"])
        gt = gts[s["id"]]
        h, w = gt.shape
        r = det.predict(img, conf=0.25, imgsz=imgsz, max_det=10, verbose=False, save=False)[0]
        dboxes, ymask = [], np.zeros((h, w), np.uint8)
        if r.boxes is not None and len(r.boxes):
            for b in r.boxes.xyxy.cpu().numpy():
                dboxes.append(pad_box([int(b[0]), int(b[1]), int(np.ceil(b[2])), int(np.ceil(b[3]))], w, h, 0.15, 8))
            if r.masks is not None:
                for mm in r.masks.data.cpu().numpy():
                    mm = cv2.resize((mm > 0.5).astype(np.uint8) * 255, (w, h), interpolation=cv2.INTER_NEAREST)
                    ymask = np.maximum(ymask, mm)
        hboxes = [pad_box(b, w, h, 0.35, 24) for b in gt_regions(gt)]
        out = {"auto_yolo": ymask}
        out_flags = {}
        for key, boxes in (("auto", dboxes), ("box", hboxes)):
            sam_ms, l2_ms, l2_flags = [], [], []
            with ai.lock:
                pred.reset_image()
                pred.set_image(img)
                for b in boxes:
                    o = sam_call(pred, img, bboxes=[b], multimask_output=False)
                    sam_ms.append(o[0][0] if o else np.zeros((h, w), np.uint8))
            for b in boxes:
                LabelAI._should_rollback_layer2 = staticmethod(recorder)
                try:
                    v = run_2labelai_recorded(ai, img, b, recorder)
                finally:
                    LabelAI._should_rollback_layer2 = orig_rb
                l2_ms.append(v["rb70"][0])
                l2_flags.append(bool(v["rb70"][1]))
            out[f"{key}_sam_box" if key == "auto" else "box_sam"] = union_masks((h, w), sam_ms)
            out[f"{key}_2labelai"] = union_masks((h, w), l2_ms)
            out_flags[f"{key}_2labelai" if key == "auto" else "box_2labelai"] = int(not boxes or any(l2_flags))
        split = "pool" if idx < len(pool) else "test"
        for k, m in out.items():
            if split == "pool":
                labels[k][s["id"]] = m
            met = compute_mask_metrics(m, gt)
            quality_rows.append({"id": s["id"], "split": split, "suite": s["suite"], "category": s["category"],
                                 "method": k, "iou": round(met["iou"], 5), "dice": round(met["dice"], 5),
                                 "bf1": round(met["bf1"], 5), "pred_empty": int(cv2.countNonZero(m) == 0),
                                 "audit_flag": out_flags.get(k, ""),
                                 "n_det_boxes": len(dboxes)})
        if (idx + 1) % 50 == 0:
            print(f"[B] labelled {idx + 1}/{len(pool) + len(test)}", flush=True)
    write_csv(OUT_DIR / "settingB_label_quality.csv", quality_rows)

    if not run_downstream:
        print("[B] downstream training skipped by request; detector-guided mask and nominal-image diagnostics are saved.", flush=True)
        return

    # 2) downstream: train YOLO11n-seg on seed(human) + pool(arm labels), evaluate on human-GT test
    arms = {"seed_only": None, "auto_yolo": "auto_yolo", "auto_sam_box": "auto_sam_box", "auto_2labelai": "auto_2labelai",
            "box_sam": "box_sam", "box_2labelai": "box_2labelai", "human_full": "human"}
    results = []
    for arm, key in arms.items():
        root = work / f"arm_{arm}"
        train_items = list(seed_train)
        mb = dict(gts)
        if key is not None:
            train_items += pool
            if key != "human":
                mb.update(labels[key])
        write_yolo_split(root, "train", train_items, mb)
        write_yolo_split(root, "val", seed_val, gts)
        for sd in seeds:
            met, _ = train_eval_yolo(root, train_items, seed_val, test_yaml, f"{arm}_s{sd}", sd, epochs, imgsz, work)
            met.update({"arm": arm, "seed": sd, "n_train": len(train_items)})
            results.append(met)
            print(f"[B] {arm} seed{sd}: {met}", flush=True)
            write_csv(OUT_DIR / "settingB_downstream.csv", results)
def write_csv(path: Path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=keys)
        wr.writeheader()
        wr.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["cross", "auto", "all"], default="all")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--skip-downstream", action="store_true", help="Only measure seed-detector masks and the nominal-image diagnostic")
    args = ap.parse_args()
    import torch
    print(f"torch {torch.__version__} cuda={torch.cuda.is_available()}", flush=True)
    ai = LabelAI(model_path=SAM_CKPT, default_domain_mode="agnostic")
    if args.phase in ("cross", "all"):
        phase_cross(ai, limit=args.limit)
    if args.phase in ("auto", "all"):
        phase_auto(ai, epochs=args.epochs, seeds=tuple(range(args.seeds)), run_downstream=not args.skip_downstream)


if __name__ == "__main__":
    main()
