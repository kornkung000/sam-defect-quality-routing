"""Reproducible 4-dimension research benchmark suite for Unified Domain-Adaptive 2labelai.

Evaluates all benchmarks against Independent Pixel-Level Human Ground Truth on RTX 4080 GPU:
  Phase 1 (`cross`): 3 Core Competitors + Layer-2 Rollback Guard Ablation on MVTec (300) + Magnetic Tile (388) [N=688]
  Phase 2 (`shape`): Multi-Shape & Topology Generalization across 4 shapes (Circular, Rectangular, Triangular, Concave/Hollow)
  Phase 3 (`downstream`): Downstream YOLO11n-seg training utility on N=550 auto-labeled vs N=138 held-out Human GT test split
  Phase 4 (`hitl`): HITL Time-Motion & Labor Reduction bottleneck analysis derived from measured latency & queue rates
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import random
import shutil
import statistics
import sys
import time

os.environ["YOLO_AUTOINSTALL"] = "false"

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
WORK_ROOT = REPO_ROOT.parent
BENCH_ROOT = WORK_ROOT / "industrial_benchmark"
RESULTS_JSON = REPO_ROOT / "test-results" / "2labelai_research_benchmarks.json"
SAM_CKPT = REPO_ROOT / "models" / "sam2.1_s.pt"
YOLO_CKPT = REPO_ROOT / "models" / "yolo11n-seg.pt"

sys.path.insert(0, str(REPO_ROOT))
from label_ai import LabelAI  # noqa: E402
from mask_prompts import (  # noqa: E402
    _saliency_otsu_threshold,
    audit_mask_background,
    compute_saliency_map,
    profile_component_shape,
)


def compute_mask_metrics(pred_mask: np.ndarray, gt_mask: np.ndarray) -> dict:
    """Compute IoU, Dice, Boundary F1 (BF1), and Corner Preservation Rate (CPR) against Human GT."""
    p = pred_mask > 0
    g = gt_mask > 0
    p_area = int(p.sum())
    g_area = int(g.sum())
    inter = int((p & g).sum())
    union = int((p | g).sum())
    iou = float(inter / union) if union > 0 else 0.0
    dice = float((2.0 * inter) / (p_area + g_area)) if (p_area + g_area) > 0 else 0.0

    if p_area == 0 or g_area == 0:
        return {"iou": iou, "dice": dice, "bf1": 0.0, "cpr": 0.0}

    h, w = g.shape
    tol = max(2.0, 0.012 * min(h, w))
    g_u8 = g.astype(np.uint8)
    p_u8 = p.astype(np.uint8)
    b_gt = cv2.morphologyEx(g_u8, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    b_pr = cv2.morphologyEx(p_u8, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))

    n_gt_b = int(b_gt.sum())
    n_pr_b = int(b_pr.sum())
    if n_gt_b > 0 and n_pr_b > 0:
        dt_pr = cv2.distanceTransform((1 - b_pr).astype(np.uint8), cv2.DIST_L2, 3)
        dt_gt = cv2.distanceTransform((1 - b_gt).astype(np.uint8), cv2.DIST_L2, 3)
        b_prec = float((dt_gt[b_pr > 0] <= tol).mean())
        b_rec = float((dt_pr[b_gt > 0] <= tol).mean())
        bf1 = float((2.0 * b_prec * b_rec) / (b_prec + b_rec)) if (b_prec + b_rec) > 0 else 0.0
    else:
        bf1 = 0.0

    # Corner Preservation Rate (CPR): recall inside local patches centered on GT polygon vertices
    cnts, _ = cv2.findContours(g_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if cnts:
        main_cnt = max(cnts, key=cv2.contourArea)
        peri = max(1.0, float(cv2.arcLength(main_cnt, True)))
        verts = cv2.approxPolyDP(main_cnt, 0.025 * peri, True).reshape(-1, 2)
        if len(verts) >= 3:
            bx, by, bw, bh = cv2.boundingRect(main_cnt)
            rad = max(5, int(round(0.06 * min(bw, bh))))
            preserved = 0
            recalls = []
            for vx, vy in verts:
                x0, x1 = max(0, int(vx) - rad), min(w, int(vx) + rad + 1)
                y0, y1 = max(0, int(vy) - rad), min(h, int(vy) + rad + 1)
                g_patch = g[y0:y1, x0:x1]
                p_patch = p[y0:y1, x0:x1]
                gp_sum = int(g_patch.sum())
                if gp_sum == 0:
                    continue
                v_rec = float((g_patch & p_patch).sum() / gp_sum)
                recalls.append(v_rec)
                if v_rec >= 0.70:
                    preserved += 1
            cpr = float(preserved / len(recalls)) if recalls else iou
        else:
            cpr = iou
    else:
        cpr = iou

    return {"iou": iou, "dice": dice, "bf1": bf1, "cpr": cpr}


def load_industrial_dataset():
    """Load N=688 Independent Human GT samples (MVTec 300 + Magnetic Tile 388)."""
    samples = []
    # MVTec AD Stratified 300
    mv_root = BENCH_ROOT / "mvtec_stratified_300"
    mv_manifest = json.loads((mv_root / "manifest.json").read_text(encoding="utf-8"))
    for row in mv_manifest:
        samples.append({
            "id": f"mvtec_{row['id']}",
            "suite": "MVTec_AD",
            "category": row["category"],
            "defect": row["defect"],
            "image_path": str(mv_root / row["image"]),
            "mask_path": str(mv_root / row["mask"]),
        })

    # Magnetic Tile 388 defective samples with non-empty Human GT masks
    mt_root = BENCH_ROOT / "magnetic_tile_raw" / "Magnetic-tile-defect-datasets.-master"
    for sub in sorted(mt_root.iterdir()):
        if not sub.is_dir() or sub.name == "MT_Free":
            continue
        for img_path in sorted((sub / "Imgs").glob("*.jpg")):
            mask_path = img_path.with_suffix(".png")
            if not mask_path.exists():
                continue
            m = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if m is None or not (m > 0).any():
                continue
            samples.append({
                "id": f"mt_{sub.name}_{img_path.stem}",
                "suite": "Magnetic_Tile",
                "category": sub.name,
                "defect": sub.name,
                "image_path": str(img_path),
                "mask_path": str(mask_path),
            })
    return samples


def build_coarse_roi_box(gt_mask: np.ndarray, pad_frac=0.35, min_pad=24) -> list[int]:
    """Create a realistic coarse detector ROI box around GT with surrounding background context."""
    h, w = gt_mask.shape[:2]
    ys, xs = np.where(gt_mask > 0)
    if len(xs) == 0:
        return [0, 0, w, h]
    x1, x2 = int(xs.min()), int(xs.max()) + 1
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    bw, bh = max(1, x2 - x1), max(1, y2 - y1)
    pad_x = max(min_pad, int(bw * pad_frac))
    pad_y = max(min_pad, int(bh * pad_frac))
    return [
        max(0, x1 - pad_x),
        max(0, y1 - pad_y),
        min(w, x2 + pad_x),
        min(h, y2 + pad_y),
    ]


def _predict_single(pred, image_set, bbox=None, points=None, labels=None):
    """Run SAM 2.1 predictor on already-encoded image with single mask & timing."""
    t0 = time.perf_counter()
    kw = {"multimask_output": False}
    if bbox is not None:
        kw["bboxes"] = [bbox]
    if points is not None:
        kw["points"] = [points]
        kw["labels"] = [labels]
    r = pred(**kw)[0]
    elapsed = (time.perf_counter() - t0) * 1000.0
    if r.masks is None or len(r.masks.data) == 0:
        return np.zeros(image_set.shape[:2], np.uint8), 0.0, elapsed
    m = (r.masks.data[0].cpu().numpy() > 0.5).astype(np.uint8) * 255
    if m.shape != image_set.shape[:2]:
        m = cv2.resize(m, (image_set.shape[1], image_set.shape[0]), interpolation=cv2.INTER_NEAREST)
    conf = float(r.boxes.conf[0].cpu()) if r.boxes is not None else 0.5
    return m, conf, elapsed


def generate_multi_shape_suite(n_per_shape=30):
    """Generate controlled multi-shape industrial parts suite (N=120) with exact pixel GT."""
    rng = np.random.default_rng(2026)
    items = []
    shapes = ["circular", "rectangular", "triangular", "concave"]
    W, H = 384, 384

    for shape_cls in shapes:
        for i in range(n_per_shape):
            # Realistic industrial textured surface (brushed aluminum / painted metal / patterned plate)
            base_val = int(rng.integers(145, 215)) if i % 3 != 0 else int(rng.integers(50, 95))
            bg = np.full((H, W, 3), base_val, np.uint8)
            # Subtle brushed horizontal streak texture + mild illumination gradient
            streaks = rng.normal(0, 7, (H, 1, 1)).astype(np.float32) + rng.normal(0, 5, (H, W, 3)).astype(np.float32)
            gx = np.linspace(-18, 18, W, dtype=np.float32)[None, :, None]
            bg = np.clip(bg.astype(np.float32) + streaks + gx, 0, 255).astype(np.uint8)

            # Foreground industrial component palette (dark slate, anodized steel, cobalt, bronze, brass)
            palettes = [
                (45, 65, 95),
                (140, 85, 45),
                (75, 115, 75),
                (95, 50, 110),
                (max(20, base_val - 48), max(20, base_val - 44), max(20, base_val - 40)),
            ]
            fg_col = palettes[i % len(palettes)]
            gt = np.zeros((H, W), np.uint8)
            img = bg.copy()
            cx = int(rng.integers(140, 245))
            cy = int(rng.integers(140, 245))
            angle = float(rng.uniform(0, 180))

            if shape_cls == "circular":
                rx = int(rng.integers(46, 84))
                ry = int(rng.integers(38, 76))
                cv2.ellipse(gt, (cx, cy), (rx, ry), angle, 0, 360, 255, -1)
            elif shape_cls == "rectangular":
                rw = int(rng.integers(95, 165))
                rh = int(rng.integers(75, 145))
                box = cv2.boxPoints(((cx, cy), (rw, rh), angle)).astype(np.int32)
                cv2.fillPoly(gt, [box], 255)
            elif shape_cls == "triangular":
                r = float(rng.uniform(62, 102))
                a0 = math.radians(angle)
                pts = []
                for da in (0, 2.0 * math.pi / 3.0 + rng.uniform(-0.22, 0.22), 4.0 * math.pi / 3.0 + rng.uniform(-0.22, 0.22)):
                    ang = a0 + da
                    rad = r * rng.uniform(0.85, 1.12)
                    pts.append([int(cx + rad * math.cos(ang)), int(cy + rad * math.sin(ang))])
                cv2.fillPoly(gt, [np.array(pts, np.int32)], 255)
            else:
                # Alternate across U-channel, L-bracket, and hollow hex-nut/ring
                subtype = i % 3
                if subtype == 0:  # U-channel
                    temp = np.zeros((H, W), np.uint8)
                    ux, uy = W // 2, H // 2
                    cv2.rectangle(temp, (ux - 72, uy - 68), (ux - 36, uy + 68), 255, -1)
                    cv2.rectangle(temp, (ux - 72, uy + 34), (ux + 72, uy + 68), 255, -1)
                    cv2.rectangle(temp, (ux + 36, uy - 68), (ux + 72, uy + 68), 255, -1)
                    M = cv2.getRotationMatrix2D((ux, uy), angle, 1.0)
                    gt = cv2.warpAffine(temp, M, (W, H), flags=cv2.INTER_NEAREST)
                elif subtype == 1:  # L-bracket
                    temp = np.zeros((H, W), np.uint8)
                    ux, uy = W // 2, H // 2
                    cv2.rectangle(temp, (ux - 74, uy - 74), (ux - 32, uy + 74), 255, -1)
                    cv2.rectangle(temp, (ux - 74, uy + 32), (ux + 74, uy + 74), 255, -1)
                    M = cv2.getRotationMatrix2D((ux, uy), angle, 1.0)
                    gt = cv2.warpAffine(temp, M, (W, H), flags=cv2.INTER_NEAREST)
                else:  # Hollow Hex-Nut / Washer
                    r_outer = int(rng.integers(66, 86))
                    r_hole = int(r_outer * rng.uniform(0.40, 0.52))
                    hex_pts = [
                        [int(cx + r_outer * math.cos(math.radians(angle) + k * math.pi / 3.0)),
                         int(cy + r_outer * math.sin(math.radians(angle) + k * math.pi / 3.0))]
                        for k in range(6)
                    ]
                    cv2.fillPoly(gt, [np.array(hex_pts, np.int32)], 255)
                    cv2.circle(gt, (cx, cy), r_hole, 0, -1)

            fg_mask = gt > 0
            # Render component with subtle shading & edge bevel so it behaves realistically
            shaded = np.full_like(img, fg_col, dtype=np.float32) + rng.normal(0, 4, (H, W, 3)).astype(np.float32)
            img[fg_mask] = np.clip(shaded[fg_mask], 0, 255).astype(np.uint8)
            img = cv2.GaussianBlur(img, (3, 3), 0.5)

            roi_box = build_coarse_roi_box(gt, pad_frac=0.22, min_pad=18)
            items.append({"id": f"{shape_cls}_{i:02d}", "shape_class": shape_cls, "image": img, "gt": gt, "roi_box": roi_box})
    return items


def run_shape_benchmark(ai: LabelAI):
    """Benchmark Box-Only, Legacy Circular DIST_L2 Seeding, and Unified Shape-Adaptive 2labelai across 4 shapes."""
    from mask_prompts import extract_shape_adaptive_seeds

    items = generate_multi_shape_suite(n_per_shape=30)
    pred = ai._ensure_predictor()

    agg = {s: {"box_only": [], "circular_dist_l2": [], "shape_adaptive": []} for s in ("circular", "rectangular", "triangular", "concave")}
    correct_shape_cls = 0

    for item in items:
        img = item["image"]
        gt = item["gt"]
        box = item["roi_box"]
        scls = item["shape_class"]

        with ai.lock:
            pred.reset_image()
            pred.set_image(img)

            # 1. Baseline Box-Only
            m_box, _, _ = _predict_single(pred, img, bbox=box)
            agg[scls]["box_only"].append(compute_mask_metrics(m_box, gt))

            # 2. Compute Otsu-calibrated saliency region inside ROI to evaluate Legacy Circular DIST_L2 vs Shape-Adaptive
            score, roi_m, _ = compute_saliency_map(img, box, denoise=True)
            s_vals = score[roi_m]
            thr = _saliency_otsu_threshold(s_vals, 14.0)
            sup = ((score >= thr) & roi_m).astype(np.uint8)
            sup_ell = cv2.morphologyEx(sup, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
            dist = cv2.distanceTransform(sup_ell, cv2.DIST_L2, 5)
            _, _, _, pt = cv2.minMaxLoc(dist)
            m_circ, _, _ = _predict_single(pred, img, bbox=box, points=[[float(pt[0]), float(pt[1])]], labels=[1])
            agg[scls]["circular_dist_l2"].append(compute_mask_metrics(m_circ, gt))

            # 3. Proposed Shape-Adaptive Seeding
            n_cc, cc, stats, _ = cv2.connectedComponentsWithStats(sup)
            best_comp = sup
            if n_cc > 1:
                best_idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
                best_comp = (cc == best_idx).astype(np.uint8)
            prelim = profile_component_shape(best_comp)
            if prelim["shape_class"] == scls:
                correct_shape_cls += 1
            pos_pts, neg_pts, _ = extract_shape_adaptive_seeds(best_comp, max_pos=5, max_neg=3, saliency_map=score, roi_mask=roi_m)
            all_pts = pos_pts + neg_pts
            all_lbls = [1] * len(pos_pts) + [0] * len(neg_pts)
            m_adapt, _, _ = _predict_single(pred, img, bbox=box, points=all_pts, labels=all_lbls)
            agg[scls]["shape_adaptive"].append(compute_mask_metrics(m_adapt, gt))

    summary = {"n_total": len(items), "shape_classifier_accuracy": round(correct_shape_cls / len(items) * 100.0, 2), "by_shape": {}}
    for s, methods in agg.items():
        summary["by_shape"][s] = {}
        for mname, rows in methods.items():
            summary["by_shape"][s][mname] = {
                "n": len(rows),
                "mean_iou": round(statistics.mean(r["iou"] for r in rows), 4),
                "mean_bf1": round(statistics.mean(r["bf1"] for r in rows), 4),
                "mean_cpr": round(statistics.mean(r["cpr"] for r in rows), 4),
            }
    return summary


def run_cross_domain_benchmark(ai: LabelAI, max_samples=None):
    """Run Benchmark 1 on N=688 Real Human GT (MVTec 300 + Magnetic Tile 388) + Rollback Ablation."""
    samples = load_industrial_dataset()
    if max_samples:
        samples = samples[:max_samples]
    pred = ai._ensure_predictor()

    # Arms:
    # 1. box_only (Autodistill / Box-Only SAM 2.1)
    # 2. conf_filter (SAM 2.1 + Confidence >= 0.85)
    # 3. cvat_1click (Center Click + Coarse ROI Box)
    # 4. 2labelai_no_rollback (Ablation without Layer-2 Rollback Guard)
    # 5. 2labelai_full (Unified 2labelai with Shape-Adaptive Seeding + Contrastive Rescue + Rollback Guard)
    arms = {k: [] for k in ("box_only", "conf_filter", "cvat_1click", "2labelai_no_rollback", "2labelai_full")}
    per_cat = {}
    high_conf_inversions = 0
    rollback_events = []

    for idx, sample in enumerate(samples):
        img = cv2.imread(sample["image_path"])
        gt = (cv2.imread(sample["mask_path"], cv2.IMREAD_GRAYSCALE) > 0).astype(np.uint8) * 255
        if img is None:
            continue
        roi_box = build_coarse_roi_box(gt, pad_frac=0.35, min_pad=24)
        gt_shape_info = profile_component_shape(gt > 0)
        gt_shape = gt_shape_info["shape_class"]
        is_mt = sample["suite"] == "Magnetic_Tile"
        prof = "micro_defect"

        # 1 & 2 & 3 on shared image embedding
        with ai.lock:
            pred.reset_image()
            t_enc0 = time.perf_counter()
            pred.set_image(img)
            enc_ms = (time.perf_counter() - t_enc0) * 1000.0

            m_box, conf_box, d_box_ms = _predict_single(pred, img, bbox=roi_box)
            bad_box, _, _ = audit_mask_background(img, m_box, detector_boxes=[roi_box], profile=prof)
            met_box = compute_mask_metrics(m_box, gt)
            arms["box_only"].append({
                "suite": sample["suite"], "cat": sample["category"], "shape": gt_shape,
                "yield": int(cv2.countNonZero(m_box) > 0), "clean": int(cv2.countNonZero(m_box) > 0 and not bad_box),
                "conf": conf_box, "ms": enc_ms + d_box_ms, **met_box,
            })

            # Conf >= 0.85 threshold baseline
            accepted_conf = conf_box >= 0.85 and cv2.countNonZero(m_box) > 0
            if conf_box >= 0.85 and (bad_box or met_box["iou"] < 0.15):
                high_conf_inversions += 1
            arms["conf_filter"].append({
                "suite": sample["suite"], "cat": sample["category"], "shape": gt_shape,
                "yield": int(accepted_conf),
                "clean": int(accepted_conf and not bad_box),
                "conf": conf_box,
                "ms": enc_ms + d_box_ms,
                "iou": met_box["iou"] if accepted_conf else 0.0,
                "dice": met_box["dice"] if accepted_conf else 0.0,
                "bf1": met_box["bf1"] if accepted_conf else 0.0,
                "cpr": met_box["cpr"] if accepted_conf else 0.0,
            })

            # Standard annotation tooling: CVAT/Label-Studio 1-click center + box
            cx = (roi_box[0] + roi_box[2]) / 2.0
            cy = (roi_box[1] + roi_box[3]) / 2.0
            m_1c, conf_1c, d_1c_ms = _predict_single(pred, img, bbox=roi_box, points=[[cx, cy]], labels=[1])
            bad_1c, _, _ = audit_mask_background(img, m_1c, detector_boxes=[roi_box], profile=prof)
            met_1c = compute_mask_metrics(m_1c, gt)
            arms["cvat_1click"].append({
                "suite": sample["suite"], "cat": sample["category"], "shape": gt_shape,
                "yield": int(cv2.countNonZero(m_1c) > 0), "clean": int(cv2.countNonZero(m_1c) > 0 and not bad_1c),
                "conf": conf_1c, "ms": enc_ms + d_1c_ms, **met_1c,
            })

        # 5. Full Unified 2labelai (with Rollback Guard + Shape-Adaptive Seeding)
        t0 = time.perf_counter()
        m_full, prov_full = ai.segment_cross_domain(img, roi_box, profile=prof)
        full_ms = (time.perf_counter() - t0) * 1000.0
        met_full = compute_mask_metrics(m_full, gt)
        clean_full = int(cv2.countNonZero(m_full) > 0 and not prov_full.get("suspected_background"))
        arms["2labelai_full"].append({
            "suite": sample["suite"], "cat": sample["category"], "shape": gt_shape,
            "yield": int(cv2.countNonZero(m_full) > 0), "clean": clean_full,
            "hitl_queued": int(bool(prov_full.get("hitl_queued") or prov_full.get("suspected_background") or cv2.countNonZero(m_full) == 0)),
            "rollback": int(bool(prov_full.get("rollback_triggered"))),
            "layer": prov_full.get("layer", 1),
            "ms": full_ms, **met_full,
        })
        if prov_full.get("rollback_triggered"):
            rollback_events.append({"id": sample["id"], "cat": sample["category"], "iou_restored": round(met_full["iou"], 4)})

        # 4. Ablation: 2labelai WITHOUT Rollback Guard
        orig_rb = LabelAI.__dict__["_should_rollback_layer2"]
        LabelAI._should_rollback_layer2 = staticmethod(lambda *a, **kw: False)
        try:
            t0 = time.perf_counter()
            m_nrb, prov_nrb = ai.segment_cross_domain(img, roi_box, profile=prof)
            nrb_ms = (time.perf_counter() - t0) * 1000.0
        finally:
            LabelAI._should_rollback_layer2 = orig_rb
        met_nrb = compute_mask_metrics(m_nrb, gt)
        arms["2labelai_no_rollback"].append({
            "suite": sample["suite"], "cat": sample["category"], "shape": gt_shape,
            "yield": int(cv2.countNonZero(m_nrb) > 0),
            "clean": int(cv2.countNonZero(m_nrb) > 0 and not prov_nrb.get("suspected_background")),
            "ms": nrb_ms, **met_nrb,
        })

        per_cat.setdefault(sample["category"], {"n": 0, "box": [], "conf": [], "1c": [], "nrb": [], "full": []})
        per_cat[sample["category"]]["n"] += 1
        per_cat[sample["category"]]["box"].append(met_box["iou"])
        per_cat[sample["category"]]["conf"].append(arms["conf_filter"][-1]["iou"])
        per_cat[sample["category"]]["1c"].append(met_1c["iou"])
        per_cat[sample["category"]]["nrb"].append(met_nrb["iou"])
        per_cat[sample["category"]]["full"].append(met_full["iou"])

        if (idx + 1) % 100 == 0:
            print(f"[Cross-Domain] {idx + 1}/{len(samples)} complete...", flush=True)

    def _agg(rows):
        n = len(rows)
        return {
            "n": n,
            "yield_pct": round(sum(r["yield"] for r in rows) / n * 100.0, 2),
            "clean_pass_pct": round(sum(r["clean"] for r in rows) / n * 100.0, 2),
            "hitl_queued_pct": round(sum(r.get("hitl_queued", 1 - r["clean"]) for r in rows) / n * 100.0, 2),
            "defect_escape_pct": round((1.0 - sum(r["clean"] for r in rows) / n) * 100.0, 2),
            "mean_iou": round(statistics.mean(r["iou"] for r in rows), 4),
            "median_iou": round(statistics.median(r["iou"] for r in rows), 4),
            "mean_dice": round(statistics.mean(r["dice"] for r in rows), 4),
            "mean_bf1": round(statistics.mean(r["bf1"] for r in rows), 4),
            "mean_cpr": round(statistics.mean(r["cpr"] for r in rows), 4),
            "mean_ms": round(statistics.mean(r["ms"] for r in rows), 2),
            "median_ms": round(statistics.median(r["ms"] for r in rows), 2),
        }

    overall = {k: _agg(v) for k, v in arms.items()}
    by_suite = {
        suite: {k: _agg([r for r in v if r["suite"] == suite]) for k, v in arms.items()}
        for suite in ("Magnetic_Tile", "MVTec_AD")
    }
    by_gt_shape = {
        sh: {
            k: _agg([r for r in v if r["shape"] == sh])
            for k, v in arms.items()
            if any(r["shape"] == sh for r in v)
        }
        for sh in ("circular", "rectangular", "triangular", "concave")
    }
    cat_summary = {
        cat: {
            "n": d["n"],
            "box_only_iou": round(statistics.mean(d["box"]), 4),
            "conf_filter_iou": round(statistics.mean(d["conf"]), 4),
            "cvat_1click_iou": round(statistics.mean(d["1c"]), 4),
            "no_rollback_iou": round(statistics.mean(d["nrb"]), 4),
            "2labelai_full_iou": round(statistics.mean(d["full"]), 4),
            "rollback_delta_iou": round(statistics.mean(d["full"]) - statistics.mean(d["nrb"]), 4),
        }
        for cat, d in sorted(per_cat.items())
    }
    return {
        "n_total": len(samples),
        "high_conf_inversions_in_conf085": high_conf_inversions,
        "rollback_events_count": len(rollback_events),
        "rollback_events_sample": rollback_events[:15],
        "overall": overall,
        "by_suite": by_suite,
        "by_gt_shape": by_gt_shape,
        "by_category": cat_summary,
    }


def _mask_to_yolo_seg_lines(mask: np.ndarray, cls_id: int = 0) -> list[str]:
    """Convert binary mask into YOLO-Seg normalized polygon lines."""
    h, w = mask.shape[:2]
    cnts, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    lines = []
    for c in cnts:
        if cv2.contourArea(c) < 12 or len(c) < 3:
            continue
        peri = cv2.arcLength(c, True)
        poly = cv2.approxPolyDP(c, max(1.0, 0.005 * peri), True).reshape(-1, 2)
        if len(poly) < 3:
            continue
        coords = " ".join(f"{min(1.0, max(0.0, px / w)):.6f} {min(1.0, max(0.0, py / h)):.6f}" for px, py in poly)
        lines.append(f"{cls_id} {coords}")
    return lines


def run_downstream_yolo_benchmark(ai: LabelAI, epochs=30, imgsz=512):
    """Benchmark downstream YOLO11n-seg training mAP50 and mAP50-95 on Held-Out Human GT Test Set."""
    from ultralytics import YOLO

    samples = load_industrial_dataset()
    # Deterministic stratified 70% train / 10% val / 20% held-out test split by category
    rng = random.Random(42)
    by_cat = {}
    for s in samples:
        by_cat.setdefault(s["category"], []).append(s)
    train_items, val_items, test_items = [], [], []
    for cat, lst in sorted(by_cat.items()):
        lst_c = list(lst)
        rng.shuffle(lst_c)
        n_test = max(2, int(round(len(lst_c) * 0.20)))
        n_val = max(1, int(round(len(lst_c) * 0.10)))
        test_items.extend(lst_c[:n_test])
        val_items.extend(lst_c[n_test:n_test + n_val])
        train_items.extend(lst_c[n_test + n_val:])

    work_dir = REPO_ROOT / "test-results" / "downstream_yolo_bench"
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    # Pre-generate masks on Train+Val once
    tv_items = [("train", x) for x in train_items] + [("val", x) for x in val_items]
    pred = ai._ensure_predictor()
    arm_names = ["box_only", "conf_filter", "cvat_1click", "2labelai", "human_gt"]
    for arm in arm_names:
        for sp in ("train", "val", "test"):
            (work_dir / arm / "images" / sp).mkdir(parents=True, exist_ok=True)
            (work_dir / arm / "labels" / sp).mkdir(parents=True, exist_ok=True)

    for split_name, item in tv_items:
        img = cv2.imread(item["image_path"])
        gt = (cv2.imread(item["mask_path"], cv2.IMREAD_GRAYSCALE) > 0).astype(np.uint8) * 255
        roi_box = build_coarse_roi_box(gt, pad_frac=0.35, min_pad=24)

        with ai.lock:
            pred.reset_image()
            pred.set_image(img)
            m_box, conf_box, _ = _predict_single(pred, img, bbox=roi_box)
            cx, cy = (roi_box[0] + roi_box[2]) / 2.0, (roi_box[1] + roi_box[3]) / 2.0
            m_1c, _, _ = _predict_single(pred, img, bbox=roi_box, points=[[cx, cy]], labels=[1])

        m_conf = m_box if conf_box >= 0.85 else np.zeros_like(gt)
        m_2l, _ = ai.segment_cross_domain(img, roi_box, profile="micro_defect")

        masks_map = {
            "box_only": m_box,
            "conf_filter": m_conf,
            "cvat_1click": m_1c,
            "2labelai": m_2l,
            "human_gt": gt,
        }
        stem = item["id"]
        for arm, m in masks_map.items():
            shutil.copy2(item["image_path"], work_dir / arm / "images" / split_name / f"{stem}.jpg")
            lines = _mask_to_yolo_seg_lines(m, cls_id=0)
            (work_dir / arm / "labels" / split_name / f"{stem}.txt").write_text("\n".join(lines), encoding="utf-8")

    # Shared Held-Out Independent Human GT Test Split
    test_img_dir = work_dir / "human_test" / "images" / "test"
    test_lbl_dir = work_dir / "human_test" / "labels" / "test"
    test_img_dir.mkdir(parents=True, exist_ok=True)
    test_lbl_dir.mkdir(parents=True, exist_ok=True)
    for item in test_items:
        gt = (cv2.imread(item["mask_path"], cv2.IMREAD_GRAYSCALE) > 0).astype(np.uint8) * 255
        shutil.copy2(item["image_path"], test_img_dir / f"{item['id']}.jpg")
        (test_lbl_dir / f"{item['id']}.txt").write_text("\n".join(_mask_to_yolo_seg_lines(gt, cls_id=0)), encoding="utf-8")

    test_yaml = work_dir / "heldout_test.yaml"
    test_yaml.write_text(
        f"path: {(work_dir / 'human_test').as_posix()}\n"
        f"train: images/test\nval: images/test\ntest: images/test\n"
        f"names:\n  0: defect\n",
        encoding="utf-8",
    )

    results = {}
    for arm in arm_names:
        arm_root = work_dir / arm
        arm_yaml = arm_root / "data.yaml"
        arm_yaml.write_text(
            f"path: {arm_root.as_posix()}\n"
            f"train: images/train\nval: images/val\n"
            f"names:\n  0: defect\n",
            encoding="utf-8",
        )
        t0 = time.perf_counter()
        model = YOLO(str(YOLO_CKPT))
        model.train(
            data=str(arm_yaml),
            epochs=epochs,
            imgsz=imgsz,
            batch=16,
            seed=42,
            deterministic=True,
            project=str(work_dir / "runs"),
            name=arm,
            exist_ok=True,
            verbose=False,
            workers=0,
        )
        train_sec = round(time.perf_counter() - t0, 2)
        best_pt = work_dir / "runs" / arm / "weights" / "best.pt"
        eval_model = YOLO(str(best_pt if best_pt.exists() else work_dir / "runs" / arm / "weights" / "last.pt"))
        val_res = eval_model.val(data=str(test_yaml), split="test", imgsz=imgsz, batch=16, verbose=False, workers=0)
        results[arm] = {
            "train_n": len(train_items),
            "val_n": len(val_items),
            "test_n": len(test_items),
            "train_sec": train_sec,
            "seg_map50": round(float(val_res.seg.map50), 4),
            "seg_map50_95": round(float(val_res.seg.map), 4),
            "box_map50": round(float(val_res.box.map50), 4),
        }

    human_m50 = max(1e-6, results["human_gt"]["seg_map50"])
    human_m95 = max(1e-6, results["human_gt"]["seg_map50_95"])
    for arm, row in results.items():
        row["retention_map50_pct"] = round(row["seg_map50"] / human_m50 * 100.0, 2)
        row["retention_map50_95_pct"] = round(row["seg_map50_95"] / human_m95 * 100.0, 2)

    return {"splits": {"train": len(train_items), "val": len(val_items), "test_human_gt": len(test_items)}, "models": results}


def compute_hitl_time_motion(cross_summary: dict) -> dict:
    """Compute transparent HITL time-motion bottleneck study from measured AI latency & audit rates."""
    n = cross_summary["n_total"]
    overall = cross_summary["overall"]
    # Standard human timing parameters (documented explicitly for transparency)
    t_manual_polygon = 60.0        # Literature midpoint (45-90 s/img for full pixel polygon drawing)
    t_blind_scan_per_img = 6.5     # Human eyeballing un-audited AI predictions to locate silent inversions
    t_full_redraw = 50.0           # Re-annotating a defective/rejected mask manually
    t_priority_hitl_review = 14.0  # Targeted fix on Priority HITL Queue (already localized + pre-masked)
    t_spot_check_clean = 0.0       # Accepted automatically when 5-Rule Deterministic Audit + Rollback passes cleanly

    rows = {
        "manual_100pct": {
            "label": "Manual Polygon Annotation (100% Human)",
            "ai_sec_per_img": 0.0,
            "human_fix_pct": 100.0,
            "human_sec_per_img": t_manual_polygon,
            "total_sec_per_img": t_manual_polygon,
            "labor_reduction_pct": 0.0,
        }
    }

    for arm_key, label, is_2label in [
        ("box_only", "Baseline 1: Box-Only Single-Pass + Manual Hunt", False),
        ("conf_filter", "Baseline 2: Confidence Filter (>=0.85) + Manual Redraw/Hunt", False),
        ("cvat_1click", "Baseline 3: CVAT / Label-Studio 1-Click + Manual Hunt", False),
        ("2labelai_full", "Proposed: 2labelai (Two-Layer Auto-Repair + Priority HITL Queue)", True),
    ]:
        st = overall[arm_key]
        ai_s = st["mean_ms"] / 1000.0
        # Failure / queue fraction needing human action
        # Without deterministic 2-layer audit, user must visually inspect every image (`t_blind_scan_per_img`) AND redraw bad masks (`1 - clean_pass`)
        fail_frac = 1.0 - (st["clean_pass_pct"] / 100.0)
        if not is_2label:
            # For Baseline 2, images below conf threshold have zero mask -> full redraw; images failing background/IoU need inspection & fix
            low_conf_frac = 1.0 - (st["yield_pct"] / 100.0)
            err_frac = max(fail_frac, low_conf_frac)
            human_s = t_blind_scan_per_img + err_frac * t_full_redraw
            fix_pct = round(err_frac * 100.0, 2)
        else:
            # 2labelai routes ONLY flagged audit-fail or rollback-guarded images (`hitl_queued_pct`) directly to top of Priority HITL Queue
            hitl_frac = st.get("hitl_queued_pct", fail_frac * 100.0) / 100.0
            human_s = hitl_frac * t_priority_hitl_review + (1.0 - hitl_frac) * t_spot_check_clean
            fix_pct = round(hitl_frac * 100.0, 2)

        reduction = (1.0 - human_s / t_manual_polygon) * 100.0
        rows[arm_key] = {
            "label": label,
            "ai_sec_per_img": round(ai_s, 3),
            "human_fix_pct": fix_pct,
            "human_sec_per_img": round(human_s, 2),
            "total_sec_per_img": round(ai_s + human_s, 2),
            "hours_per_10k_images": round((human_s * 10000) / 3600.0, 1),
            "labor_reduction_pct": round(reduction, 2),
        }
    return {
        "assumptions_sec": {
            "manual_polygon_sec": t_manual_polygon,
            "blind_visual_scan_without_audit_sec": t_blind_scan_per_img,
            "full_redraw_sec": t_full_redraw,
            "priority_hitl_review_sec": t_priority_hitl_review,
        },
        "methods": rows,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["all", "shape", "cross", "downstream", "hitl"], default="all")
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()

    out = json.loads(RESULTS_JSON.read_text(encoding="utf-8")) if RESULTS_JSON.exists() else {}
    ai = LabelAI(model_path=SAM_CKPT, default_domain_mode="agnostic")

    if args.phase in ("all", "shape"):
        print(">>> Running Phase: Multi-Shape 4-Geometry Benchmark (N=120)...", flush=True)
        out["multi_shape_controlled"] = run_shape_benchmark(ai)

    if args.phase in ("all", "cross"):
        print(">>> Running Phase: Cross-Domain Industrial Human GT Benchmark (N=688)...", flush=True)
        out["cross_domain_n688"] = run_cross_domain_benchmark(ai)
        out["hitl_time_motion"] = compute_hitl_time_motion(out["cross_domain_n688"])

    if args.phase == "hitl" and "cross_domain_n688" in out:
        out["hitl_time_motion"] = compute_hitl_time_motion(out["cross_domain_n688"])

    if args.phase in ("all", "downstream"):
        print(f">>> Running Phase: Downstream YOLO11n-seg Benchmark (epochs={args.epochs})...", flush=True)
        out["downstream_yolo11_seg"] = run_downstream_yolo_benchmark(ai, epochs=args.epochs)

    RESULTS_JSON.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f">>> Saved verified benchmarks to {RESULTS_JSON}", flush=True)


if __name__ == "__main__":
    main()
