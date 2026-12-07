"""Run the paper's 2labelai-Lite (no CLAHE + legacy single-point seed, rollback kept; identical to
upgrade_v3.lite_mode) on the Stage 1 boxes, so that the complete-data benchmark contains the configuration
recommended in the paper. stage1_benchmark_v6.py's method called "lite" keeps CLAHE and shape-adaptive
seeding, i.e. it is the paper's "2labelai (full)".

Usage (repo root):
    .venv/Scripts/python.exe scripts/lite_paper_v6.py --shard 0/2 --out results_v6/stage1_litepaper/s0 --resume
    .venv/Scripts/python.exe scripts/lite_paper_v6.py --per-category 3 --out results_v6/stage1_litepaper_latency   # solo timing
Writes per_image.csv / per_region.csv / latency_per_region.csv / completed_image_conditions.jsonl in the
Stage 1 formats with method "lite_paper".
"""
from __future__ import annotations

import argparse
import contextlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import stage1_benchmark_v6 as s1  # noqa: E402
import mask_prompts  # noqa: E402
from benchmark_2labelai_research import compute_mask_metrics  # noqa: E402
from benchmark_v2_q1 import PROFILE, _legacy_single_point_seeds, gt_regions, union_masks  # noqa: E402
from label_ai import LabelAI  # noqa: E402

METHOD = "lite_paper"


@contextlib.contextmanager
def lite_mode():
    """Exactly upgrade_v3.lite_mode: CLAHE off, legacy single-point seed; rollback and everything else default."""
    orig_clahe = LabelAI.__dict__["_clahe_enhance"]
    orig_seed = mask_prompts.extract_shape_adaptive_seeds
    LabelAI._clahe_enhance = staticmethod(lambda image: image)
    mask_prompts.extract_shape_adaptive_seeds = _legacy_single_point_seeds
    try:
        yield
    finally:
        LabelAI._clahe_enhance = orig_clahe
        mask_prompts.extract_shape_adaptive_seeds = orig_seed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=["MVTec_AD", "VisA", "Magnetic_Tile"])
    ap.add_argument("--conditions", nargs="*", default=list(s1.CONDITIONS))
    ap.add_argument("--shard", default=None)
    ap.add_argument("--per-category", type=int, default=0)
    ap.add_argument("--max-images", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    samples, coverage = s1.load_samples(set(a.datasets))
    if a.max_images:
        samples = samples[:a.max_images]
    if a.per_category:
        seen, kept = Counter(), []
        for smp in samples:
            key = (smp["suite"], smp["category"])
            if seen[key] < a.per_category:
                kept.append(smp)
                seen[key] += 1
        samples = kept
    if a.shard:
        k, n = (int(x) for x in a.shard.split("/"))
        samples = [smp for i, smp in enumerate(samples) if i % n == k]
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    ledger = out / "completed_image_conditions.jsonl"
    done = set()
    if a.resume and ledger.is_file():
        for line in ledger.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
                done.add((r["id"], r["condition"]))
            except (ValueError, KeyError):
                pass
    import torch
    cuda_sync = torch.cuda.synchronize if torch.cuda.is_available() else (lambda: None)
    ai = LabelAI(model_path=s1.SAM_CKPT, default_domain_mode="agnostic", color_distance="opencv8")
    ai._ensure_predictor()
    (out / "run_metadata.json").write_text(json.dumps({
        "method": METHOD, "definition": "2labelai-Lite as in the paper: CLAHE off, legacy single-point DT seed (5x5 closing), rollback at 70%, profile micro_defect",
        "coverage": coverage, "conditions": a.conditions, "shard": a.shard, "per_category": a.per_category or None,
        "timing": "per-region wall time of segment_cross_domain with CUDA synchronisation before and after"}, indent=2), encoding="utf-8")
    started, processed = time.perf_counter(), 0
    total = len(samples) * len(a.conditions)
    with lite_mode():
        for smp in samples:
            todo = [cnd for cnd in a.conditions if (smp["id"], cnd) not in done]
            if not todo:
                continue
            image = cv2.imread(smp["image_path"])
            gt = s1._read_mask(Path(smp["mask_path"]))
            if image.shape[:2] != gt.shape:
                gt = cv2.resize(gt, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
            regions = gt_regions(gt)
            for cnd in todo:
                boxes, boxmeta = s1.make_boxes(gt, cnd, f"{a.seed}:{smp['id']}:{cnd}")
                if not boxes:
                    continue
                masks, region_rows, latency_rows = [], [], []
                for ri, box in enumerate(boxes):
                    x1, y1, x2, y2 = box
                    cuda_sync()
                    t0 = time.perf_counter()
                    try:
                        m, prov = ai.segment_cross_domain(image, box, profile=PROFILE)
                        conf, err = float(prov.get("quality_score", 0.0)), ""
                    except Exception as exc:
                        m, conf, err = np.zeros_like(gt), 0.0, f"{type(exc).__name__}: {exc}"
                    cuda_sync()
                    ms = (time.perf_counter() - t0) * 1000.0
                    masks.append(m)
                    gx1, gy1, gx2, gy2 = regions[ri]
                    region_gt = np.zeros_like(gt)
                    region_gt[gy1:gy2, gx1:gx2] = gt[gy1:gy2, gx1:gx2]
                    riou = s1.mask_iou(m[y1:y2, x1:x2], region_gt[y1:y2, x1:x2])
                    base = {k: smp[k] for k in ("id", "suite", "category", "defect")}
                    region_rows.append({**base, "condition": cnd, "region": ri, "method": METHOD, "box": json.dumps(box),
                                        **boxmeta[ri], "region_iou": riou, "mask_empty": int(not (m > 0).any()),
                                        "confidence": conf, "latency_prompt_ms": ms, "latency_image_encode_amortized_ms": 0.0,
                                        "latency_total_ms": ms, "error": err})
                    latency_rows.append({**base, "condition": cnd, "region": ri, "method": "lite_paper_refinement",
                                         "image_encode_ms": 0.0, "prompt_ms": ms, "feature_ms": 0.0, "total_ms": ms})
                combined = union_masks(gt.shape, masks)
                met = compute_mask_metrics(combined, gt)
                image_row = {"id": smp["id"], "suite": smp["suite"], "category": smp["category"], "defect": smp["defect"],
                             "condition": cnd, "method": METHOD, "n_regions": len(boxes),
                             "box_coverage": float(np.mean([bm["box_gt_coverage"] for bm in boxmeta])), **met,
                             "pred_empty": int(not (combined > 0).any()), "failure_iou_lt_0_5": int(met["iou"] < 0.5)}
                s1.append_rows(out / "per_image.csv", [*s1.IMAGE_FIELDS, "method"], [image_row])
                s1.append_rows(out / "per_region.csv", s1.REGION_FIELDS, region_rows)
                s1.append_rows(out / "latency_per_region.csv", s1.LATENCY_FIELDS, latency_rows)
                with ledger.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"id": smp["id"], "condition": cnd}) + "\n")
                processed += 1
                print(f"[{processed}/{total}] {smp['id']} {cnd}; {(time.perf_counter() - started) / 60:.1f} min", flush=True)
    print(f"Saved results to {out}", flush=True)


if __name__ == "__main__":
    main()
