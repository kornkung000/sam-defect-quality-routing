"""PaperV10 Step 2: Unified end-to-end latency benchmark with exact discrete raster solidity.

Identical single-process CUDA-synchronised protocol to v8_latency.py (384 jobs, 504 regions,
3 warm-up jobs, ImageCache and image encoding counted once per image-condition job), upgraded
to use discrete_raster_solidity() for Tier 1-L and Tier 1-F.

Usage (repo root, nothing else heavy on GPU):
  .venv/Scripts/python.exe scripts/v10_latency.py --out results_v10/latency
"""
from __future__ import annotations

import argparse
import csv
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
import v7_quality_tiers as vt  # noqa: E402
from benchmark_v2_q1 import PROFILE  # noqa: E402
from label_ai import LabelAI  # noqa: E402
from lite_paper_v6 import lite_mode  # noqa: E402
from v10_recompute_solidity import discrete_raster_solidity  # noqa: E402

SAM_L_CKPT = ROOT / "models" / "sam2.1_l.pt"


def t1light_features(box, m, conf, stab):
    h, w = m.shape
    x1, y1, x2, y2 = box
    bm = np.zeros((h, w), bool)
    bm[y1:y2, x1:x2] = True
    mb = m > 0
    area = int(mb.sum())
    f = {
        "fill_box": float((mb & bm).sum() / max(1, bm.sum())),
        "inside_frac": float((mb & bm).sum() / max(1, area)),
        "area_img_frac": area / float(h * w),
    }
    n_cc, _, _, _ = cv2.connectedComponentsWithStats(mb.astype(np.uint8))
    f["n_cc"] = max(0, n_cc - 1)
    f["solidity"] = discrete_raster_solidity(m)
    f["conf"] = conf
    f["stability"] = stab
    return f


def main() -> None:
    import torch
    from sklearn.ensemble import HistGradientBoostingClassifier

    ap = argparse.ArgumentParser()
    ap.add_argument("--per-category", type=int, default=3)
    ap.add_argument("--out", type=Path, default=ROOT / "results_v10" / "latency")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--warmup", type=int, default=3)
    a = ap.parse_args()
    sync = torch.cuda.synchronize

    samples, _ = s1.load_samples({"MVTec_AD", "VisA", "Magnetic_Tile"})
    seen, kept = Counter(), []
    for smp in samples:
        key = (smp["suite"], smp["category"])
        if seen[key] < a.per_category:
            kept.append(smp)
            seen[key] += 1
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    ai = LabelAI(model_path=s1.SAM_CKPT, default_domain_mode="agnostic", color_distance="opencv8")
    sam = vt.patch_sam2(ai._ensure_predictor())
    aiL = LabelAI(model_path=SAM_L_CKPT, default_domain_mode="agnostic", color_distance="opencv8")
    samL = vt.patch_sam2(aiL._ensure_predictor())
    hq = s1.load_hq_model()

    rng = np.random.default_rng(0)
    est_ms = {}
    for tag, n_feat in [("T1L", 7), ("T1F", 13), ("T2L", 13), ("T3L", 16)]:
        gb = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, random_state=0)
        gb.fit(rng.normal(size=(500, n_feat)), rng.integers(0, 2, 500))
        x1row = rng.normal(size=(1, n_feat))
        for _ in range(20):
            gb.predict_proba(x1row)
        ts = []
        for _ in range(200):
            t0 = time.perf_counter()
            gb.predict_proba(x1row)
            ts.append((time.perf_counter() - t0) * 1000.0)
        est_ms[tag] = float(np.median(ts))

    def timed(fn):
        sync()
        t0 = time.perf_counter()
        r = fn()
        sync()
        return r, (time.perf_counter() - t0) * 1000.0

    comp_rows, job_rows = [], []
    jobs = [(smp, c) for smp in kept for c in s1.CONDITIONS]
    warm = jobs[:a.warmup]
    with lite_mode():
        for ji, (smp, condition) in enumerate(warm + jobs):
            is_warm = ji < len(warm)
            image = cv2.imread(smp["image_path"])
            gt = s1._read_mask(Path(smp["mask_path"]))
            if image.shape[:2] != gt.shape:
                gt = cv2.resize(gt, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
            h, w = gt.shape
            shape = (h, w)
            boxes, _ = s1.make_boxes(gt, condition, f"{a.seed}:{smp['id']}:{condition}")
            if not boxes:
                continue

            with ai.lock:
                sam.reset_image()
                _, enc_sam = timed(lambda: sam.set_image(image))
                samL.reset_image()
                _, enc_samL = timed(lambda: samL.set_image(image))
                hq.reset_image()
                rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                _, enc_hq = timed(lambda: hq.set_image(rgb))

                cache, img_cache_ms = timed(lambda: vt.ImageCache(image))

                regs = []
                for box in boxes:
                    x1, y1, x2, y2 = box
                    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                    r = {}
                    for name, one in (
                        ("sam", lambda b, p=None, l=None, mm=False: vt.sam2_one(sam, shape, b, p, l, mm)),
                        ("hq", lambda b, p=None, l=None, mm=False: vt.hq_one(hq, shape, b, p, l, mm)),
                    ):
                        (m, c, s), r[f"{name}_box"] = timed(lambda: one(box))
                        (mc, _, _), r[f"{name}_click"] = timed(lambda: one(box, [[cx, cy]], [1]))
                        (mm, _, _), r[f"{name}_mm"] = timed(lambda: one(box, mm=True))
                        tta, r[f"{name}_tta"] = timed(lambda: [one(tb) for tb in vt.tta_boxes(box, w, h)])
                        r[f"{name}_mask_px"] = int((m > 0).sum())
                        r[f"_{name}"] = (m, c, s, mc, mm, tta)

                    (_, _, _), r["samL_box"] = timed(lambda: vt.sam2_one(samL, shape, box))

                    for name, other in (("sam", "hq"), ("hq", "sam")):
                        m, c, s, mc, mm, tta = r[f"_{name}"]
                        _, r[f"{name}_t1lfeat"] = timed(lambda: t1light_features(box, m, c, s))

                        def t1f():
                            sal = vt.saliency(image, box)
                            feat = vt.tier1_features(cache, box, m, c, s, sal)
                            feat["solidity"] = discrete_raster_solidity(m)
                            return feat

                        _, r[f"{name}_t1ffeat"] = timed(t1f)
                        _, r[f"{name}_t2agree"] = timed(lambda: (vt.iou(m, mc), vt.iou(m, mm), [vt.iou(m, q[0]) for q in tta]))
                        om, _, _, omc, _, _ = r[f"_{other}"]
                        _, r[f"{name}_t3agree"] = timed(lambda: (vt.iou(m, om), vt.iou(m, omc)))

                    for k in [k for k in r if k.startswith("_")]:
                        del r[k]
                    regs.append(r)

            for box, r in zip(boxes, regs):
                _, r["lite"] = timed(lambda b=box: ai.segment_cross_domain(image, b, profile=PROFILE))

            if is_warm:
                continue

            n = len(regs)
            S = lambda k: float(sum(rr[k] for rr in regs))  # noqa: E731
            job = {
                "id": smp["id"], "suite": smp["suite"], "category": smp["category"], "condition": condition,
                "n_regions": n, "enc_sam": enc_sam, "enc_samL": enc_samL, "enc_hq": enc_hq, "img_cache_ms": img_cache_ms,
                "sam_mask_px_mean": float(np.mean([rr["sam_mask_px"] for rr in regs])),
                "hq_mask_px_mean": float(np.mean([rr["hq_mask_px"] for rr in regs])),
            }
            job["sam_box"] = enc_sam + S("sam_box")
            job["sam_click"] = enc_sam + S("sam_click")
            job["samL_box"] = enc_samL + S("samL_box")
            job["hq_box"] = enc_hq + S("hq_box")
            job["lite"] = S("lite")
            for name, enc_o, other in (("sam", enc_hq, "hq"), ("hq", enc_sam, "sam")):
                t1l = job[f"{name}_box"] + S(f"{name}_t1lfeat") + n * est_ms["T1L"]
                t1f = job[f"{name}_box"] + img_cache_ms + S(f"{name}_t1ffeat") + n * est_ms["T1F"]
                t2l = t1l + S(f"{name}_click") + S(f"{name}_mm") + S(f"{name}_tta") + S(f"{name}_t2agree")
                t3l = t2l + enc_o + S(f"{other}_box") + S(f"{other}_click") + S(f"{name}_t3agree")
                job[f"{name}_T1L"], job[f"{name}_T1F"], job[f"{name}_T2L"], job[f"{name}_T3L"] = t1l, t1f, t2l, t3l
            job_rows.append(job)

            for ri, rr in enumerate(regs):
                comp_rows.append({
                    "id": smp["id"], "suite": smp["suite"], "condition": condition, "region": ri,
                    "n_regions": n, "enc_sam": enc_sam, "enc_samL": enc_samL, "enc_hq": enc_hq,
                    "img_cache_ms": img_cache_ms, **rr,
                })
            if len(job_rows) % 25 == 0:
                print(f"[{len(job_rows)}/{len(jobs)}] {smp['id']} {condition}", flush=True)

    for path, rows in ((out / "latency_components.csv", comp_rows), (out / "latency_jobs.csv", job_rows)):
        with path.open("w", newline="", encoding="utf-8") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            wr.writeheader()
            wr.writerows(rows)

    configs = [
        "sam_box", "sam_click", "samL_box", "hq_box", "lite",
        "sam_T1L", "sam_T1F", "sam_T2L", "sam_T3L",
        "hq_T1L", "hq_T1F", "hq_T2L", "hq_T3L",
    ]
    summary = {
        "protocol": "single process; torch.cuda.synchronize() around every component; ImageCache & image encoding once per job; ms_region = job_time / n_regions",
        "solidity_method": "exact_discrete_raster_convex_hull",
        "jobs": len(job_rows),
        "regions": len(comp_rows),
        "estimator_ms_per_region": est_ms,
        "gpu": torch.cuda.get_device_name(0),
        "mask_area_px": {
            "sam_median": float(np.median([r["sam_mask_px"] for r in comp_rows])),
            "hq_median": float(np.median([r["hq_mask_px"] for r in comp_rows])),
            "sam_mean": float(np.mean([r["sam_mask_px"] for r in comp_rows])),
            "hq_mean": float(np.mean([r["hq_mask_px"] for r in comp_rows])),
        },
        "by_suite": {},
    }
    for suite in ["all"] + sorted({j["suite"] for j in job_rows}):
        js = [j for j in job_rows if suite == "all" or j["suite"] == suite]
        d = {}
        for c in configs:
            per_img = np.array([j[c] for j in js])
            per_reg = np.concatenate([np.full(j["n_regions"], j[c] / j["n_regions"]) for j in js])
            d[c] = {
                "median_ms_image": float(np.median(per_img)),
                "mean_ms_image": float(np.mean(per_img)),
                "median_ms_region": float(np.median(per_reg)),
                "mean_ms_region": float(np.mean(per_reg)),
            }
        summary["by_suite"][suite] = {"jobs": len(js), "configs": d}
    (out / "latency_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary["by_suite"]["all"], indent=1))


if __name__ == "__main__":
    main()
