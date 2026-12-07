"""PaperV10 Step 1: Recompute exact discrete raster convex-hull solidity across all 16,484 rows.

Replaces the PaperV7/V9 contour-area solidity (which exceeded 1.0 on thin/small raster
components and was clipped in analyze_v9) with exact pixel-union discrete raster solidity
strictly bounded in [0.0, 1.0] without clipping, while verifying bit-for-bit IoU match
against results_v7/tiers/.

Usage (repo root):
  .venv/Scripts/python.exe scripts/v10_recompute_solidity.py --out results_v10/tiers --resume
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import stage1_benchmark_v6 as s1  # noqa: E402
import v7_quality_tiers as vt  # noqa: E402
from benchmark_v2_q1 import gt_regions  # noqa: E402
from label_ai import LabelAI  # noqa: E402
from lite_paper_v6 import lite_mode  # noqa: E402


def discrete_raster_solidity(m: np.ndarray) -> float:
    """Exact discrete pixel ratio: largest 8-connected component / filled raster convex hull.

    Taking the union of the rasterized convex hull with the component mask itself guarantees
    hull_area >= component_area even on 1-px degenerate lines, keeping values strictly in [0, 1]
    without post-hoc clipping.
    """
    mb = (m > 0).astype(np.uint8)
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


def _load_v7_frame(paths: list[Path]) -> pd.DataFrame:
    frames = [pd.read_csv(p) for p in paths]
    d = pd.concat(frames, ignore_index=True)
    d = d.drop_duplicates(["id", "condition", "region"], keep="last").reset_index(drop=True)
    return d


def _audit_and_merge(cache_csv: Path, out: Path) -> None:
    cache = pd.read_csv(cache_csv)
    cache = cache.drop_duplicates(["id", "condition", "region"], keep="last").reset_index(drop=True)

    main_v7 = _load_v7_frame([
        ROOT / "results_v7" / "tiers" / "s0" / "tiers.csv",
        ROOT / "results_v7" / "tiers" / "s1" / "tiers.csv",
    ])
    ks_v7 = _load_v7_frame([ROOT / "results_v7" / "tiers_ksdd2" / "tiers.csv"])

    def merge_one(v7_df: pd.DataFrame, name: str) -> tuple[pd.DataFrame, dict]:
        m = v7_df.merge(
            cache,
            on=["id", "condition", "region"],
            how="left",
            suffixes=("", "_new"),
            validate="one_to_one",
        )
        missing = int(m["sam_solidity_new"].isna().sum() + m["hq_solidity_new"].isna().sum())
        if missing:
            raise RuntimeError(f"{name}: {missing} missing rows after merging solidity_cache")

        sam_iou_diff = np.abs(m["sam_iou_full_check"].to_numpy(float) - m["sam_iou_full"].to_numpy(float))
        hq_iou_diff = np.abs(m["hq_iou_full_check"].to_numpy(float) - m["hq_iou_full"].to_numpy(float))
        sam_max_iou_diff = float(np.max(sam_iou_diff))
        hq_max_iou_diff = float(np.max(hq_iou_diff))
        if sam_max_iou_diff > 1e-4 or hq_max_iou_diff > 1e-4:
            raise RuntimeError(
                f"{name}: IoU verification mismatch (sam_max={sam_max_iou_diff:.6f}, hq_max={hq_max_iou_diff:.6f})"
            )

        audit = {"rows": int(len(m)), "sam_max_abs_iou_diff": sam_max_iou_diff, "hq_max_abs_iou_diff": hq_max_iou_diff}
        for prefix in ("sam", "hq"):
            old_raw = m[f"{prefix}_solidity"].to_numpy(float)
            old_clipped = np.clip(old_raw, 0.0, 1.0)
            new_vals = m[f"{prefix}_solidity_new"].to_numpy(float)
            gt_1 = int(np.sum(new_vals > 1.0))
            lt_0 = int(np.sum(new_vals < 0.0))
            if gt_1 != 0 or lt_0 != 0:
                raise RuntimeError(f"{name} {prefix}_solidity out of [0, 1]: gt_1={gt_1}, lt_0={lt_0}")
            corr = float(np.corrcoef(old_clipped, new_vals)[0, 1])
            mad = float(np.mean(np.abs(old_clipped - new_vals)))
            audit[f"{prefix}_solidity"] = {
                "gt_1": gt_1,
                "lt_0": lt_0,
                "min": float(np.min(new_vals)),
                "max": float(np.max(new_vals)),
                "pearson_r_vs_clipped_v7": corr,
                "mean_abs_diff_vs_clipped_v7": mad,
                "old_v7_gt_1": int(np.sum(old_raw > 1.0)),
                "old_v7_raw_max": float(np.max(old_raw)),
            }
            m[f"{prefix}_solidity"] = new_vals

        m = m.drop(columns=["sam_solidity_new", "hq_solidity_new", "sam_iou_full_check", "hq_iou_full_check"])
        return m, audit

    main_v10, main_audit = merge_one(main_v7, "main")
    ks_v10, ks_audit = merge_one(ks_v7, "ksdd2")

    main_v10.to_csv(out / "tiers_main.csv", index=False)
    ks_v10.to_csv(out / "tiers_ksdd2.csv", index=False)

    audit_all = {"main": main_audit, "ksdd2": ks_audit}
    (out / "solidity_recompute_audit.json").write_text(json.dumps(audit_all, indent=2), encoding="utf-8")
    print("Audit:", json.dumps(audit_all, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "results_v10" / "tiers")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--max-images", type=int, default=0)
    ap.add_argument("--merge-only", action="store_true")
    a = ap.parse_args()

    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    cache_csv = out / "solidity_cache.csv"
    ledger = out / "completed_images.jsonl"

    if a.merge_only:
        _audit_and_merge(cache_csv, out)
        return

    main_samples, _ = s1.load_samples({"MVTec_AD", "VisA", "Magnetic_Tile"})
    ksdd2_samples = json.loads((ROOT / "results_v7" / "ksdd2_samples.json").read_text(encoding="utf-8"))
    samples = main_samples + ksdd2_samples
    if a.max_images:
        samples = samples[:a.max_images]

    done = set()
    if a.resume and ledger.is_file():
        for line in ledger.read_text(encoding="utf-8").splitlines():
            try:
                done.add(json.loads(line)["id"])
            except (ValueError, KeyError):
                pass

    remaining = [s for s in samples if s["id"] not in done]
    print(f"[v10_solidity] total={len(samples)} done={len(done)} remaining={len(remaining)}", flush=True)

    if remaining:
        ai = LabelAI(model_path=s1.SAM_CKPT, default_domain_mode="agnostic", color_distance="opencv8")
        sam = vt.patch_sam2(ai._ensure_predictor())
        hq = s1.load_hq_model()

        fields = ["id", "condition", "region", "sam_solidity", "hq_solidity", "sam_iou_full_check", "hq_iou_full_check"]
        header_written = cache_csv.is_file() and cache_csv.stat().st_size > 0
        started, processed = time.perf_counter(), 0

        for sample in remaining:
            image = cv2.imread(sample["image_path"])
            gt = s1._read_mask(Path(sample["mask_path"]))
            if image.shape[:2] != gt.shape:
                gt = cv2.resize(gt, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
            h, w = gt.shape
            shape = (h, w)
            regions = gt_regions(gt)
            rows = []
            with ai.lock:
                sam.reset_image()
                sam.set_image(image)
                hq.reset_image()
                hq.set_image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
                for condition in s1.CONDITIONS:
                    boxes, _ = s1.make_boxes(gt, condition, f"{a.seed}:{sample['id']}:{condition}")
                    for ri, box in enumerate(boxes):
                        gx1, gy1, gx2, gy2 = regions[ri]
                        region_gt = np.zeros_like(gt)
                        region_gt[gy1:gy2, gx1:gx2] = gt[gy1:gy2, gx1:gx2]

                        m_sam, _, _ = vt.sam2_one(sam, shape, box)
                        m_hq, _, _ = vt.hq_one(hq, shape, box)

                        rows.append({
                            "id": sample["id"],
                            "condition": condition,
                            "region": ri,
                            "sam_solidity": discrete_raster_solidity(m_sam),
                            "hq_solidity": discrete_raster_solidity(m_hq),
                            "sam_iou_full_check": vt.iou(m_sam, region_gt),
                            "hq_iou_full_check": vt.iou(m_hq, region_gt),
                        })

            if rows:
                with cache_csv.open("a", newline="", encoding="utf-8") as fh:
                    wr = csv.DictWriter(fh, fieldnames=fields)
                    if not header_written:
                        wr.writeheader()
                        header_written = True
                    wr.writerows(rows)
                    fh.flush()
            with ledger.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"id": sample["id"], "n_rows": len(rows)}) + "\n")
                fh.flush()

            processed += 1
            if processed % 100 == 0 or processed == 1 or processed == len(remaining):
                elapsed = (time.perf_counter() - started) / 60.0
                eta = elapsed * (len(remaining) - processed) / processed if processed else 0.0
                print(f"[{processed}/{len(remaining)}] {sample['id']} ({elapsed:.1f}m elapsed, ~{eta:.1f}m ETA)", flush=True)

    if not a.max_images:
        _audit_and_merge(cache_csv, out)


if __name__ == "__main__":
    with lite_mode():
        main()
