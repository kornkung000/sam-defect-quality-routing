"""V17 Experiment B1, step 1: re-generate the per-region masks of the V10/V12 benchmark and save 4-channel crops.

The V10 tiers stored only features, not masks. This script runs the SAME boxes (s1.make_boxes, seed 2026) through the
SAME model calls as the original generators and checks every re-generated mask against the stored IoU:
  sam   SAM 2.1-S   vt.sam2_one, LabelAI/Ultralytics, BGR        stored: results_v10/tiers/tiers_{main,ksdd2}.csv sam_iou_full
  hq    HQ-SAM B    vt.hq_one, RGB                               stored: same files, hq_iou_full
  samL  SAM 2.1-L   vt.sam2_one with models/sam2.1_l.pt, BGR      stored: results_v10/sam2l/sam2l_tiers.csv samL_iou_full
  sam1  SAM 1 B     v12 hq_and_sam1_one (vanilla decoder path)   stored: results_v12/sam1_metaseg/sam1_metaseg_{main,ksdd2}.csv
If any |IoU difference| > 1e-4 the run STOPS and writes the offending rows to mismatch_<model>.csv (plan rule).

Crop (fixed before any B1 result; deviation log of ANALYSIS_PLAN.md): the bounding rectangle of the prompt box united
with the mask's own bounding box, grown by 20 % (10 % of width/height per side, at least 8 px), clipped to the
image, resized to 128 x 128 (RGB: INTER_AREA when shrinking, INTER_LINEAR when enlarging; mask: same interpolation
on 0/255, stored as uint8). Without the union, mask leakage outside the box would be invisible to the network while
T1-L sees it through inside_frac.

Outputs (results_v17/B/b1_masks/):
  <model>_<part>_crops.npy   uint8 [N, 128, 128, 4] (B, G, R, mask), row order = <model>_<part>_index.csv
  <model>_<part>_index.csv   id, suite, category, condition, region, box, crop, iou_full (re-computed), iou_stored, diff
  verify.json                max |diff| per model and part, number of rows, run time, environment
Resumable per (model, part). GPU job: run it after Experiment A has finished.

Usage (from bananafinisforjernal/):
  .venv/Scripts/python.exe scripts/v17_expB1_export.py --models sam hq samL sam1 --parts main ksdd2
  .venv/Scripts/python.exe scripts/v17_expB1_export.py --models sam hq --parts main --max-images 5 --out <scratch>   # smoke test
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import stage1_benchmark_v6 as s1  # noqa: E402
import v7_quality_tiers as vt  # noqa: E402
from benchmark_v2_q1 import gt_regions  # noqa: E402

SEED = 2026
SIZE = 128
TOL = 1e-4
OUT = ROOT / "results_v17" / "B" / "b1_masks"
KSDD2_JSON = ROOT / "results_v7" / "ksdd2_samples.json"
STORED = {
    ("sam", "main"): (ROOT / "results_v10/tiers/tiers_main.csv", "sam_iou_full"),
    ("sam", "ksdd2"): (ROOT / "results_v10/tiers/tiers_ksdd2.csv", "sam_iou_full"),
    ("hq", "main"): (ROOT / "results_v10/tiers/tiers_main.csv", "hq_iou_full"),
    ("hq", "ksdd2"): (ROOT / "results_v10/tiers/tiers_ksdd2.csv", "hq_iou_full"),
    ("samL", "main"): (ROOT / "results_v10/sam2l/sam2l_tiers.csv", "samL_iou_full"),
    ("samL", "ksdd2"): (ROOT / "results_v10/sam2l/sam2l_tiers.csv", "samL_iou_full"),
    ("sam1", "main"): (ROOT / "results_v12/sam1_metaseg/sam1_metaseg_main.csv", "sam1_iou_full"),
    ("sam1", "ksdd2"): (ROOT / "results_v12/sam1_metaseg/sam1_metaseg_ksdd2.csv", "sam1_iou_full"),
}


def crop_rect(box, m: np.ndarray, h: int, w: int):
    x1, y1, x2, y2 = box
    ys, xs = np.nonzero(m)
    if len(xs):
        x1, y1, x2, y2 = min(x1, int(xs.min())), min(y1, int(ys.min())), max(x2, int(xs.max()) + 1), max(y2, int(ys.max()) + 1)
    px, py = max(8, int(round(0.1 * (x2 - x1)))), max(8, int(round(0.1 * (y2 - y1))))
    return max(0, x1 - px), max(0, y1 - py), min(w, x2 + px), min(h, y2 + py)


def make_crop(img: np.ndarray, m: np.ndarray, r) -> np.ndarray:
    x1, y1, x2, y2 = r
    shrink = (x2 - x1) >= SIZE and (y2 - y1) >= SIZE
    it = cv2.INTER_AREA if shrink else cv2.INTER_LINEAR
    a = cv2.resize(img[y1:y2, x1:x2], (SIZE, SIZE), interpolation=it)
    b = cv2.resize(m[y1:y2, x1:x2], (SIZE, SIZE), interpolation=it)
    return np.dstack([a, b]).astype(np.uint8)


class Runner:
    def __init__(self, model: str):
        self.model = model
        if model == "hq" or model == "sam1":
            self.pred = s1.load_hq_model()
        else:
            from label_ai import LabelAI
            ck = s1.SAM_CKPT if model == "sam" else ROOT / "models" / "sam2.1_l.pt"
            self.ai = LabelAI(model_path=ck, default_domain_mode="agnostic", color_distance="opencv8")
            self.pred = vt.patch_sam2(self.ai._ensure_predictor())

    def set_image(self, img):
        self.pred.reset_image()
        self.pred.set_image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if self.model in ("hq", "sam1") else img)

    def mask(self, shape, box) -> np.ndarray:
        if self.model == "hq":
            return vt.hq_one(self.pred, shape, box)[0]
        if self.model == "sam1":
            from v12_sam1_and_metaseg import hq_and_sam1_one
            import torch
            with torch.no_grad():
                return hq_and_sam1_one(self.pred, shape, box)[1][0]
        return vt.sam2_one(self.pred, shape, box)[0]


def samples_for(part: str):
    if part == "main":
        return s1.load_samples({"MVTec_AD", "VisA", "Magnetic_Tile"})[0]
    return json.loads(KSDD2_JSON.read_text(encoding="utf-8"))


def run(model: str, part: str, out: Path, max_images: int, suites=None) -> dict:
    tag = f"{model}_{part}"
    if (out / f"{tag}_index.csv").is_file():
        print(f"[skip] {tag}", flush=True)
        return json.loads((out / f"{tag}_meta.json").read_text(encoding="utf-8"))
    path, col = STORED[(model, part)]
    st = pd.read_csv(path).drop_duplicates(["id", "condition", "region"], keep="last")
    if model == "samL":
        st = st[(st.suite == "KSDD2") == (part == "ksdd2")]
    st = st.set_index(["id", "condition", "region"])[col]
    samples = samples_for(part)
    if suites:
        samples = [s for s in samples if s["suite"] in suites]
    if max_images:
        samples = samples[:max_images]
    run_ = Runner(model)
    rows, crops, t0 = [], [], time.perf_counter()
    for k, s in enumerate(samples, 1):
        img = cv2.imread(s["image_path"])
        gt = s1._read_mask(Path(s["mask_path"]))
        if img.shape[:2] != gt.shape:
            gt = cv2.resize(gt, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        h, w = gt.shape
        regions = gt_regions(gt)
        run_.set_image(img)
        for cond in s1.CONDITIONS:
            boxes, _ = s1.make_boxes(gt, cond, f"{SEED}:{s['id']}:{cond}")
            for ri, box in enumerate(boxes):
                gx1, gy1, gx2, gy2 = regions[ri]
                r_gt = np.zeros_like(gt)
                r_gt[gy1:gy2, gx1:gx2] = gt[gy1:gy2, gx1:gx2]
                m = run_.mask((h, w), box)
                v = vt.iou(m, r_gt)
                ref = float(st.loc[(s["id"], cond, ri)])
                r = crop_rect(box, m > 0, h, w)
                crops.append(make_crop(img, m, r))
                rows.append({"id": s["id"], "suite": s["suite"], "category": s["category"], "condition": cond, "region": ri,
                             "box": json.dumps([int(x) for x in box]), "crop": json.dumps([int(x) for x in r]),
                             "iou_full": round(v, 6), "iou_stored": ref, "diff": abs(v - ref)})
        if k % 200 == 0 or k == len(samples):
            print(f"  [{tag}] {k}/{len(samples)} images, {len(rows)} regions, {(time.perf_counter() - t0) / 60:.1f} min", flush=True)
    idx = pd.DataFrame(rows)
    bad = idx[idx["diff"] > TOL]
    meta = {"model": model, "part": part, "n_rows": int(len(idx)), "n_stored": int(len(st)) if not max_images else None,
            "max_abs_diff": float(idx["diff"].max()), "n_over_tol": int(len(bad)), "tol": TOL, "sec": round(time.perf_counter() - t0, 1),
            "stored_source": str(path.relative_to(ROOT)), "stored_column": col, "max_images": max_images, "suites": suites}
    if len(bad):
        bad.to_csv(out / f"mismatch_{tag}.csv", index=False)
        (out / f"{tag}_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
        raise SystemExit(f"STOP: {len(bad)} regions of {tag} differ from the stored IoU by more than {TOL} (see mismatch_{tag}.csv)")
    if not max_images and not suites and len(idx) != len(st):
        raise SystemExit(f"STOP: {tag} has {len(idx)} rows, stored table has {len(st)}")
    np.save(out / f"{tag}_crops.npy", np.stack(crops))
    idx.to_csv(out / f"{tag}_index.csv", index=False)
    (out / f"{tag}_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"[ok] {tag}: {len(idx)} regions, max |diff| {meta['max_abs_diff']:.2e}", flush=True)
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["sam", "hq", "samL", "sam1"])
    ap.add_argument("--parts", nargs="+", default=["main", "ksdd2"])
    ap.add_argument("--max-images", type=int, default=0)
    ap.add_argument("--suites", nargs="*", default=None, help="smoke tests only")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    import torch
    import ultralytics
    res = {"env": {"python": platform.python_version(), "torch": torch.__version__, "ultralytics": ultralytics.__version__,
                   "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None},
           "seed_boxes": SEED, "crop_size": SIZE, "tolerance": TOL, "runs": {}}
    for mdl in a.models:
        for part in a.parts:
            res["runs"][f"{mdl}_{part}"] = run(mdl, part, a.out, a.max_images, a.suites)
            (a.out / "verify.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
