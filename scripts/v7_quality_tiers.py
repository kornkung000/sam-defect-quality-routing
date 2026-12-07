"""PaperV7 Phase 1: single-backbone vs cross-backbone quality features on the complete defect test sets.

For every image, box condition (pad10/pad30/pad50/jitter; identical boxes to Stage 1 / PaperV6, seed 2026)
and GT region, both frozen backbones are prompted:

  SAM 2.1-Small (Ultralytics) and HQ-SAM ViT-B (segment_anything_hq, default hq_token_only=False)
    * box                      -> target mask, native score (predicted IoU), stability score (from logits)
    * box + centre click       -> Tier-2 auxiliary
    * box, multimask mode      -> Tier-2 auxiliary (best-scoring output)
    * two jittered boxes       -> Tier-2 auxiliary (test-time prompt augmentation: box shrunk / grown by 10%)
    * box + 1..3 oracle clicks -> interactive-annotation baseline (clicks simulated from region GT)

Feature tiers (per target backbone; exact definitions in TIER1/TIER2/TIER3 below):
  Tier 1  pure single-backbone, no auxiliary prompt: geometry, native score, stability, saliency, image cues
  Tier 2  Tier 1 + agreement with the SAME backbone's click / multimask / jittered-box outputs
  Tier 3  Tier 2 + agreement with the OTHER backbone's box and click masks

Labels (per region):
  iou_full : IoU of the target mask with the region's GT over the whole image (primary; leakage outside the box counts)
  iou_box  : IoU restricted to the prompt box (the PaperV6 Table 11 definition; kept for reconciliation)

NOTE on HQ-SAM's score: segment_anything_hq returns the frozen SAM IoU-head prediction for the SAM mask token
(mask_decoder_hq.py), not a prediction for the fused SAM+HQ output mask. It is logged as hq_conf and described so.

Usage (repo root):
  .venv/Scripts/python.exe scripts/v7_quality_tiers.py --shard 0/2 --out results_v7/tiers/s0 --resume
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import stage1_benchmark_v6 as s1  # noqa: E402  (loaders, identical box generator, HQ-SAM loader)
from benchmark_v2_q1 import gt_regions  # noqa: E402
from label_ai import LabelAI  # noqa: E402
from mask_prompts import compute_saliency_map, _saliency_otsu_threshold  # noqa: E402
from benchmark_v2_q1 import PROFILE  # noqa: E402
from lite_paper_v6 import lite_mode  # noqa: E402

TIER1 = ["fill_box", "inside_frac", "area_img_frac", "n_cc", "solidity", "conf", "stability",
         "sal_in", "sal_out", "sal_enrich", "sal_f1", "lab_contrast", "edge_ratio"]
BOXF = ["box_log_area_frac", "box_aspect"]
TIER2_EXTRA = ["agree_click", "conf_click", "agree_mm", "conf_mm", "agree_tta", "conf_tta"]
TIER3_EXTRA = ["xagree_box", "xconf_box", "xagree_click"]


def iou(a, b) -> float:
    a, b = a > 0, b > 0
    u = int((a | b).sum())
    return float((a & b).sum() / u) if u else 0.0


# ----------------------------------------------------------------------------------------------- SAM 2.1 wrapper
def patch_sam2(pred):
    """Record native scores and stability (low-res logits, threshold 0, offset 1) before thresholding."""
    import torch
    from ultralytics.models.sam.amg import calculate_stability_score
    orig = pred.postprocess

    def pp(preds, img, orig_imgs):
        pm, ps = preds[0], preds[1]
        keep = ps > pred.args.conf
        with torch.no_grad():
            st = calculate_stability_score(pm.float(), pred.model.mask_threshold, 1.0)
        pred._v7_stab = st[keep].detach().cpu().numpy().astype(float)
        return orig(preds, img, orig_imgs)

    pred.postprocess = pp
    return pred


def sam2_call(pred, shape, **kw):
    """-> list of (mask uint8 0/255, score, stability)."""
    pred._v7_stab = np.zeros(0)
    r = pred(**kw)[0]
    out = []
    if r.masks is None or len(r.masks.data) == 0:
        return out
    for i in range(len(r.masks.data)):
        m = (r.masks.data[i].cpu().numpy() > 0.5).astype(np.uint8) * 255
        if m.shape != shape:
            m = cv2.resize(m, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
        c = float(r.boxes.conf[i].cpu()) if r.boxes is not None and len(r.boxes.conf) > i else 0.0
        s = float(pred._v7_stab[i]) if len(pred._v7_stab) > i else 0.0
        out.append((m, c, s))
    return out


def sam2_one(pred, shape, box, points=None, labels=None, multimask=False):
    kw = {"bboxes": [box], "multimask_output": multimask}
    if points is not None:
        kw["points"] = [points]
        kw["labels"] = [labels]
    o = sam2_call(pred, shape, **kw)
    if not o:
        return np.zeros(shape, np.uint8), 0.0, 0.0
    if multimask:
        return max(o, key=lambda t: t[1])
    return o[0]


# ----------------------------------------------------------------------------------------------- HQ-SAM wrapper
def hq_one(pred, shape, box, points=None, labels=None, multimask=False):
    import torch
    from ultralytics.models.sam.amg import calculate_stability_score
    kw = {"box": np.asarray(box, np.float32), "multimask_output": multimask}
    if points is not None:
        kw["point_coords"] = np.asarray(points, np.float32)
        kw["point_labels"] = np.asarray(labels, np.int32)
    masks, scores, low = pred.predict(**kw)
    if not len(masks):
        return np.zeros(shape, np.uint8), 0.0, 0.0
    i = int(np.argmax(scores))
    st = float(calculate_stability_score(torch.as_tensor(low[i:i + 1]).float(), 0.0, 1.0)[0])
    return masks[i].astype(np.uint8) * 255, float(scores[i]), st


# ----------------------------------------------------------------------------------------------- prompts
def tta_boxes(box, w, h):
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    out = []
    for f in (-0.10, 0.10):
        dx, dy = int(round(f * bw)), int(round(f * bh))
        nb = [max(0, x1 - dx), max(0, y1 - dy), min(w, x2 + dx), min(h, y2 + dy)]
        if nb[2] - nb[0] < 2 or nb[3] - nb[1] < 2:
            nb = list(box)
        out.append(nb)
    return out


def dt_peak(binary):
    d = cv2.distanceTransform(binary.astype(np.uint8), cv2.DIST_L2, 5)
    y, x = np.unravel_index(int(np.argmax(d)), d.shape)
    return [float(x), float(y)]


def oracle_clicks(call, shape, box, region_gt, k_max=3):
    """Standard NoC-style simulation: click 1 at the GT interior peak, then at the peak of the larger error.
    Returns a list of (iou_full, iou_box) after 1..k_max clicks."""
    x1, y1, x2, y2 = box
    g = region_gt > 0
    pts, labs, ious = [dt_peak(g)], [1], []
    for k in range(k_max):
        m, _, _ = call(box, pts, labs)
        ious.append((iou(m, region_gt), iou(m[y1:y2, x1:x2], region_gt[y1:y2, x1:x2])))
        if k == k_max - 1:
            break
        mb = m > 0
        fn, fp = g & ~mb, mb & ~g
        if not fn.any() and not fp.any():
            ious += [ious[-1]] * (k_max - 1 - k)
            break
        if fn.sum() >= fp.sum():
            pts.append(dt_peak(fn)); labs.append(1)
        else:
            pts.append(dt_peak(fp)); labs.append(0)
    return ious


# ----------------------------------------------------------------------------------------------- features
class ImageCache:
    def __init__(self, img):
        self.img = img
        self.lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        self.gmag = cv2.magnitude(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1))


def tier1_features(cache, box, m, conf, stab, sal):
    h, w = m.shape
    x1, y1, x2, y2 = box
    bm = np.zeros((h, w), bool)
    bm[y1:y2, x1:x2] = True
    mb = m > 0
    area = int(mb.sum())
    f = {"fill_box": float((mb & bm).sum() / max(1, bm.sum())),
         "inside_frac": float((mb & bm).sum() / max(1, area)),
         "area_img_frac": area / float(h * w)}
    n_cc, cc, stats, _ = cv2.connectedComponentsWithStats(mb.astype(np.uint8))
    f["n_cc"] = max(0, n_cc - 1)
    if n_cc > 1:
        big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        cnts, _ = cv2.findContours((cc == big).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        hull = cv2.convexHull(max(cnts, key=cv2.contourArea))
        f["solidity"] = float(stats[big, cv2.CC_STAT_AREA] / max(1.0, cv2.contourArea(hull)))
    else:
        f["solidity"] = 0.0
    f["conf"], f["stability"] = conf, stab
    score, roi, sup = sal
    m_roi, out_roi = mb & roi, roi & ~mb
    f["sal_in"] = float(score[m_roi].mean()) if m_roi.any() else 0.0
    f["sal_out"] = float(score[out_roi].mean()) if out_roi.any() else 0.0
    f["sal_enrich"] = (f["sal_in"] + 1.0) / (f["sal_out"] + 1.0)
    f["sal_f1"] = (2.0 * float((m_roi & sup).sum()) / max(1.0, float(m_roi.sum() + sup.sum()))) if sup is not None else 0.0
    band = cv2.dilate(mb.astype(np.uint8), np.ones((19, 19), np.uint8)) > 0
    band &= ~mb
    f["lab_contrast"] = float(np.linalg.norm(cache.lab[mb].mean(0) - cache.lab[band].mean(0))) if (mb.any() and band.any()) else 0.0
    edge = cv2.morphologyEx(mb.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    f["edge_ratio"] = float(cache.gmag[edge].mean() / max(1e-3, cache.gmag[bm].mean())) if edge.any() else 0.0
    f["box_log_area_frac"] = float(np.log(max(1, (x2 - x1) * (y2 - y1)) / float(h * w)))
    f["box_aspect"] = float(max(x2 - x1, y2 - y1) / max(1, min(x2 - x1, y2 - y1)))
    return f


def saliency(img, box):
    score, roi, _ring = compute_saliency_map(img, box, denoise=True)
    s_roi = score[roi]
    sup = ((score >= _saliency_otsu_threshold(s_roi, 14.0)) & roi) if (s_roi.size and float(s_roi.max()) > 0) else None
    return score, roi, sup


# ----------------------------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=["MVTec_AD", "VisA", "Magnetic_Tile"])
    ap.add_argument("--conditions", nargs="*", default=list(s1.CONDITIONS))
    ap.add_argument("--shard", default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--max-images", type=int, default=0)
    ap.add_argument("--samples-json", type=Path, default=None, help="optional external sample list (held-out data)")
    ap.add_argument("--no-lite", action="store_true")
    a = ap.parse_args()

    if a.samples_json:
        samples = json.loads(a.samples_json.read_text(encoding="utf-8"))
        coverage = {"external": len(samples)}
    else:
        samples, coverage = s1.load_samples(set(a.datasets))
        if "MVTec_AD" in a.datasets and "MVTec_AD" not in coverage:
            raise SystemExit("Full MVTec AD not found")
    if a.max_images:
        samples = samples[:a.max_images]
    if a.shard:
        k, n = (int(x) for x in a.shard.split("/"))
        samples = [s for i, s in enumerate(samples) if i % n == k]
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    csv_path, ledger = out / "tiers.csv", out / "completed_images.jsonl"
    done = set()
    if a.resume and ledger.is_file():
        for line in ledger.read_text(encoding="utf-8").splitlines():
            try:
                done.add(json.loads(line)["id"])
            except (ValueError, KeyError):
                pass

    ai = LabelAI(model_path=s1.SAM_CKPT, default_domain_mode="agnostic", color_distance="opencv8")
    sam = patch_sam2(ai._ensure_predictor())
    hq = s1.load_hq_model()
    (out / "run_metadata.json").write_text(json.dumps({
        "purpose": "PaperV7 Phase 1 tiered quality features (SAM 2.1-S and HQ-SAM ViT-B)",
        "coverage": coverage, "conditions": a.conditions, "shard": a.shard, "seed": a.seed,
        "tier1": TIER1, "box_features": BOXF, "tier2_extra": TIER2_EXTRA, "tier3_extra": TIER3_EXTRA,
        "labels": {"iou_full": "IoU vs region GT over the whole image", "iou_box": "IoU inside the prompt box (V6)"},
        "hq_conf_note": "segment_anything_hq iou_predictions = frozen SAM IoU head for the SAM mask token",
        "stability": "IoU of low-res logits thresholded at +1 and -1 (offset 1.0, threshold 0)",
        "tta": "box shrunk and grown by 10% of its width/height per side",
        "oracle_clicks": "click 1 at GT distance-transform peak; then peak of larger error (FN positive / FP negative)",
    }, indent=2), encoding="utf-8")

    started, processed, header = time.perf_counter(), 0, None
    if csv_path.is_file() and a.resume:
        with csv_path.open(encoding="utf-8") as fh:
            header = next(csv.reader(fh), None)
    for sample in samples:
        if sample["id"] in done:
            continue
        image = cv2.imread(sample["image_path"])
        gt = s1._read_mask(Path(sample["mask_path"]))
        if image.shape[:2] != gt.shape:
            gt = cv2.resize(gt, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
        h, w = gt.shape
        shape = (h, w)
        regions = gt_regions(gt)
        cache = ImageCache(image)
        rows = []
        with ai.lock:
            sam.reset_image()
            sam.set_image(image)
            hq.reset_image()
            hq.set_image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            for condition in a.conditions:
                boxes, boxmeta = s1.make_boxes(gt, condition, f"{a.seed}:{sample['id']}:{condition}")
                for ri, box in enumerate(boxes):
                    gx1, gy1, gx2, gy2 = regions[ri]
                    region_gt = np.zeros_like(gt)
                    region_gt[gy1:gy2, gx1:gx2] = gt[gy1:gy2, gx1:gx2]
                    x1, y1, x2, y2 = box
                    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                    sal = saliency(image, box)
                    res = {}
                    for name, one in (("sam", lambda b, p=None, l=None, mm=False: sam2_one(sam, shape, b, p, l, mm)),
                                      ("hq", lambda b, p=None, l=None, mm=False: hq_one(hq, shape, b, p, l, mm))):
                        m, c, s = one(box)
                        mc, cc_, _ = one(box, [[cx, cy]], [1])
                        mm, cmm, _ = one(box, mm=True)
                        tta = [one(tb) for tb in tta_boxes(box, w, h)]
                        orc = oracle_clicks(lambda b, p, l: one(b, p, l), shape, box, region_gt)
                        res[name] = dict(m=m, c=c, s=s, mc=mc, cc=cc_, mm=mm, cmm=cmm, tta=tta, orc=orc)
                    row = {"id": sample["id"], "suite": sample["suite"], "category": sample["category"],
                           "defect": sample.get("defect", ""), "condition": condition, "region": ri,
                           "box": json.dumps(box), "box_gt_coverage": boxmeta[ri]["box_gt_coverage"],
                           "gt_area_px": int((region_gt > 0).sum()), "gt_area_frac": float((region_gt > 0).sum()) / (h * w)}
                    for name, other in (("sam", "hq"), ("hq", "sam")):
                        r, o = res[name], res[other]
                        f = tier1_features(cache, box, r["m"], r["c"], r["s"], sal)
                        f["agree_click"], f["conf_click"] = iou(r["m"], r["mc"]), r["cc"]
                        f["agree_mm"], f["conf_mm"] = iou(r["m"], r["mm"]), r["cmm"]
                        f["agree_tta"] = float(np.mean([iou(r["m"], t[0]) for t in r["tta"]]))
                        f["conf_tta"] = float(np.mean([t[1] for t in r["tta"]]))
                        f["xagree_box"], f["xconf_box"] = iou(r["m"], o["m"]), o["c"]
                        f["xagree_click"] = iou(r["m"], o["mc"])
                        for kf, v in f.items():
                            row[f"{name}_{kf}"] = v
                        row[f"{name}_iou_full"] = iou(r["m"], region_gt)
                        row[f"{name}_iou_box"] = iou(r["m"][y1:y2, x1:x2], region_gt[y1:y2, x1:x2])
                        row[f"{name}_click_iou_full"] = iou(r["mc"], region_gt)
                        row[f"{name}_click_iou_box"] = iou(r["mc"][y1:y2, x1:x2], region_gt[y1:y2, x1:x2])
                        row[f"{name}_mm_iou_full"] = iou(r["mm"], region_gt)
                        row[f"{name}_mm_iou_box"] = iou(r["mm"][y1:y2, x1:x2], region_gt[y1:y2, x1:x2])
                        for k, (vf, vb) in enumerate(r["orc"], 1):
                            row[f"{name}_oracle{k}_iou_full"] = vf
                            row[f"{name}_oracle{k}_iou_box"] = vb
                    rows.append(row)
        if not a.no_lite:
            for row in rows:
                box = json.loads(row["box"])
                x1, y1, x2, y2 = box
                gx1, gy1, gx2, gy2 = regions[row["region"]]
                region_gt = np.zeros_like(gt)
                region_gt[gy1:gy2, gx1:gx2] = gt[gy1:gy2, gx1:gx2]
                try:
                    m, prov = ai.segment_cross_domain(image, box, profile=PROFILE)
                    row["lite_error"] = ""
                except Exception as exc:  # keep the row
                    m, prov = np.zeros_like(gt), {}
                    row["lite_error"] = f"{type(exc).__name__}: {exc}"
                row["lite_iou_full"] = iou(m, region_gt)
                row["lite_iou_box"] = iou(m[y1:y2, x1:x2], region_gt[y1:y2, x1:x2])
                row["lite_layer"] = prov.get("layer", "") if isinstance(prov, dict) else ""
                row["lite_rollback"] = int(bool(prov.get("rollback_triggered", False))) if isinstance(prov, dict) else 0
        if rows:
            if header is None:
                header = list(rows[0].keys())
                with csv_path.open("w", newline="", encoding="utf-8") as fh:
                    csv.writer(fh).writerow(header)
            with csv_path.open("a", newline="", encoding="utf-8") as fh:
                wr = csv.DictWriter(fh, fieldnames=header, extrasaction="ignore")
                wr.writerows(rows)
        with ledger.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"id": sample["id"], "n_rows": len(rows)}) + "\n")
        processed += 1
        if processed % 20 == 0 or processed == 1:
            print(f"[{processed}/{len(samples)}] {sample['id']}; {(time.perf_counter() - started) / 60:.1f} min", flush=True)
    print(f"Saved {csv_path}", flush=True)


if __name__ == "__main__":
    with lite_mode():  # 2labelai-Lite = CLAHE off + legacy single seed (affects segment_cross_domain only)
        main()
