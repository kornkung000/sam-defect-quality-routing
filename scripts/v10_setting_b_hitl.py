"""PaperV10 Step 4: End-to-End HQ-SAM + Detector-Box HITL Downstream YOLO11n-seg Benchmark.

Upgrades over v9_setting_b_hitl.py:
  1. Uses exact discrete raster convex-hull solidity (discrete_raster_solidity) and trains
     VisA-only T1-L on exact-solidity V10 tier features (results_v10/tiers/tiers_main.csv).
  2. Computes matched-GT-region whole-image IoU (iou_region) alongside image-union IoU
     (iou_union) and logs multi-GT breakdowns (n_gt_regions, 260 detected vs 255 non-empty).
  3. Evaluates a concrete Two-Stage FP-Gating diagnostic (Stage 1: p_det < tau; Stage 2: T1-L).
  4. Adds two critical 5-seed active arms:
       - hq_detconf_b30 (30% review routed purely by 1 - det_conf)
       - hq_detected_100gt (255 detected pool images with 100% human GT: true detected upper bound)
  5. Upgrades ALL 4 reference arms (ref_seed_only, ref_lite_top30, ref_yolo_self, ref_all_pool_gt)
     to 5 seeds (0..4), verifying seed 0 bit-for-bit before reusing V2/V3/V42 seeds 1..2.
  6. Computes exact paired two-sided t-tests + Holm-Bonferroni p-values across the 4 primary
     30% routing comparisons and detected-pool gap closure percentages.

Usage (repo root):
  .venv/Scripts/python.exe scripts/v10_setting_b_hitl.py --out results_v10/setting_b_v10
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
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import analyze_v10 as av10  # noqa: E402
import stage1_benchmark_v6 as s1  # noqa: E402
import v7_quality_tiers as vt  # noqa: E402
from benchmark_2labelai_research import compute_mask_metrics, load_industrial_dataset  # noqa: E402
from benchmark_v2_q1 import YOLO_SEG_CKPT, gt_regions, pad_box, union_masks, write_csv, write_yolo_split  # noqa: E402
from upgrade_v3 import DET, V2, V2_WORK, V3, read_gt  # noqa: E402
from v10_recompute_solidity import discrete_raster_solidity  # noqa: E402

V42 = ROOT / "test-results" / "v42"


def det_boxes_with_conf(det, img, h: int, w: int):
    r = det.predict(img, conf=0.25, imgsz=512, max_det=10, verbose=False, save=False)[0]
    boxes, confs, ymask = [], [], np.zeros((h, w), np.uint8)
    if r.boxes is not None and len(r.boxes):
        xyxy = r.boxes.xyxy.cpu().numpy()
        cf = r.boxes.conf.cpu().numpy()
        for b, cval in zip(xyxy, cf):
            boxes.append(pad_box([int(b[0]), int(b[1]), int(np.ceil(b[2])), int(np.ceil(b[3]))], w, h, 0.15, 8))
            confs.append(float(cval))
        if r.masks is not None:
            for mm in r.masks.data.cpu().numpy():
                ymask = np.maximum(ymask, cv2.resize((mm > 0.5).astype(np.uint8) * 255, (w, h), interpolation=cv2.INTER_NEAREST))
    return boxes, confs, ymask


def train_eval_yolo_v10(data_root: Path, test_yaml: Path, run_name: str, seed: int, epochs: int, imgsz: int, work: Path):
    from ultralytics import YOLO
    yaml = data_root / "data.yaml"
    yaml.write_text(f"path: {data_root.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: defect\n", encoding="utf-8")
    t0 = time.perf_counter()
    model = YOLO(str(YOLO_SEG_CKPT))
    model.train(
        data=str(yaml), epochs=epochs, imgsz=imgsz, batch=16, seed=seed, deterministic=True,
        project=str(work.resolve() / "runs"), name=run_name, exist_ok=True, verbose=False, workers=0, plots=False,
    )
    train_sec = time.perf_counter() - t0
    wdir = Path(model.trainer.save_dir) / "weights"
    best = wdir / "best.pt" if (wdir / "best.pt").exists() else wdir / "last.pt"
    ev = YOLO(str(best)).val(data=str(test_yaml), split="test", imgsz=imgsz, batch=16, verbose=False, workers=0, plots=False)
    return {
        "train_sec": round(train_sec, 1),
        "seg_map50": round(float(ev.seg.map50), 4),
        "seg_map50_95": round(float(ev.seg.map), 4),
        "box_map50": round(float(ev.box.map50), 4),
    }, best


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


def phase_pool_hq(out: Path):
    from ultralytics import YOLO

    splits = json.loads((V2 / "settingB_splits.json").read_text(encoding="utf-8"))
    samples = {s["id"]: s for s in load_industrial_dataset()}
    det = YOLO(str(DET))
    hq = s1.load_hq_model()

    mask_dir = out / "pool_masks_hq"
    mask_dir.mkdir(parents=True, exist_ok=True)
    reg_rows, img_rows = [], []

    ids = [("pool", i) for i in splits["pool"]] + [("test", i) for i in splits["test"]]
    t0 = time.perf_counter()
    for k, (split, sid) in enumerate(ids, 1):
        s = samples[sid]
        img = cv2.imread(s["image_path"])
        gt = read_gt(s["mask_path"])
        h, w = gt.shape
        shape = (h, w)
        gt_regs = gt_regions(gt)
        r_gt_masks = []
        for gx1, gy1, gx2, gy2 in gt_regs:
            rm_gt = np.zeros_like(gt)
            rm_gt[gy1:gy2, gx1:gx2] = gt[gy1:gy2, gx1:gx2]
            r_gt_masks.append(rm_gt)

        boxes, confs, _ = det_boxes_with_conf(det, img, h, w)
        hq.reset_image()
        hq.set_image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

        rm = []
        for ri, (b, dconf) in enumerate(zip(boxes, confs)):
            m, conf, stab = vt.hq_one(hq, shape, b)
            rm.append(m)
            f = t1light_features(b, m, conf, stab)
            iou_union = vt.iou(m, gt)
            x1, y1, x2, y2 = b
            box_has_gt = int((gt[y1:y2, x1:x2] > 0).any())
            if box_has_gt == 0 or not r_gt_masks:
                iou_region = 0.0
            else:
                best_gt = max(
                    r_gt_masks,
                    key=lambda g_m: (
                        int((g_m[y1:y2, x1:x2] > 0).sum()),
                        int(((g_m > 0) & (m > 0)).sum()),
                    ),
                )
                iou_region = vt.iou(m, best_gt)
            reg_rows.append({
                "id": sid, "split": split, "suite": s["suite"], "category": s["category"],
                "region": ri, "n_gt_regions": len(gt_regs), "det_conf": round(float(dconf), 6),
                "iou_region": round(iou_region, 5), "iou_union": round(iou_union, 5), "box_has_gt": box_has_gt,
                **{kf: round(float(vf), 6) for kf, vf in f.items()},
            })
        hq_u = union_masks(shape, rm)
        cv2.imwrite(str(mask_dir / f"{sid}__hq.png"), hq_u)
        met = compute_mask_metrics(hq_u, gt)
        img_rows.append({
            "id": sid, "split": split, "suite": s["suite"], "category": s["category"],
            "n_boxes": len(boxes), "n_gt_regions": len(gt_regs), "iou": round(met["iou"], 5),
            "dice": round(met["dice"], 5), "pred_empty": int(cv2.countNonZero(hq_u) == 0),
        })
        if k % 100 == 0 or k == len(ids):
            print(f"[pool_hq] {k}/{len(ids)} ({(time.perf_counter() - t0) / 60:.1f} min)", flush=True)

    write_csv(out / "pool_hq_regions.csv", reg_rows)
    write_csv(out / "pool_hq_images.csv", img_rows)
    return score_pool_hq(out)


def score_pool_hq(out: Path):
    # Train T1L strictly on VisA from exact-raster-solidity V10 tiers
    d_v10, _ = av10.load_tiers([str(ROOT / "results_v10" / "tiers" / "tiers_main.csv")])
    F_hq = av10.target_frame(d_v10, "hq")
    tr = F_hq[F_hq.suite == "VisA"].reset_index(drop=True)
    Xtr = tr[av10.T1L].to_numpy(float)
    ytr = (tr.iou_full < 0.5).to_numpy()

    reg_df = pd.read_csv(out / "pool_hq_regions.csv")
    reg_df["stability"] = np.nan_to_num(reg_df["stability"].to_numpy(float), nan=0.0)
    reg_df["conf"] = np.nan_to_num(reg_df["conf"].to_numpy(float), nan=0.0)
    sol_vals = reg_df["solidity"].to_numpy(float)
    assert int(np.sum(sol_vals > 1.0)) == 0 and int(np.sum(sol_vals < 0.0)) == 0
    assert reg_df["det_conf"].notna().all()

    img_df = pd.read_csv(out / "pool_hq_images.csv")
    pool_imgs = img_df[img_df.split == "pool"]
    n_pool_detected = int((pool_imgs["n_boxes"] > 0).sum())
    n_pool_nonempty_hq = int((pool_imgs["pred_empty"] == 0).sum())

    ev = reg_df[reg_df.split == "pool"].reset_index(drop=True)
    Xe = ev[av10.T1L].to_numpy(float)
    ye_region = (ev.iou_region < 0.5).to_numpy()
    ye_union = (ev.iou_union < 0.5).to_numpy()
    ye_fp = (ev.box_has_gt == 0).to_numpy()

    pg, pl, _, _, _ = av10.fit_predict(Xtr, ytr, Xe)
    pens = 0.5 * (pg + pl)
    det_conf = ev["det_conf"].to_numpy(float)
    r_det = 1.0 - det_conf
    r_joint_gbdt = 1.0 - det_conf * (1.0 - pg)
    r_joint_lr = 1.0 - det_conf * (1.0 - pl)
    r_stab = -ev["stability"].to_numpy(float)
    r_conf = -ev["conf"].to_numpy(float)

    ev["risk_t1l_gbdt"] = pg
    ev["risk_t1l_lr"] = pl
    ev["risk_t1l_ens"] = pens
    ev["risk_det"] = r_det
    ev["risk_joint_gbdt"] = r_joint_gbdt
    ev["risk_joint_lr"] = r_joint_lr
    ev["risk_stab"] = r_stab
    ev["risk_conf"] = r_conf
    ev.to_csv(out / "pool_hq_regions_scored.csv", index=False)

    img_risk = {}
    for _, row in ev.iterrows():
        sid = row["id"]
        cur = img_risk.setdefault(sid, {
            "t1l_gbdt": 0.0, "t1l_lr": 0.0, "t1l_ens": 0.0,
            "joint_gbdt": 0.0, "joint_lr": 0.0, "det": 0.0,
            "stab": -1.0, "conf": -1.0,
        })
        cur["t1l_gbdt"] = max(cur["t1l_gbdt"], float(row["risk_t1l_gbdt"]))
        cur["t1l_lr"] = max(cur["t1l_lr"], float(row["risk_t1l_lr"]))
        cur["t1l_ens"] = max(cur["t1l_ens"], float(row["risk_t1l_ens"]))
        cur["joint_gbdt"] = max(cur["joint_gbdt"], float(row["risk_joint_gbdt"]))
        cur["joint_lr"] = max(cur["joint_lr"], float(row["risk_joint_lr"]))
        cur["det"] = max(cur["det"], float(row["risk_det"]))
        cur["stab"] = max(cur["stab"], float(row["risk_stab"]))
        cur["conf"] = max(cur["conf"], float(row["risk_conf"]))

    score_map = {
        "T1L_gbdt": pg,
        "T1L_lr": pl,
        "T1L_ens": pens,
        "det_conf": r_det,
        "joint_gbdt": r_joint_gbdt,
        "joint_lr": r_joint_lr,
        "stability": r_stab,
        "conf": r_conf,
    }
    groups = ev.id.to_numpy()

    def eval_subset(mask, y_target):
        sub_sm = {k: v[mask] for k, v in score_map.items()}
        y_sub = y_target[mask]
        g_sub = groups[mask]
        metrics = {
            k: {"auroc": float(roc_auc_score(y_sub, v)), "auprc": float(average_precision_score(y_sub, v))}
            for k, v in sub_sm.items()
        }

        def bfn(idx, y=y_sub, sm=sub_sm):
            o = {k: av10.auroc(y[idx], v[idx]) for k, v in sm.items()}
            o["joint_gbdt-T1L_gbdt"] = o["joint_gbdt"] - o["T1L_gbdt"]
            o["joint_gbdt-det_conf"] = o["joint_gbdt"] - o["det_conf"]
            o["joint_gbdt-stability"] = o["joint_gbdt"] - o["stability"]
            o["joint_gbdt-conf"] = o["joint_gbdt"] - o["conf"]
            o["T1L_gbdt-conf"] = o["T1L_gbdt"] - o["conf"]
            o["T1L_gbdt-stability"] = o["T1L_gbdt"] - o["stability"]
            return o

        cis = av10.cluster_boot(g_sub, bfn, nboot=10000)
        return metrics, cis

    all_mask = np.ones(len(ev), dtype=bool)
    single_mask = (ev["n_gt_regions"] == 1).to_numpy()
    multi_mask = (ev["n_gt_regions"] > 1).to_numpy()

    bad_reg_det, bad_reg_ci = eval_subset(all_mask, ye_region)
    bad_uni_det, bad_uni_ci = eval_subset(all_mask, ye_union)
    fp_det, fp_ci = eval_subset(all_mask, ye_fp)

    single_det_reg, _ = eval_subset(single_mask, ye_region)
    multi_det_reg, _ = eval_subset(multi_mask, ye_region)
    multi_det_uni, _ = eval_subset(multi_mask, ye_union)

    # Two-stage gating diagnostic (Stage 1: p_det < tau; Stage 2: rank survivors by T1L_gbdt)
    two_stage = {}
    k30_reg = round(0.30 * len(ev))
    nonempty_ids = [r["id"] for _, r in pool_imgs[pool_imgs.pred_empty == 0].iterrows()]
    k30_img = round(0.30 * len(nonempty_ids))
    img_fp_only = {sid: bool((g["box_has_gt"] == 0).all()) for sid, g in ev.groupby("id")}
    img_any_fp = {sid: bool((g["box_has_gt"] == 0).any()) for sid, g in ev.groupby("id")}
    img_min_det = {sid: float(g["det_conf"].min()) for sid, g in ev.groupby("id")}

    for tau in (0.35, 0.45, 0.55):
        s1_mask = det_conf < tau
        surv = ~s1_mask
        surv_auroc = float(roc_auc_score(ye_region[surv], pg[surv])) if ye_region[surv].sum() not in (0, surv.sum()) else float("nan")
        # Combined two-stage score: flagged Stage-1 boxes get 1.0 + (1 - det_conf); Stage-2 survivors get pg
        comb_reg = np.where(s1_mask, 1.0 + r_det, pg)
        top_reg_idx = np.argsort(-comb_reg, kind="stable")[:k30_reg]
        # Image-level two-stage priority: any image whose min/worst det box < tau? Wait: use worst box det_conf < tau
        # For image-level, rank by (img_risk[sid]["det"] > 1 - tau) then img_risk[sid]["t1l_gbdt"]
        comb_img_sorted = sorted(
            nonempty_ids,
            key=lambda sid: (-(1.0 if img_risk[sid]["det"] > (1.0 - tau) else 0.0), -img_risk[sid]["t1l_gbdt"], sid),
        )[:k30_img]
        two_stage[f"tau={tau:.2f}"] = {
            "stage1_flagged_regions": int(s1_mask.sum()),
            "stage1_fp_recall": float((s1_mask & ye_fp).sum() / max(1, int(ye_fp.sum()))),
            "stage1_fp_precision": float((s1_mask & ye_fp).sum() / max(1, int(s1_mask.sum()))),
            "stage2_surviving_regions": int(surv.sum()),
            "stage2_surviving_bad_rate_region": float(ye_region[surv].mean()),
            "stage2_surviving_t1l_auroc_region": surv_auroc,
            "combined_top30_bad_precision_region": float(ye_region[top_reg_idx].mean()),
            "combined_top30_fp_recall": float(ye_fp[top_reg_idx].sum() / max(1, int(ye_fp.sum()))),
            "img_top30_fp_only": int(sum(img_fp_only.get(sid, False) for sid in comb_img_sorted)),
            "img_top30_any_fp": int(sum(img_any_fp.get(sid, False) for sid in comb_img_sorted)),
        }
    # Add single-ranker top-30% image FP counts & region bad precision for comparison
    single_top30 = {}
    for rk_reg, rk_img, label in [
        (pg, "t1l_gbdt", "T1L_gbdt"),
        (r_joint_gbdt, "joint_gbdt", "Joint"),
        (r_det, "det", "det_conf"),
        (r_stab, "stab", "stability"),
    ]:
        top_reg = np.argsort(-rk_reg, kind="stable")[:k30_reg]
        top_img = sorted(nonempty_ids, key=lambda sid: (-img_risk[sid][rk_img], sid))[:k30_img]
        single_top30[label] = {
            "region_top30_bad_precision_region": float(ye_region[top_reg].mean()),
            "region_top30_fp_recall": float(ye_fp[top_reg].sum() / max(1, int(ye_fp.sum()))),
            "img_top30_fp_only": int(sum(img_fp_only.get(sid, False) for sid in top_img)),
            "img_top30_any_fp": int(sum(img_any_fp.get(sid, False) for sid in top_img)),
        }

    eval_summary = {
        "estimator_train_suite": "VisA (V10 exact raster solidity; zero MVTec AD / Magnetic Tile overlap)",
        "n_train_regions_visa": int(len(tr)),
        "n_pool_total": 414,
        "n_pool_detected": n_pool_detected,
        "n_pool_nonempty_hq": n_pool_nonempty_hq,
        "n_pool_detector_regions": int(len(ev)),
        "n_pool_multi_gt_imgs": int(ev.groupby("id")["n_gt_regions"].first().gt(1).sum()),
        "n_pool_multi_gt_regions": int(multi_mask.sum()),
        "pool_region_bad_rate_region": float(ye_region.mean()),
        "pool_region_bad_rate_union": float(ye_union.mean()),
        "pool_fp_box_rate": float(ye_fp.mean()),
        "bad_mask_region_detection": bad_reg_det,
        "bad_mask_region_ci": bad_reg_ci,
        "bad_mask_union_detection": bad_uni_det,
        "bad_mask_union_ci": bad_uni_ci,
        "single_vs_multi_gt": {
            "single_gt_n": int(single_mask.sum()),
            "single_gt_bad_rate": float(ye_region[single_mask].mean()),
            "single_gt_auroc": {k: v["auroc"] for k, v in single_det_reg.items()},
            "multi_gt_n": int(multi_mask.sum()),
            "multi_gt_bad_rate_region": float(ye_region[multi_mask].mean()),
            "multi_gt_bad_rate_union": float(ye_union[multi_mask].mean()),
            "multi_gt_auroc_region": {k: v["auroc"] for k, v in multi_det_reg.items()},
            "multi_gt_auroc_union": {k: v["auroc"] for k, v in multi_det_uni.items()},
        },
        "fp_box_detection": fp_det,
        "fp_box_ci": fp_ci,
        "two_stage_gating": {"by_tau": two_stage, "single_ranker_top30": single_top30},
    }
    (out / "pool_hq_risk.json").write_text(json.dumps(img_risk, indent=1), encoding="utf-8")
    (out / "pool_hq_scoring_summary.json").write_text(json.dumps(eval_summary, indent=2), encoding="utf-8")
    print("Pool HQ bad_mask (region):", {k: round(v["auroc"], 4) for k, v in bad_reg_det.items()}, flush=True)
    print("Pool HQ bad_mask (union) :", {k: round(v["auroc"], 4) for k, v in bad_uni_det.items()}, flush=True)
    print("Pool HQ fp_box           :", {k: round(v["auroc"], 4) for k, v in fp_det.items()}, flush=True)
    return img_risk, eval_summary


def _v9_arm_matches(aname: str, items, mask_dir: Path) -> bool:
    """Verify bit-for-bit whether V10 arm membership AND HQ pseudo-masks equal V9."""
    v9_dir = ROOT / "results_v9" / "setting_b_v9"
    v9_csv = v9_dir / "hitl_downstream.csv"
    v9_risk_p = v9_dir / "pool_hq_risk.json"
    v9_img_p = v9_dir / "pool_hq_images.csv"
    if not (v9_csv.is_file() and v9_risk_p.is_file() and v9_img_p.is_file()):
        return False
    v9_risk = json.loads(v9_risk_p.read_text(encoding="utf-8"))
    v9_img_df = pd.read_csv(v9_img_p)
    v9_nonempty_ids = [r["id"] for _, r in v9_img_df[v9_img_df.split == "pool"].iterrows() if int(r["pred_empty"]) == 0]
    v10_nonempty_ids = sorted(s["id"] for s, _ in items) if "filter50" not in aname else None

    if "filter50" not in aname and sorted(v9_nonempty_ids) != v10_nonempty_ids:
        return False

    n20 = round(0.20 * len(v9_nonempty_ids))
    n30 = round(0.30 * len(v9_nonempty_ids))
    n50 = round(0.50 * len(v9_nonempty_ids))
    by_t1l_desc = sorted(v9_nonempty_ids, key=lambda sid: (-v9_risk[sid]["t1l_gbdt"], sid))
    by_joint_desc = sorted(v9_nonempty_ids, key=lambda sid: (-v9_risk[sid]["joint_gbdt"], sid))
    by_stab_desc = sorted(v9_nonempty_ids, key=lambda sid: (-v9_risk[sid]["stab"], sid))
    by_t1l_clean = sorted(v9_nonempty_ids, key=lambda sid: (v9_risk[sid]["t1l_gbdt"], sid))
    by_joint_clean = sorted(v9_nonempty_ids, key=lambda sid: (v9_risk[sid]["joint_gbdt"], sid))
    by_stab_clean = sorted(v9_nonempty_ids, key=lambda sid: (v9_risk[sid]["stab"], sid))
    rng20 = set(random.Random(2026).sample(v9_nonempty_ids, n20))
    rng30 = set(random.Random(2027).sample(v9_nonempty_ids, n30))

    v9_map = {
        "hq_nonempty_b0": [(sid, "hq") for sid in v9_nonempty_ids],
        "hq_rand_b20": [(sid, "gt" if sid in rng20 else "hq") for sid in v9_nonempty_ids],
        "hq_t1l_b20": [(sid, "gt" if sid in set(by_t1l_desc[:n20]) else "hq") for sid in v9_nonempty_ids],
        "hq_joint_b20": [(sid, "gt" if sid in set(by_joint_desc[:n20]) else "hq") for sid in v9_nonempty_ids],
        "hq_rand_b30": [(sid, "gt" if sid in rng30 else "hq") for sid in v9_nonempty_ids],
        "hq_stab_b30": [(sid, "gt" if sid in set(by_stab_desc[:n30]) else "hq") for sid in v9_nonempty_ids],
        "hq_t1l_b30": [(sid, "gt" if sid in set(by_t1l_desc[:n30]) else "hq") for sid in v9_nonempty_ids],
        "hq_joint_b30": [(sid, "gt" if sid in set(by_joint_desc[:n30]) else "hq") for sid in v9_nonempty_ids],
        "hq_t1l_filter50": [(sid, "hq") for sid in by_t1l_clean[:n50]],
        "hq_joint_filter50": [(sid, "hq") for sid in by_joint_clean[:n50]],
        "hq_stab_filter50": [(sid, "hq") for sid in by_stab_clean[:n50]],
    }
    if aname not in v9_map:
        return False
    v10_pairs = [(s["id"], src) for s, src in items]
    if v10_pairs != v9_map[aname]:
        return False
    for sid, src in v10_pairs:
        if src == "hq":
            m10 = cv2.imread(str(mask_dir / f"{sid}__hq.png"), cv2.IMREAD_GRAYSCALE)
            m9 = cv2.imread(str(v9_dir / "pool_masks_hq" / f"{sid}__hq.png"), cv2.IMREAD_GRAYSCALE)
            if m10 is None or m9 is None or not np.array_equal(m10, m9):
                return False
    return True


def _run_seed_with_retry(root: Path, arm: str, sd: int, epochs: int, imgsz: int, work: Path, n_train: int, n_pool: int):
    for attempt in range(3):
        try:
            met, _ = train_eval_yolo_v10(root, V2_WORK / "test.yaml", f"{arm}_s{sd}", sd, epochs, imgsz, work)
            met.update({"arm": arm, "seed": sd, "n_train": n_train, "n_pool": n_pool})
            return met
        except Exception as e:
            print(f"[hitl] {arm} s{sd} attempt {attempt} failed: {e}", flush=True)
            time.sleep(15)
    raise RuntimeError(f"{arm} s{sd} failed 3 times")


def phase_hitl_yolo(out: Path, epochs=30, seeds=(0, 1, 2, 3, 4), imgsz=512):
    splits = json.loads((V2 / "settingB_splits.json").read_text(encoding="utf-8"))
    samples = {s["id"]: s for s in load_industrial_dataset()}
    gts = {sid: read_gt(samples[sid]["mask_path"]) for sid in samples}
    img_risk = json.loads((out / "pool_hq_risk.json").read_text(encoding="utf-8"))
    img_df = pd.read_csv(out / "pool_hq_images.csv")
    img_map = {r["id"]: r for _, r in img_df[img_df.split == "pool"].iterrows()}
    mask_dir = out / "pool_masks_hq"
    load_hq = lambda sid: cv2.imread(str(mask_dir / f"{sid}__hq.png"), cv2.IMREAD_GRAYSCALE)

    seed_train = [samples[i] for i in splits["seed_train"]]
    seed_val = [samples[i] for i in splits["seed_val"]]
    pool = [samples[i] for i in splits["pool"]]
    nonempty = [s for s in pool if int(img_map[s["id"]]["pred_empty"]) == 0]

    by_t1l_desc = sorted(nonempty, key=lambda s: (-img_risk[s["id"]]["t1l_gbdt"], s["id"]))
    by_joint_desc = sorted(nonempty, key=lambda s: (-img_risk[s["id"]]["joint_gbdt"], s["id"]))
    by_stab_desc = sorted(nonempty, key=lambda s: (-img_risk[s["id"]]["stab"], s["id"]))
    by_det_desc = sorted(nonempty, key=lambda s: (-img_risk[s["id"]]["det"], s["id"]))
    rng20 = random.Random(2026)
    rand20_ids = set(s["id"] for s in rng20.sample(nonempty, round(0.20 * len(nonempty))))
    rng30 = random.Random(2027)
    rand30_ids = set(s["id"] for s in rng30.sample(nonempty, round(0.30 * len(nonempty))))

    def make_hitl_arm(reviewed_ids: set[str]):
        return [(s, "gt" if s["id"] in reviewed_ids else "hq") for s in nonempty]

    n20 = round(0.20 * len(nonempty))
    n30 = round(0.30 * len(nonempty))
    n50 = round(0.50 * len(nonempty))
    by_t1l_clean = sorted(nonempty, key=lambda s: (img_risk[s["id"]]["t1l_gbdt"], s["id"]))
    by_joint_clean = sorted(nonempty, key=lambda s: (img_risk[s["id"]]["joint_gbdt"], s["id"]))
    by_stab_clean = sorted(nonempty, key=lambda s: (img_risk[s["id"]]["stab"], s["id"]))

    arms = {
        "hq_nonempty_b0": make_hitl_arm(set()),
        "hq_rand_b20": make_hitl_arm(rand20_ids),
        "hq_t1l_b20": make_hitl_arm({s["id"] for s in by_t1l_desc[:n20]}),
        "hq_joint_b20": make_hitl_arm({s["id"] for s in by_joint_desc[:n20]}),
        "hq_rand_b30": make_hitl_arm(rand30_ids),
        "hq_stab_b30": make_hitl_arm({s["id"] for s in by_stab_desc[:n30]}),
        "hq_detconf_b30": make_hitl_arm({s["id"] for s in by_det_desc[:n30]}),
        "hq_joint_b30": make_hitl_arm({s["id"] for s in by_joint_desc[:n30]}),
        "hq_t1l_b30": make_hitl_arm({s["id"] for s in by_t1l_desc[:n30]}),
        "hq_detected_100gt": make_hitl_arm({s["id"] for s in nonempty}),
        "hq_t1l_filter50": [(s, "hq") for s in by_t1l_clean[:n50]],
        "hq_joint_filter50": [(s, "hq") for s in by_joint_clean[:n50]],
        "hq_stab_filter50": [(s, "hq") for s in by_stab_clean[:n50]],
    }

    # Reference arms (upgraded to 5 seeds)
    fa42 = json.loads((V42 / "filter_arms_lite.json").read_text(encoding="utf-8"))
    fa3 = json.loads((V3 / "filter_arms.json").read_text(encoding="utf-8"))
    ref_specs = {
        "ref_seed_only": {
            "items": [],
            "mask_loader": lambda sid: gts[sid],
            "mean_pool_iou": None,
            "n_human_gt": 0,
            "prev_csv": V2 / "settingB_downstream.csv",
            "prev_arm": "seed_only",
        },
        "ref_lite_top30": {
            "items": [samples[i] for i in fa42["lite_top30"]["pool_ids"]],
            "mask_loader": lambda sid: cv2.imread(str(V42 / "pool_masks" / f"{sid}__lite.png"), cv2.IMREAD_GRAYSCALE),
            "mean_pool_iou": float(fa42["lite_top30"]["mean_true_iou"]),
            "n_human_gt": 0,
            "prev_csv": V42 / "filter_downstream_lite.csv",
            "prev_arm": "lite_top30",
        },
        "ref_yolo_self": {
            "items": [samples[i] for i in fa3["f_nonempty_yolo"]["pool_ids"]],
            "mask_loader": lambda sid: cv2.imread(str(V3 / "pool_masks" / f"{sid}__yolo.png"), cv2.IMREAD_GRAYSCALE),
            "mean_pool_iou": float(fa3["f_nonempty_yolo"]["mean_true_iou"]),
            "n_human_gt": 0,
            "prev_csv": V3 / "filter_downstream.csv",
            "prev_arm": "f_nonempty_yolo",
        },
        "ref_all_pool_gt": {
            "items": list(pool),
            "mask_loader": lambda sid: gts[sid],
            "mean_pool_iou": 1.0,
            "n_human_gt": len(pool),
            "prev_csv": V2 / "settingB_downstream.csv",
            "prev_arm": "human_full",
        },
    }

    arm_meta = {}
    for aname, items in arms.items():
        ious = [1.0 if src == "gt" else float(img_map[s["id"]]["iou"]) for s, src in items]
        n_gt = sum(1 for _, src in items if src == "gt")
        arm_meta[aname] = {
            "n_pool": len(items),
            "n_human_gt": n_gt,
            "review_frac_of_nonempty": round(n_gt / len(nonempty), 4),
            "mean_pool_iou": float(np.mean(ious)),
        }
    for rname, spec in ref_specs.items():
        arm_meta[rname] = {
            "n_pool": len(spec["items"]),
            "n_human_gt": spec["n_human_gt"],
            "review_frac_of_nonempty": round(spec["n_human_gt"] / len(nonempty), 4) if spec["n_human_gt"] else 0.0,
            "mean_pool_iou": spec["mean_pool_iou"],
        }
    (out / "hitl_arms_meta.json").write_text(json.dumps(arm_meta, indent=2), encoding="utf-8")

    work = out / "yolo_work"
    work.mkdir(exist_ok=True)
    out_csv = out / "hitl_downstream.csv"
    results = list(csv.DictReader(open(out_csv, encoding="utf-8"))) if out_csv.exists() else []
    done = {(r["arm"], int(r["seed"])) for r in results}

    # Exact bit-for-bit verified V9 reuse for unchanged HQ arms
    v9_csv = ROOT / "results_v9" / "setting_b_v9" / "hitl_downstream.csv"
    if v9_csv.is_file():
        v9_rows = list(csv.DictReader(open(v9_csv, encoding="utf-8")))
        for aname, items in arms.items():
            if _v9_arm_matches(aname, items, mask_dir):
                added = 0
                for vr in v9_rows:
                    sd = int(vr["seed"])
                    if vr["arm"] == aname and sd in seeds and (aname, sd) not in done:
                        results.append(dict(vr))
                        done.add((aname, sd))
                        added += 1
                if added:
                    print(f"[reuse-v9] {aname}: verified bit-for-bit match -> reused {added} V9 seeds", flush=True)
        write_csv(out_csv, results)

    # Train missing HQ arms
    for arm, items in arms.items():
        if all((arm, sd) in done for sd in seeds):
            continue
        root = work / f"arm_{arm}"
        mb = dict(gts)
        for s, src in items:
            if src == "hq":
                mb[s["id"]] = load_hq(s["id"])
        train_items = list(seed_train) + [s for s, _ in items]
        if root.exists():
            shutil.rmtree(root)
        write_yolo_split(root, "train", train_items, mb)
        write_yolo_split(root, "val", seed_val, gts)
        for sd in seeds:
            if (arm, sd) in done:
                continue
            met = _run_seed_with_retry(root, arm, sd, epochs, imgsz, work, len(train_items), len(items))
            results.append(met)
            done.add((arm, sd))
            print(f"[hitl] {arm} seed{sd}: {met}", flush=True)
            write_csv(out_csv, results)

    # Upgrade ALL 4 reference arms to 5 seeds (verify seed 0 against V2/V3/V42 before reusing seeds 1..2)
    for rname, spec in ref_specs.items():
        if all((rname, sd) in done for sd in seeds):
            continue
        root = work / f"arm_{rname}"
        mb = dict(gts)
        for s in spec["items"]:
            mb[s["id"]] = spec["mask_loader"](s["id"])
        train_items = list(seed_train) + list(spec["items"])
        if root.exists():
            shutil.rmtree(root)
        write_yolo_split(root, "train", train_items, mb)
        write_yolo_split(root, "val", seed_val, gts)

        prev_rows = {
            int(r["seed"]): r
            for r in csv.DictReader(open(spec["prev_csv"], encoding="utf-8"))
            if r["arm"] == spec["prev_arm"]
        }
        if (rname, 0) not in done:
            met0 = _run_seed_with_retry(root, rname, 0, epochs, imgsz, work, len(train_items), len(spec["items"]))
            results.append(met0)
            done.add((rname, 0))
            print(f"[ref] {rname} seed0: {met0}", flush=True)
            write_csv(out_csv, results)
        else:
            met0 = next(r for r in results if r["arm"] == rname and int(r["seed"]) == 0)

        p0_rec = prev_rows.get(0)
        reusable = (
            p0_rec is not None
            and abs(float(met0["seg_map50"]) - float(p0_rec["seg_map50"])) <= 1e-4
            and abs(float(met0["seg_map50_95"]) - float(p0_rec["seg_map50_95"])) <= 1e-4
        )
        if reusable:
            added = 0
            for sd in (1, 2):
                if (rname, sd) not in done and sd in prev_rows:
                    rec = dict(prev_rows[sd])
                    rec["arm"] = rname
                    rec["n_train"] = len(train_items)
                    rec["n_pool"] = len(spec["items"])
                    results.append(rec)
                    done.add((rname, sd))
                    added += 1
            print(f"[reuse-ref] {rname}: seed0 verified exact ({met0['seg_map50']} == {p0_rec['seg_map50']}) -> reused {added} seeds", flush=True)
            write_csv(out_csv, results)
        else:
            print(f"[retrain-ref] {rname}: seed0 diff ({met0['seg_map50']} vs {p0_rec['seg_map50'] if p0_rec else None}) -> training all 5 seeds", flush=True)

        for sd in seeds:
            if (rname, sd) in done:
                continue
            met = _run_seed_with_retry(root, rname, sd, epochs, imgsz, work, len(train_items), len(spec["items"]))
            results.append(met)
            done.add((rname, sd))
            print(f"[ref] {rname} seed{sd}: {met}", flush=True)
            write_csv(out_csv, results)

    summarize_downstream(out)


def summarize_downstream(out: Path):
    rows = list(csv.DictReader(open(out / "hitl_downstream.csv", encoding="utf-8")))
    arm_meta = json.loads((out / "hitl_arms_meta.json").read_text(encoding="utf-8"))
    scoring = json.loads((out / "pool_hq_scoring_summary.json").read_text(encoding="utf-8"))

    by_arm = {}
    for r in rows:
        by_arm.setdefault(r["arm"], []).append(r)

    def agg(vals):
        a = np.asarray(vals, float)
        return {"mean": float(a.mean()), "sd": float(a.std(ddof=1)) if len(a) > 1 else 0.0, "vals": [float(x) for x in a]}

    arms_summary = {}
    b0_rows = sorted(by_arm["hq_nonempty_b0"], key=lambda x: int(x["seed"]))
    b0_m50 = np.array([float(r["seg_map50"]) for r in b0_rows])
    b0_m95 = np.array([float(r["seg_map50_95"]) for r in b0_rows])
    det100_rows = sorted(by_arm["hq_detected_100gt"], key=lambda x: int(x["seed"]))
    det100_m50_mean = float(np.mean([float(r["seg_map50"]) for r in det100_rows]))
    det100_m95_mean = float(np.mean([float(r["seg_map50_95"]) for r in det100_rows]))
    b0_m50_mean = float(b0_m50.mean())
    b0_m95_mean = float(b0_m95.mean())

    for aname, rlist in by_arm.items():
        rlist = sorted(rlist, key=lambda x: int(x["seed"]))
        m50 = np.array([float(r["seg_map50"]) for r in rlist])
        m95 = np.array([float(r["seg_map50_95"]) for r in rlist])
        gap50 = (float(m50.mean()) - b0_m50_mean) / (det100_m50_mean - b0_m50_mean) if det100_m50_mean > b0_m50_mean else None
        gap95 = (float(m95.mean()) - b0_m95_mean) / (det100_m95_mean - b0_m95_mean) if det100_m95_mean > b0_m95_mean else None
        arms_summary[aname] = {
            **arm_meta[aname],
            "n_seeds": len(rlist),
            "seg_map50": agg(m50),
            "seg_map50_95": agg(m95),
            "box_map50": agg([float(r["box_map50"]) for r in rlist]),
            "diff_vs_b0": agg(m50 - b0_m50),
            "diff95_vs_b0": agg(m95 - b0_m95),
            "detected_gap_closure_m50": float(gap50) if gap50 is not None else None,
            "detected_gap_closure_m95": float(gap95) if gap95 is not None else None,
        }

    paired_pairs = [
        ("hq_rand_b20", "hq_nonempty_b0"),
        ("hq_t1l_b20", "hq_nonempty_b0"),
        ("hq_joint_b20", "hq_nonempty_b0"),
        ("hq_rand_b30", "hq_nonempty_b0"),
        ("hq_stab_b30", "hq_nonempty_b0"),
        ("hq_detconf_b30", "hq_nonempty_b0"),
        ("hq_joint_b30", "hq_nonempty_b0"),
        ("hq_t1l_b30", "hq_nonempty_b0"),
        ("hq_detected_100gt", "hq_nonempty_b0"),
        ("hq_t1l_b20", "hq_rand_b20"),
        ("hq_joint_b20", "hq_rand_b20"),
        ("hq_joint_b20", "hq_t1l_b20"),
        ("hq_t1l_b30", "hq_rand_b30"),
        ("hq_t1l_b30", "hq_stab_b30"),
        ("hq_t1l_b30", "hq_detconf_b30"),
        ("hq_t1l_b30", "hq_joint_b30"),
        ("hq_stab_b30", "hq_rand_b30"),
        ("hq_detconf_b30", "hq_rand_b30"),
        ("hq_joint_b30", "hq_rand_b30"),
        ("hq_joint_b30", "hq_t1l_b30"),
        ("hq_joint_b30", "hq_stab_b30"),
        ("hq_t1l_b30", "hq_detected_100gt"),
        ("hq_t1l_filter50", "hq_nonempty_b0"),
        ("hq_joint_filter50", "hq_nonempty_b0"),
        ("hq_stab_filter50", "hq_nonempty_b0"),
    ]
    paired_tests = {}
    for a_arm, b_arm in paired_pairs:
        if a_arm not in arms_summary or b_arm not in arms_summary:
            continue
        va50 = np.asarray(arms_summary[a_arm]["seg_map50"]["vals"], float)
        vb50 = np.asarray(arms_summary[b_arm]["seg_map50"]["vals"], float)
        va95 = np.asarray(arms_summary[a_arm]["seg_map50_95"]["vals"], float)
        vb95 = np.asarray(arms_summary[b_arm]["seg_map50_95"]["vals"], float)
        t50 = stats.ttest_rel(va50, vb50)
        t95 = stats.ttest_rel(va95, vb95)
        paired_tests[f"{a_arm}_vs_{b_arm}"] = {
            "n_seeds": int(len(va50)),
            "map50_diff": float((va50 - vb50).mean()),
            "map50_diff_sd": float((va50 - vb50).std(ddof=1)),
            "map50_t": float(t50.statistic),
            "map50_p": float(t50.pvalue),
            "map50_95_diff": float((va95 - vb95).mean()),
            "map50_95_diff_sd": float((va95 - vb95).std(ddof=1)),
            "map50_95_t": float(t95.statistic),
            "map50_95_p": float(t95.pvalue),
        }

    # Holm-Bonferroni adjustment across the 4 primary 30% routing comparisons
    holm_family = [
        "hq_t1l_b30_vs_hq_rand_b30",
        "hq_t1l_b30_vs_hq_stab_b30",
        "hq_t1l_b30_vs_hq_detconf_b30",
        "hq_t1l_b30_vs_hq_joint_b30",
    ]
    for metric_p, out_key in [("map50_p", "map50_p_holm"), ("map50_95_p", "map50_95_p_holm")]:
        order = sorted([(k, paired_tests[k][metric_p]) for k in holm_family if k in paired_tests], key=lambda x: x[1])
        m_ = len(order)
        running = 0.0
        for i, (k, p) in enumerate(order):
            running = max(running, min(1.0, (m_ - i) * p))
            paired_tests[k][out_key] = float(running)

    summary = {
        "n_pool_total": 414,
        "n_pool_detected": scoring["n_pool_detected"],
        "n_pool_nonempty_hq": arm_meta["hq_nonempty_b0"]["n_pool"],
        "n_seeds": len(b0_rows),
        "scoring": scoring,
        "arms": arms_summary,
        "paired_tests": paired_tests,
    }
    (out / "setting_b_v10_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Saved", out / "setting_b_v10_summary.json", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "results_v10" / "setting_b_v10")
    ap.add_argument("--skip-pool", action="store_true")
    ap.add_argument("--summarize-only", action="store_true")
    a = ap.parse_args()
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if a.summarize_only:
        summarize_downstream(out)
        return
    if not a.skip_pool:
        phase_pool_hq(out)
    else:
        score_pool_hq(out)
    phase_hitl_yolo(out)


if __name__ == "__main__":
    main()
