"""PaperV11 Step 2 & 3: Dual-Backbone Detector-Box HITL Benchmark (HQ-SAM 10 seeds + SAM 2.1-S 5 seeds).

Phases:
  pool-sam  : Run frozen SAM 2.1-S (BGR) on the 414 Setting B pool + 137 test images,
              extract exact-discrete-solidity T1-L features, and score zero-shot with
              VisA-trained SAM 2.1-S T1-L estimators + Joint Eq. (4).
  yolo-sam5 : Train 5 uniform YOLO11n-seg seeds (0..4) across the 7 core SAM 2.1-S 30% arms.
  yolo-hq10 : Extend the 7 primary HQ-SAM 30% arms from 5 seeds (0..4, reused from V10)
              to 10 uniform seeds (5..9), preserving V10 seeds 0..4 for all 17 arms.
  summarize : Compute 17-arm 5-seed HQ, 7-arm 10-seed HQ, and 7-arm 5-seed SAM summaries
              with paired t-tests, Wilcoxon tests, win counts, and Holm corrections.

Usage (repo root):
  .venv/Scripts/python.exe scripts/v11_setting_b_dual.py --phase pool-sam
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
from benchmark_v2_q1 import gt_regions, union_masks, write_csv, write_yolo_split  # noqa: E402
from label_ai import LabelAI  # noqa: E402
from upgrade_v3 import DET, V2, V2_WORK, V3, read_gt  # noqa: E402
from v10_setting_b_hitl import _run_seed_with_retry, det_boxes_with_conf, t1light_features  # noqa: E402

V42 = ROOT / "test-results" / "v42"


def score_pool_backbone(out: Path, target: str) -> tuple[dict, dict]:
    """Train VisA-only T1-L on exact-solidity V10 tiers and score pool detector regions."""
    d_v10, _ = av10.load_tiers([str(ROOT / "results_v10" / "tiers" / "tiers_main.csv")])
    F_t = av10.target_frame(d_v10, target)
    tr = F_t[F_t.suite == "VisA"].reset_index(drop=True)
    Xtr = tr[av10.T1L].to_numpy(float)
    ytr = (tr.iou_full < 0.5).to_numpy()

    reg_df = pd.read_csv(out / f"pool_{target}_regions.csv")
    reg_df["stability"] = np.nan_to_num(reg_df["stability"].to_numpy(float), nan=0.0)
    reg_df["conf"] = np.nan_to_num(reg_df["conf"].to_numpy(float), nan=0.0)
    sol_vals = reg_df["solidity"].to_numpy(float)
    assert int(np.sum(sol_vals > 1.0)) == 0 and int(np.sum(sol_vals < 0.0)) == 0
    assert reg_df["det_conf"].notna().all()

    img_df = pd.read_csv(out / f"pool_{target}_images.csv")
    pool_imgs = img_df[img_df.split == "pool"]
    n_pool_detected = int((pool_imgs["n_boxes"] > 0).sum())
    n_pool_nonempty = int((pool_imgs["pred_empty"] == 0).sum())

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
    ev.to_csv(out / f"pool_{target}_regions_scored.csv", index=False)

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

    two_stage = {}
    k30_reg = round(0.30 * len(ev))
    nonempty_ids = [r["id"] for _, r in pool_imgs[pool_imgs.pred_empty == 0].iterrows()]
    k30_img = round(0.30 * len(nonempty_ids))
    img_fp_only = {sid: bool((g["box_has_gt"] == 0).all()) for sid, g in ev.groupby("id")}
    img_any_fp = {sid: bool((g["box_has_gt"] == 0).any()) for sid, g in ev.groupby("id")}

    for tau in (0.35, 0.45, 0.55):
        s1_mask = det_conf < tau
        surv = ~s1_mask
        surv_auroc = float(roc_auc_score(ye_region[surv], pg[surv])) if ye_region[surv].sum() not in (0, surv.sum()) else float("nan")
        comb_reg = np.where(s1_mask, 1.0 + r_det, pg)
        top_reg_idx = np.argsort(-comb_reg, kind="stable")[:k30_reg]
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
        "backbone": target,
        "estimator_train_suite": f"VisA ({target}; V10 exact raster solidity; zero MVTec AD / Magnetic Tile overlap)",
        "n_train_regions_visa": int(len(tr)),
        "n_pool_total": 414,
        "n_pool_detected": n_pool_detected,
        "n_pool_nonempty": n_pool_nonempty,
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
    if target == "hq":
        eval_summary["n_pool_nonempty_hq"] = n_pool_nonempty
    else:
        eval_summary["n_pool_nonempty_sam"] = n_pool_nonempty
    (out / f"pool_{target}_risk.json").write_text(json.dumps(img_risk, indent=1), encoding="utf-8")
    (out / f"pool_{target}_scoring_summary.json").write_text(json.dumps(eval_summary, indent=2), encoding="utf-8")
    print(f"Pool {target} bad_mask (region):", {k: round(v["auroc"], 4) for k, v in bad_reg_det.items()}, flush=True)
    print(f"Pool {target} fp_box           :", {k: round(v["auroc"], 4) for k, v in fp_det.items()}, flush=True)
    return img_risk, eval_summary


def phase_pool_sam(out: Path):
    from ultralytics import YOLO

    splits = json.loads((V2 / "settingB_splits.json").read_text(encoding="utf-8"))
    samples = {s["id"]: s for s in load_industrial_dataset()}
    det = YOLO(str(DET))
    ai = LabelAI(model_path=s1.SAM_CKPT, default_domain_mode="agnostic", color_distance="opencv8")
    sam = vt.patch_sam2(ai._ensure_predictor())

    mask_dir = out / "pool_masks_sam"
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
        rm = []
        with ai.lock:
            sam.reset_image()
            sam.set_image(img)  # CRITICAL: Ultralytics SAM 2.1 expects BGR directly
            for ri, (b, dconf) in enumerate(zip(boxes, confs)):
                m, conf, stab = vt.sam2_one(sam, shape, b)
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
        sam_u = union_masks(shape, rm)
        cv2.imwrite(str(mask_dir / f"{sid}__sam.png"), sam_u)
        met = compute_mask_metrics(sam_u, gt)
        img_rows.append({
            "id": sid, "split": split, "suite": s["suite"], "category": s["category"],
            "n_boxes": len(boxes), "n_gt_regions": len(gt_regs), "iou": round(met["iou"], 5),
            "dice": round(met["dice"], 5), "pred_empty": int(cv2.countNonZero(sam_u) == 0),
        })
        if k % 100 == 0 or k == len(ids):
            print(f"[pool_sam] {k}/{len(ids)} ({(time.perf_counter() - t0) / 60:.1f} min)", flush=True)

    write_csv(out / "pool_sam_regions.csv", reg_rows)
    write_csv(out / "pool_sam_images.csv", img_rows)
    return score_pool_backbone(out, "sam")


def _build_all_arms_and_meta(out: Path):
    splits = json.loads((V2 / "settingB_splits.json").read_text(encoding="utf-8"))
    samples = {s["id"]: s for s in load_industrial_dataset()}
    gts = {sid: read_gt(samples[sid]["mask_path"]) for sid in samples}
    seed_train = [samples[i] for i in splits["seed_train"]]
    seed_val = [samples[i] for i in splits["seed_val"]]
    pool = [samples[i] for i in splits["pool"]]

    # HQ-SAM arms
    hq_risk = json.loads((out / "pool_hq_risk.json").read_text(encoding="utf-8"))
    hq_img_df = pd.read_csv(out / "pool_hq_images.csv")
    hq_img_map = {r["id"]: r for _, r in hq_img_df[hq_img_df.split == "pool"].iterrows()}
    nonempty_hq = [s for s in pool if int(hq_img_map[s["id"]]["pred_empty"]) == 0]
    n20_hq = round(0.20 * len(nonempty_hq))
    n30_hq = round(0.30 * len(nonempty_hq))
    n50_hq = round(0.50 * len(nonempty_hq))
    rand20_hq = set(s["id"] for s in random.Random(2026).sample(nonempty_hq, n20_hq))
    rand30_hq = set(s["id"] for s in random.Random(2027).sample(nonempty_hq, n30_hq))

    by_t1l_hq = sorted(nonempty_hq, key=lambda s: (-hq_risk[s["id"]]["t1l_gbdt"], s["id"]))
    by_jnt_hq = sorted(nonempty_hq, key=lambda s: (-hq_risk[s["id"]]["joint_gbdt"], s["id"]))
    by_stb_hq = sorted(nonempty_hq, key=lambda s: (-hq_risk[s["id"]]["stab"], s["id"]))
    by_det_hq = sorted(nonempty_hq, key=lambda s: (-hq_risk[s["id"]]["det"], s["id"]))
    by_t1l_clean_hq = sorted(nonempty_hq, key=lambda s: (hq_risk[s["id"]]["t1l_gbdt"], s["id"]))
    by_jnt_clean_hq = sorted(nonempty_hq, key=lambda s: (hq_risk[s["id"]]["joint_gbdt"], s["id"]))
    by_stb_clean_hq = sorted(nonempty_hq, key=lambda s: (hq_risk[s["id"]]["stab"], s["id"]))

    hq_arms = {
        "hq_nonempty_b0": [(s, "hq") for s in nonempty_hq],
        "hq_rand_b20": [(s, "gt" if s["id"] in rand20_hq else "hq") for s in nonempty_hq],
        "hq_t1l_b20": [(s, "gt" if s["id"] in {x["id"] for x in by_t1l_hq[:n20_hq]} else "hq") for s in nonempty_hq],
        "hq_joint_b20": [(s, "gt" if s["id"] in {x["id"] for x in by_jnt_hq[:n20_hq]} else "hq") for s in nonempty_hq],
        "hq_rand_b30": [(s, "gt" if s["id"] in rand30_hq else "hq") for s in nonempty_hq],
        "hq_stab_b30": [(s, "gt" if s["id"] in {x["id"] for x in by_stb_hq[:n30_hq]} else "hq") for s in nonempty_hq],
        "hq_detconf_b30": [(s, "gt" if s["id"] in {x["id"] for x in by_det_hq[:n30_hq]} else "hq") for s in nonempty_hq],
        "hq_joint_b30": [(s, "gt" if s["id"] in {x["id"] for x in by_jnt_hq[:n30_hq]} else "hq") for s in nonempty_hq],
        "hq_t1l_b30": [(s, "gt" if s["id"] in {x["id"] for x in by_t1l_hq[:n30_hq]} else "hq") for s in nonempty_hq],
        "hq_detected_100gt": [(s, "gt") for s in nonempty_hq],
        "hq_t1l_filter50": [(s, "hq") for s in by_t1l_clean_hq[:n50_hq]],
        "hq_joint_filter50": [(s, "hq") for s in by_jnt_clean_hq[:n50_hq]],
        "hq_stab_filter50": [(s, "hq") for s in by_stb_clean_hq[:n50_hq]],
    }
    hq_primary_7 = [
        "hq_nonempty_b0", "hq_rand_b30", "hq_stab_b30", "hq_detconf_b30",
        "hq_joint_b30", "hq_t1l_b30", "hq_detected_100gt",
    ]

    fa42 = json.loads((V42 / "filter_arms_lite.json").read_text(encoding="utf-8"))
    fa3 = json.loads((V3 / "filter_arms.json").read_text(encoding="utf-8"))
    ref_meta = {
        "ref_seed_only": {"n_pool": 0, "n_human_gt": 0, "review_frac_of_nonempty": 0.0, "mean_pool_iou": None},
        "ref_lite_top30": {
            "n_pool": len(fa42["lite_top30"]["pool_ids"]), "n_human_gt": 0,
            "review_frac_of_nonempty": 0.0, "mean_pool_iou": float(fa42["lite_top30"]["mean_true_iou"]),
        },
        "ref_yolo_self": {
            "n_pool": len(fa3["f_nonempty_yolo"]["pool_ids"]), "n_human_gt": 0,
            "review_frac_of_nonempty": 0.0, "mean_pool_iou": float(fa3["f_nonempty_yolo"]["mean_true_iou"]),
        },
        "ref_all_pool_gt": {
            "n_pool": len(pool), "n_human_gt": len(pool),
            "review_frac_of_nonempty": round(len(pool) / len(nonempty_hq), 4), "mean_pool_iou": 1.0,
        },
    }

    arm_meta = {}
    for aname, items in hq_arms.items():
        ious = [1.0 if src == "gt" else float(hq_img_map[s["id"]]["iou"]) for s, src in items]
        n_gt = sum(1 for _, src in items if src == "gt")
        arm_meta[aname] = {
            "n_pool": len(items),
            "n_human_gt": n_gt,
            "review_frac_of_nonempty": round(n_gt / len(nonempty_hq), 4),
            "mean_pool_iou": float(np.mean(ious)),
        }
    arm_meta.update(ref_meta)

    sam_arms = {}
    if (out / "pool_sam_risk.json").is_file() and (out / "pool_sam_images.csv").is_file():
        sam_risk = json.loads((out / "pool_sam_risk.json").read_text(encoding="utf-8"))
        sam_img_df = pd.read_csv(out / "pool_sam_images.csv")
        sam_img_map = {r["id"]: r for _, r in sam_img_df[sam_img_df.split == "pool"].iterrows()}
        nonempty_sam = [s for s in pool if int(sam_img_map[s["id"]]["pred_empty"]) == 0]
        n30_sam = round(0.30 * len(nonempty_sam))
        rand30_sam = set(s["id"] for s in random.Random(2027).sample(nonempty_sam, n30_sam))

        by_t1l_sam = sorted(nonempty_sam, key=lambda s: (-sam_risk[s["id"]]["t1l_gbdt"], s["id"]))
        by_jnt_sam = sorted(nonempty_sam, key=lambda s: (-sam_risk[s["id"]]["joint_gbdt"], s["id"]))
        by_stb_sam = sorted(nonempty_sam, key=lambda s: (-sam_risk[s["id"]]["stab"], s["id"]))
        by_det_sam = sorted(nonempty_sam, key=lambda s: (-sam_risk[s["id"]]["det"], s["id"]))

        sam_arms = {
            "sam_nonempty_b0": [(s, "sam") for s in nonempty_sam],
            "sam_rand_b30": [(s, "gt" if s["id"] in rand30_sam else "sam") for s in nonempty_sam],
            "sam_stab_b30": [(s, "gt" if s["id"] in {x["id"] for x in by_stb_sam[:n30_sam]} else "sam") for s in nonempty_sam],
            "sam_detconf_b30": [(s, "gt" if s["id"] in {x["id"] for x in by_det_sam[:n30_sam]} else "sam") for s in nonempty_sam],
            "sam_joint_b30": [(s, "gt" if s["id"] in {x["id"] for x in by_jnt_sam[:n30_sam]} else "sam") for s in nonempty_sam],
            "sam_t1l_b30": [(s, "gt" if s["id"] in {x["id"] for x in by_t1l_sam[:n30_sam]} else "sam") for s in nonempty_sam],
            "sam_detected_100gt": [(s, "gt") for s in nonempty_sam],
        }
        for aname, items in sam_arms.items():
            ious = [1.0 if src == "gt" else float(sam_img_map[s["id"]]["iou"]) for s, src in items]
            n_gt = sum(1 for _, src in items if src == "gt")
            arm_meta[aname] = {
                "n_pool": len(items),
                "n_human_gt": n_gt,
                "review_frac_of_nonempty": round(n_gt / len(nonempty_sam), 4),
                "mean_pool_iou": float(np.mean(ious)),
            }

    (out / "hitl_arms_meta.json").write_text(json.dumps(arm_meta, indent=2), encoding="utf-8")
    return gts, seed_train, seed_val, hq_arms, hq_primary_7, sam_arms, arm_meta


def _train_arms(out: Path, arm_dict: dict, mask_dir: Path, suffix: str, seeds: tuple[int, ...], epochs=30, imgsz=512):
    gts, seed_train, seed_val, _, _, _, _ = _build_all_arms_and_meta(out)
    work = out / "yolo_work"
    work.mkdir(exist_ok=True)
    out_csv = out / "hitl_downstream.csv"
    results = list(csv.DictReader(open(out_csv, encoding="utf-8"))) if out_csv.exists() else []
    done = {(r["arm"], int(r["seed"])) for r in results}

    for arm, items in arm_dict.items():
        if all((arm, sd) in done for sd in seeds):
            print(f"[skip] {arm}: seeds {seeds} already complete", flush=True)
            continue
        root = work / f"arm_{arm}"
        mb = dict(gts)
        for s, src in items:
            if src != "gt":
                mb[s["id"]] = cv2.imread(str(mask_dir / f"{s['id']}__{suffix}.png"), cv2.IMREAD_GRAYSCALE)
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


def _summarize_block(by_arm: dict, arm_meta: dict, arm_names: list[str], b0_arm: str, det100_arm: str,
                     allowed_seeds: set[int], paired_pairs: list[tuple[str, str]], holm_family: list[str]):
    def agg(vals):
        a = np.asarray(vals, float)
        return {"mean": float(a.mean()), "sd": float(a.std(ddof=1)) if len(a) > 1 else 0.0, "vals": [float(x) for x in a]}

    b0_rows = sorted([r for r in by_arm[b0_arm] if int(r["seed"]) in allowed_seeds], key=lambda x: int(x["seed"]))
    det_rows = sorted([r for r in by_arm[det100_arm] if int(r["seed"]) in allowed_seeds], key=lambda x: int(x["seed"]))
    b0_m50 = np.array([float(r["seg_map50"]) for r in b0_rows])
    b0_m95 = np.array([float(r["seg_map50_95"]) for r in b0_rows])
    b0_m50_mean, b0_m95_mean = float(b0_m50.mean()), float(b0_m95.mean())
    det100_m50_mean = float(np.mean([float(r["seg_map50"]) for r in det_rows]))
    det100_m95_mean = float(np.mean([float(r["seg_map50_95"]) for r in det_rows]))

    arms_summary = {}
    for aname in arm_names:
        if aname not in by_arm:
            continue
        rlist = sorted([r for r in by_arm[aname] if int(r["seed"]) in allowed_seeds], key=lambda x: int(x["seed"]))
        if len(rlist) != len(allowed_seeds):
            continue
        m50 = np.array([float(r["seg_map50"]) for r in rlist])
        m95 = np.array([float(r["seg_map50_95"]) for r in rlist])
        gap50 = (float(m50.mean()) - b0_m50_mean) / (det100_m50_mean - b0_m50_mean) if det100_m50_mean > b0_m50_mean else None
        gap95 = (float(m95.mean()) - b0_m95_mean) / (det100_m95_mean - b0_m95_mean) if det100_m95_mean > b0_m95_mean else None
        arms_summary[aname] = {
            **arm_meta[aname],
            "n_seeds": len(rlist),
            "seeds": [int(r["seed"]) for r in rlist],
            "seg_map50": agg(m50),
            "seg_map50_95": agg(m95),
            "box_map50": agg([float(r["box_map50"]) for r in rlist]),
            "diff_vs_b0": agg(m50 - b0_m50),
            "diff95_vs_b0": agg(m95 - b0_m95),
            "detected_gap_closure_m50": float(gap50) if gap50 is not None else None,
            "detected_gap_closure_m95": float(gap95) if gap95 is not None else None,
        }

    paired_tests = {}
    for a_arm, b_arm in paired_pairs:
        if a_arm not in arms_summary or b_arm not in arms_summary:
            continue
        va50 = np.asarray(arms_summary[a_arm]["seg_map50"]["vals"], float)
        vb50 = np.asarray(arms_summary[b_arm]["seg_map50"]["vals"], float)
        va95 = np.asarray(arms_summary[a_arm]["seg_map50_95"]["vals"], float)
        vb95 = np.asarray(arms_summary[b_arm]["seg_map50_95"]["vals"], float)
        d50 = va50 - vb50
        d95 = va95 - vb95
        t50 = stats.ttest_rel(va50, vb50)
        t95 = stats.ttest_rel(va95, vb95)
        try:
            w50_p = float(stats.wilcoxon(d50).pvalue) if np.any(d50 != 0) else 1.0
        except ValueError:
            w50_p = 1.0
        try:
            w95_p = float(stats.wilcoxon(d95).pvalue) if np.any(d95 != 0) else 1.0
        except ValueError:
            w95_p = 1.0
        paired_tests[f"{a_arm}_vs_{b_arm}"] = {
            "n_seeds": int(len(va50)),
            "wins_m50": int(np.sum(d50 > 0)),
            "wins_m95": int(np.sum(d95 > 0)),
            "map50_diff": float(d50.mean()),
            "map50_diff_sd": float(d50.std(ddof=1)),
            "map50_t": float(t50.statistic),
            "map50_p": float(t50.pvalue),
            "map50_wilcoxon_p": w50_p,
            "map50_95_diff": float(d95.mean()),
            "map50_95_diff_sd": float(d95.std(ddof=1)),
            "map50_95_t": float(t95.statistic),
            "map50_95_p": float(t95.pvalue),
            "map50_95_wilcoxon_p": w95_p,
        }

    for metric_p, out_key in [("map50_p", "map50_p_holm"), ("map50_95_p", "map50_95_p_holm")]:
        order = sorted([(k, paired_tests[k][metric_p]) for k in holm_family if k in paired_tests], key=lambda x: x[1])
        m_ = len(order)
        running = 0.0
        for i, (k, p) in enumerate(order):
            running = max(running, min(1.0, (m_ - i) * p))
            paired_tests[k][out_key] = float(running)

    return arms_summary, paired_tests


def summarize_v11(out: Path):
    _, _, _, hq_arms, hq_primary_7, sam_arms, arm_meta = _build_all_arms_and_meta(out)
    rows = list(csv.DictReader(open(out / "hitl_downstream.csv", encoding="utf-8")))
    by_arm = {}
    for r in rows:
        by_arm.setdefault(r["arm"], []).append(r)

    scoring_hq = json.loads((out / "pool_hq_scoring_summary.json").read_text(encoding="utf-8"))
    scoring_sam = json.loads((out / "pool_sam_scoring_summary.json").read_text(encoding="utf-8")) if (out / "pool_sam_scoring_summary.json").is_file() else None

    hq_all_17 = list(hq_arms.keys()) + ["ref_seed_only", "ref_lite_top30", "ref_yolo_self", "ref_all_pool_gt"]
    hq_pairs_17 = [
        ("hq_rand_b20", "hq_nonempty_b0"), ("hq_t1l_b20", "hq_nonempty_b0"), ("hq_joint_b20", "hq_nonempty_b0"),
        ("hq_rand_b30", "hq_nonempty_b0"), ("hq_stab_b30", "hq_nonempty_b0"), ("hq_detconf_b30", "hq_nonempty_b0"),
        ("hq_joint_b30", "hq_nonempty_b0"), ("hq_t1l_b30", "hq_nonempty_b0"), ("hq_detected_100gt", "hq_nonempty_b0"),
        ("hq_t1l_b20", "hq_rand_b20"), ("hq_joint_b20", "hq_rand_b20"), ("hq_joint_b20", "hq_t1l_b20"),
        ("hq_t1l_b30", "hq_rand_b30"), ("hq_t1l_b30", "hq_stab_b30"), ("hq_t1l_b30", "hq_detconf_b30"), ("hq_t1l_b30", "hq_joint_b30"),
        ("hq_stab_b30", "hq_rand_b30"), ("hq_detconf_b30", "hq_rand_b30"), ("hq_joint_b30", "hq_rand_b30"),
        ("hq_joint_b30", "hq_t1l_b30"), ("hq_joint_b30", "hq_stab_b30"), ("hq_t1l_b30", "hq_detected_100gt"),
        ("hq_t1l_filter50", "hq_nonempty_b0"), ("hq_joint_filter50", "hq_nonempty_b0"), ("hq_stab_filter50", "hq_nonempty_b0"),
    ]
    hq_holm = [
        "hq_t1l_b30_vs_hq_rand_b30", "hq_t1l_b30_vs_hq_stab_b30",
        "hq_t1l_b30_vs_hq_detconf_b30", "hq_t1l_b30_vs_hq_joint_b30",
    ]
    arms_hq_5, pt_hq_5 = _summarize_block(by_arm, arm_meta, hq_all_17, "hq_nonempty_b0", "hq_detected_100gt", set(range(5)), hq_pairs_17, hq_holm)

    hq_pairs_10 = [
        ("hq_rand_b30", "hq_nonempty_b0"), ("hq_stab_b30", "hq_nonempty_b0"), ("hq_detconf_b30", "hq_nonempty_b0"),
        ("hq_joint_b30", "hq_nonempty_b0"), ("hq_t1l_b30", "hq_nonempty_b0"), ("hq_detected_100gt", "hq_nonempty_b0"),
        ("hq_t1l_b30", "hq_rand_b30"), ("hq_t1l_b30", "hq_stab_b30"), ("hq_t1l_b30", "hq_detconf_b30"), ("hq_t1l_b30", "hq_joint_b30"),
        ("hq_joint_b30", "hq_rand_b30"), ("hq_joint_b30", "hq_stab_b30"), ("hq_joint_b30", "hq_detconf_b30"),
        ("hq_detconf_b30", "hq_rand_b30"), ("hq_stab_b30", "hq_rand_b30"), ("hq_t1l_b30", "hq_detected_100gt"),
    ]
    arms_hq_10, pt_hq_10 = _summarize_block(by_arm, arm_meta, hq_primary_7, "hq_nonempty_b0", "hq_detected_100gt", set(range(10)), hq_pairs_10, hq_holm)

    sam_names = list(sam_arms.keys())
    sam_pairs_5 = [
        ("sam_rand_b30", "sam_nonempty_b0"), ("sam_stab_b30", "sam_nonempty_b0"), ("sam_detconf_b30", "sam_nonempty_b0"),
        ("sam_joint_b30", "sam_nonempty_b0"), ("sam_t1l_b30", "sam_nonempty_b0"), ("sam_detected_100gt", "sam_nonempty_b0"),
        ("sam_t1l_b30", "sam_rand_b30"), ("sam_t1l_b30", "sam_stab_b30"), ("sam_t1l_b30", "sam_detconf_b30"), ("sam_t1l_b30", "sam_joint_b30"),
        ("sam_joint_b30", "sam_rand_b30"), ("sam_joint_b30", "sam_stab_b30"), ("sam_joint_b30", "sam_detconf_b30"),
        ("sam_detconf_b30", "sam_rand_b30"), ("sam_stab_b30", "sam_rand_b30"), ("sam_t1l_b30", "sam_detected_100gt"),
    ]
    sam_holm = [
        "sam_t1l_b30_vs_sam_rand_b30", "sam_t1l_b30_vs_sam_stab_b30",
        "sam_t1l_b30_vs_sam_detconf_b30", "sam_t1l_b30_vs_sam_joint_b30",
    ]
    arms_sam_5, pt_sam_5 = _summarize_block(by_arm, arm_meta, sam_names, "sam_nonempty_b0", "sam_detected_100gt", set(range(5)), sam_pairs_5, sam_holm) if sam_names else ({}, {})

    summary = {
        "n_pool_total": 414,
        "scoring_hq": scoring_hq,
        "scoring_sam": scoring_sam,
        "arms_hq_5seed": arms_hq_5,
        "paired_tests_hq_5seed": pt_hq_5,
        "arms_hq_10seed": arms_hq_10,
        "paired_tests_hq_10seed": pt_hq_10,
        "arms_sam_5seed": arms_sam_5,
        "paired_tests_sam_5seed": pt_sam_5,
    }
    (out / "setting_b_v11_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Saved", out / "setting_b_v11_summary.json", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "results_v11" / "setting_b_v11")
    ap.add_argument("--phase", choices=["pool-sam", "yolo-sam5", "yolo-hq10", "summarize", "all"], default="all")
    a = ap.parse_args()
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    if a.phase in ("pool-sam", "all"):
        phase_pool_sam(out)
    if a.phase in ("yolo-sam5", "all"):
        _, _, _, _, _, sam_arms, _ = _build_all_arms_and_meta(out)
        _train_arms(out, sam_arms, out / "pool_masks_sam", "sam", seeds=(0, 1, 2, 3, 4))
    if a.phase in ("yolo-hq10", "all"):
        _, _, _, hq_arms, hq_primary_7, _, _ = _build_all_arms_and_meta(out)
        _train_arms(out, {k: hq_arms[k] for k in hq_primary_7}, out / "pool_masks_hq", "hq", seeds=(5, 6, 7, 8, 9))
    if a.phase in ("summarize", "all"):
        summarize_v11(out)


if __name__ == "__main__":
    main()
