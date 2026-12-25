"""PaperV13 Live Round-2 Repeatability & Deep Training Forensics Audit.

Isolates all outputs cleanly inside results_v12/round2_repeatability/ without touching
any finalized PaperV13 English submission files or results_v10..v12 artifacts.

Tests three stages on real data + live RTX 4080 GPU:
  Stage A: Frozen SAM 2.1-S & HQ-SAM ViT-B inference repeatability (Pass 1 vs Pass 2 across 10 images)
  Stage B: Meta-classifier repeatability (same-seed Run 1 vs Run 2, 5-seed variance s=0..4, bootstrap seed invariance)
  Stage C: Live YOLO11n-seg retraining Run 2 vs Run 1 on exact reconstructed hq_t1l_b30 Seed 0 + epoch curves & per-seed stats

Usage:
  python scripts/v13_round2_repeatability_audit.py
"""
from __future__ import annotations

import csv
import json
import os
import shutil
import sys
import time
from pathlib import Path

os.environ["YOLO_AUTOINSTALL"] = "false"
import cv2
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import analyze_v10 as av10  # noqa: E402
import analyze_v11 as av11  # noqa: E402
import stage1_benchmark_v6 as s1  # noqa: E402
import v7_quality_tiers as vt  # noqa: E402
from benchmark_2labelai_research import load_industrial_dataset  # noqa: E402
from benchmark_v2_q1 import YOLO_SEG_CKPT, gt_regions, write_yolo_split  # noqa: E402
from label_ai import LabelAI  # noqa: E402
from upgrade_v3 import V2, V2_WORK, read_gt  # noqa: E402
from v10_recompute_solidity import discrete_raster_solidity  # noqa: E402


OUT_DIR = ROOT / "results_v12" / "round2_repeatability"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def run_stage_a() -> dict:
    """Pass 1 vs Pass 2 inference determinism check on 10 real images (MVTec AD, MT, KSDD2)."""
    print("\n=== Stage A: Frozen SAM 2.1-S & HQ-SAM ViT-B Inference Repeatability (10 images) ===", flush=True)
    samples_main, _ = s1.load_samples({"MVTec_AD", "Magnetic_Tile"})
    mv_samples = [x for x in samples_main if x["suite"] == "MVTec_AD"]
    mt_samples = [x for x in samples_main if x["suite"] == "Magnetic_Tile"]
    ks_samples = json.loads((ROOT / "results_v7" / "ksdd2_samples.json").read_text(encoding="utf-8"))

    # Pick diverse categories cleanly: 4 MVTec, 3 MT, 3 KSDD2
    chosen = (
        [mv_samples[0], mv_samples[80], mv_samples[250], mv_samples[500]]
        + [mt_samples[0], mt_samples[120], mt_samples[220]]
        + [ks_samples[0], ks_samples[50], ks_samples[120]]
    )

    ai = LabelAI(model_path=s1.SAM_CKPT, default_domain_mode="agnostic", color_distance="opencv8")
    sam = vt.patch_sam2(ai._ensure_predictor())
    hq = s1.load_hq_model()

    records = []
    for sample in chosen:
        img = cv2.imread(sample["image_path"])
        gt = s1._read_mask(Path(sample["mask_path"]))
        if img.shape[:2] != gt.shape:
            gt = cv2.resize(gt, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        h, w = gt.shape
        shape = (h, w)
        regs = gt_regions(gt)
        boxes, _ = s1.make_boxes(gt, "pad30", f"2026:{sample['id']}:pad30")
        box = boxes[0]
        gx1, gy1, gx2, gy2 = regs[0]
        r_gt = np.zeros_like(gt)
        r_gt[gy1:gy2, gx1:gx2] = gt[gy1:gy2, gx1:gx2]

        # Run Pass 1 then reset_image + Run Pass 2 for both models
        sam_p, hq_p = [], []
        for _pass in range(2):
            sam.reset_image()
            sam.set_image(img)
            m_s, c_s, st_s = vt.sam2_one(sam, shape, box)
            sam_p.append((m_s, c_s, st_s, vt.iou(m_s, r_gt), discrete_raster_solidity(m_s)))

            hq.reset_image()
            hq.set_image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            m_h, c_h, st_h = vt.hq_one(hq, shape, box)
            hq_p.append((m_h, c_h, st_h, vt.iou(m_h, r_gt), discrete_raster_solidity(m_h)))

        sam_px_diff = int(np.sum((sam_p[0][0] > 0) != (sam_p[1][0] > 0)))
        hq_px_diff = int(np.sum((hq_p[0][0] > 0) != (hq_p[1][0] > 0)))
        records.append({
            "id": sample["id"],
            "suite": sample["suite"],
            "sam_px_diff": sam_px_diff,
            "sam_iou_diff": float(abs(sam_p[0][3] - sam_p[1][3])),
            "sam_conf_diff": float(abs(sam_p[0][1] - sam_p[1][1])),
            "sam_stab_diff": float(abs(sam_p[0][2] - sam_p[1][2])),
            "sam_sol_diff": float(abs(sam_p[0][4] - sam_p[1][4])),
            "hq_px_diff": hq_px_diff,
            "hq_iou_diff": float(abs(hq_p[0][3] - hq_p[1][3])),
            "hq_conf_diff": float(abs(hq_p[0][1] - hq_p[1][1])),
            "hq_stab_diff": float(abs(hq_p[0][2] - hq_p[1][2])),
            "hq_sol_diff": float(abs(hq_p[0][4] - hq_p[1][4])),
        })

    del sam, hq, ai
    torch.cuda.empty_cache()

    res = {
        "n_images": len(records),
        "sam_max_px_diff": max(r["sam_px_diff"] for r in records),
        "sam_max_iou_diff": max(r["sam_iou_diff"] for r in records),
        "sam_max_conf_diff": max(r["sam_conf_diff"] for r in records),
        "sam_max_stab_diff": max(r["sam_stab_diff"] for r in records),
        "sam_max_sol_diff": max(r["sam_sol_diff"] for r in records),
        "hq_max_px_diff": max(r["hq_px_diff"] for r in records),
        "hq_max_iou_diff": max(r["hq_iou_diff"] for r in records),
        "hq_max_conf_diff": max(r["hq_conf_diff"] for r in records),
        "hq_max_stab_diff": max(r["hq_stab_diff"] for r in records),
        "hq_max_sol_diff": max(r["hq_sol_diff"] for r in records),
        "per_image": records,
    }
    print("Stage A summary:", {k: v for k, v in res.items() if k != "per_image"}, flush=True)
    return res


def _fit_family_seed(fam: str, Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray, seed: int) -> np.ndarray:
    xtr, xte = av10.impute(Xtr, Xte)
    if fam == "gbdt":
        clf = HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
            min_samples_leaf=20, l2_regularization=1.0, random_state=seed,
        )
    elif fam == "lr":
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.5))
    elif fam == "rf":
        clf = RandomForestClassifier(
            n_estimators=200, max_depth=10, min_samples_leaf=20, random_state=seed, n_jobs=-1,
        )
    elif fam == "mlp":
        clf = make_pipeline(
            StandardScaler(),
            MLPClassifier(hidden_layer_sizes=(32, 16), alpha=1e-2, max_iter=300, early_stopping=True, random_state=seed),
        )
    else:
        raise ValueError(fam)
    clf.fit(xtr, ytr)
    return np.clip(clf.predict_proba(xte)[:, 1], 0.0, 1.0)


def run_stage_b() -> dict:
    """Meta-classifier exact Run 1 vs Run 2 + 5-seed stochasticity + bootstrap seed sensitivity."""
    print("\n=== Stage B: Meta-Classifier & Statistical Protocol Repeatability ===", flush=True)
    d, _ = av10.load_tiers([str(ROOT / "results_v10" / "tiers" / "tiers_main.csv")])
    dk, _ = av10.load_tiers([str(ROOT / "results_v10" / "tiers" / "tiers_ksdd2.csv")])
    F_hq = av10.target_frame(d, "hq")
    FK_hq = av10.target_frame(dk, "hq")

    # 1. Exact data distribution statistics per suite
    suite_stats = {}
    for bb in ["sam", "hq"]:
        Fb = av10.target_frame(d, bb)
        FKb = av10.target_frame(dk, bb)
        for sname, df_s in [("MVTec_AD", Fb[Fb.suite == "MVTec_AD"]), ("VisA", Fb[Fb.suite == "VisA"]), ("Magnetic_Tile", Fb[Fb.suite == "Magnetic_Tile"]), ("KSDD2", FKb)]:
            y = (df_s.iou_full < 0.5).to_numpy()
            suite_stats[f"{bb}/{sname}"] = {
                "n_rows": int(len(df_s)),
                "n_pos_err": int(y.sum()),
                "n_neg_ok": int((~y).sum()),
                "pos_rate": float(y.mean()),
                "n_categories": int(df_s.category.nunique()),
            }

    # 2. Same-seed Run 1 vs Run 2 (seed=0) AND Multi-seed sensitivity (seeds 0..4)
    # Use HQ MVTec AD LOCO (15 folds) and HQ All-3 -> KSDD2 zero-shot transfer
    mv = F_hq[F_hq.suite == "MVTec_AD"].reset_index(drop=True)
    X_mv, y_mv, g_mv = mv[av10.T1L].to_numpy(float), (mv.iou_full < 0.5).to_numpy(), mv.category.to_numpy()
    X_all, y_all = F_hq[av10.T1L].to_numpy(float), (F_hq.iou_full < 0.5).to_numpy()
    X_ks, y_ks = FK_hq[av10.T1L].to_numpy(float), (FK_hq.iou_full < 0.5).to_numpy()

    def eval_loco(fam: str, seed: int) -> dict:
        p = np.full(len(y_mv), np.nan)
        for g in np.unique(g_mv):
            te = g_mv == g
            p[te] = _fit_family_seed(fam, X_mv[~te], y_mv[~te], X_mv[te], seed)
        s = av10.summary(y_mv, p)
        s["ece"] = av11.ece_score(y_mv, p, 10)
        s["brier"] = av11.brier_score(y_mv, p)
        return {"metrics": s, "preds": p}

    def eval_ksdd2(fam: str, seed: int) -> dict:
        p = _fit_family_seed(fam, X_all, y_all, X_ks, seed)
        s = av10.summary(y_ks, p)
        s["ece"] = av11.ece_score(y_ks, p, 10)
        s["brier"] = av11.brier_score(y_ks, p)
        return {"metrics": s, "preds": p}

    same_seed_r1_vs_r2 = {}
    multi_seed_5 = {}
    for eval_name, fn in [("HQ_MVTec_LOCO", eval_loco), ("HQ_All3_to_KSDD2", eval_ksdd2)]:
        same_seed_r1_vs_r2[eval_name] = {}
        multi_seed_5[eval_name] = {}
        for fam in ["gbdt", "lr", "rf", "mlp"]:
            r1 = fn(fam, 0)
            r2 = fn(fam, 0)
            same_seed_r1_vs_r2[eval_name][fam] = {
                "auroc_run1": r1["metrics"]["auroc"],
                "auroc_run2": r2["metrics"]["auroc"],
                "delta_auroc": float(abs(r1["metrics"]["auroc"] - r2["metrics"]["auroc"])),
                "max_pred_diff": float(np.max(np.abs(r1["preds"] - r2["preds"]))),
                "delta_ece": float(abs(r1["metrics"]["ece"] - r2["metrics"]["ece"])),
                "delta_brier": float(abs(r1["metrics"]["brier"] - r2["metrics"]["brier"])),
            }
            seed_aurocs, seed_eces, seed_briers = [r1["metrics"]["auroc"]], [r1["metrics"]["ece"]], [r1["metrics"]["brier"]]
            for sd in (1, 2, 3, 4):
                rs = fn(fam, sd)
                seed_aurocs.append(rs["metrics"]["auroc"])
                seed_eces.append(rs["metrics"]["ece"])
                seed_briers.append(rs["metrics"]["brier"])
            multi_seed_5[eval_name][fam] = {
                "seeds_auroc": [float(x) for x in seed_aurocs],
                "mean_auroc": float(np.mean(seed_aurocs)),
                "sd_auroc": float(np.std(seed_aurocs, ddof=1)),
                "range_auroc": float(max(seed_aurocs) - min(seed_aurocs)),
                "mean_ece": float(np.mean(seed_eces)),
                "sd_ece": float(np.std(seed_eces, ddof=1)),
                "mean_brier": float(np.mean(seed_briers)),
                "sd_brier": float(np.std(seed_briers, ddof=1)),
            }

    # 3. Bootstrap CI seed invariance on HQ MVTec LOCO T1L GBDT predictions
    mv_preds_gbdt = eval_loco("gbdt", 0)["preds"]
    boot_seeds = {}
    for bs in (2026, 2027, 9999):
        ci = av10.cluster_boot(
            g_mv,
            lambda idx, y=y_mv, p=mv_preds_gbdt: {"auroc": av10.auroc(y[idx], p[idx])},
            nboot=10000,
            seed=bs,
        )["auroc"]
        boot_seeds[str(bs)] = [float(ci[0]), float(ci[1])]

    out = {
        "suite_stats": suite_stats,
        "same_seed_r1_vs_r2": same_seed_r1_vs_r2,
        "multi_seed_5": multi_seed_5,
        "bootstrap_seed_check_hq_mvtec_loco_gbdt": boot_seeds,
    }
    print("Stage B same-seed deltas (HQ_MVTec_LOCO):", {k: v["delta_auroc"] for k, v in same_seed_r1_vs_r2["HQ_MVTec_LOCO"].items()}, flush=True)
    print("Stage B 5-seed SDs (HQ_MVTec_LOCO):", {k: round(v["sd_auroc"], 6) for k, v in multi_seed_5["HQ_MVTec_LOCO"].items()}, flush=True)
    return out


def run_stage_c() -> dict:
    """Reconstruct exact hq_t1l_b30 Seed 0, train Run 2 on GPU, compare vs Run 1 + aggregate all 175 historical CSV runs."""
    print("\n=== Stage C: Live GPU YOLO11n-seg Retraining Run 2 vs Run 1 + All-Seed Forensics ===", flush=True)
    from ultralytics import YOLO

    v10_dir = ROOT / "results_v10" / "setting_b_v10"
    v12_csv = ROOT / "results_v12" / "setting_b_v12" / "hitl_downstream_v12.csv"
    r1_curve_csv = v10_dir / "yolo_work" / "runs" / "hq_t1l_b30_s0" / "results.csv"

    splits = json.loads((V2 / "settingB_splits.json").read_text(encoding="utf-8"))
    samples = {s["id"]: s for s in load_industrial_dataset()}
    gts = {sid: read_gt(samples[sid]["mask_path"]) for sid in samples}
    img_risk = json.loads((v10_dir / "pool_hq_risk.json").read_text(encoding="utf-8"))
    img_df = pd.read_csv(v10_dir / "pool_hq_images.csv")
    img_map = {r["id"]: r for _, r in img_df[img_df.split == "pool"].iterrows()}
    mask_dir = v10_dir / "pool_masks_hq"

    seed_train = [samples[i] for i in splits["seed_train"]]
    seed_val = [samples[i] for i in splits["seed_val"]]
    pool = [samples[i] for i in splits["pool"]]
    nonempty = [s for s in pool if int(img_map[s["id"]]["pred_empty"]) == 0]
    by_t1l_desc = sorted(nonempty, key=lambda s: (-img_risk[s["id"]]["t1l_gbdt"], s["id"]))
    n30 = round(0.30 * len(nonempty))
    reviewed_ids = {s["id"] for s in by_t1l_desc[:n30]}
    items = [(s, "gt" if s["id"] in reviewed_ids else "hq") for s in nonempty]
    ious = [1.0 if src == "gt" else float(img_map[s["id"]]["iou"]) for s, src in items]

    # Strict bit-for-bit verification before training
    assert len(seed_train) == 107 and len(seed_val) == 30 and len(pool) == 414
    assert len(items) == 255 and len(reviewed_ids) == 76
    mean_pool_iou = float(np.mean(ious))
    assert abs(mean_pool_iou - 0.70563) < 1e-4, f"Unexpected pool IoU {mean_pool_iou}"

    work = OUT_DIR / "yolo_work_r2"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    data_root = work / "arm_hq_t1l_b30_r2_s0"
    mb = dict(gts)
    for s, src in items:
        if src == "hq":
            m_hq = cv2.imread(str(mask_dir / f"{s['id']}__hq.png"), cv2.IMREAD_GRAYSCALE)
            assert m_hq is not None, f"Missing {s['id']}__hq.png"
            mb[s["id"]] = m_hq
    train_items = list(seed_train) + [s for s, _ in items]
    write_yolo_split(data_root, "train", train_items, mb)
    write_yolo_split(data_root, "val", seed_val, gts)

    yaml = data_root / "data.yaml"
    yaml.write_text(f"path: {data_root.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: defect\n", encoding="utf-8")

    t0 = time.perf_counter()
    model = YOLO(str(YOLO_SEG_CKPT))
    model.train(
        data=str(yaml), epochs=30, imgsz=512, batch=16, seed=0, deterministic=True,
        project=str(work.resolve() / "runs"), name="hq_t1l_b30_r2_s0", exist_ok=True, verbose=False, workers=0, plots=False,
    )
    train_sec = round(time.perf_counter() - t0, 1)

    opt_cls = type(model.trainer.optimizer).__name__
    opt_lr0 = float(model.trainer.optimizer.param_groups[0]["lr"])
    n_params = int(sum(p.numel() for p in model.trainer.model.parameters()))
    save_dir = Path(model.trainer.save_dir)
    best = save_dir / "weights" / ("best.pt" if (save_dir / "weights" / "best.pt").exists() else "last.pt")
    ev = YOLO(str(best)).val(data=str(V2_WORK / "test.yaml"), split="test", imgsz=512, batch=16, verbose=False, workers=0, plots=False)

    run2_metrics = {
        "train_sec": train_sec,
        "seg_map50": round(float(ev.seg.map50), 4),
        "seg_map50_95": round(float(ev.seg.map), 4),
        "box_map50": round(float(ev.box.map50), 4),
        "resolved_optimizer": opt_cls,
        "final_lr_pg0": opt_lr0,
        "n_params": n_params,
    }

    # Copy Run 2 results.csv out, then remove duplicated images & weights to save disk space
    r2_curve_csv = save_dir / "results.csv"
    shutil.copy2(r2_curve_csv, OUT_DIR / "yolo_r2_results.csv")
    df_r2 = pd.read_csv(r2_curve_csv)
    df_r2.columns = [c.strip() for c in df_r2.columns]
    df_r1 = pd.read_csv(r1_curve_csv)
    df_r1.columns = [c.strip() for c in df_r1.columns]

    # Compare Run 1 vs Run 2 from hitl_downstream_v12.csv & epoch-by-epoch
    df_all = pd.read_csv(v12_csv)
    r1_row = df_all[(df_all.arm == "hq_t1l_b30") & (df_all.seed == 0)].iloc[0].to_dict()

    epoch_comp = []
    for ep in [1, 3, 10, 15, 20, 21, 25, 30]:
        a = df_r1[df_r1.epoch == ep].iloc[0]
        b = df_r2[df_r2.epoch == ep].iloc[0]
        epoch_comp.append({
            "epoch": ep,
            "r1_box_loss": float(a["train/box_loss"]),
            "r2_box_loss": float(b["train/box_loss"]),
            "r1_seg_loss": float(a["train/seg_loss"]),
            "r2_seg_loss": float(b["train/seg_loss"]),
            "r1_val_map50": float(a["metrics/mAP50(M)"]),
            "r2_val_map50": float(b["metrics/mAP50(M)"]),
            "lr_pg0": float(b["lr/pg0"]),
        })

    # Per-seed breakdown across primary arms in hitl_downstream_v12.csv
    arm_seed_details = {}
    for arm_name in [
        "hq_nonempty_b0", "hq_rand_multi_b30", "hq_rand_b30", "hq_stab_b30",
        "hq_detconf_b30", "hq_joint_b30", "hq_t1l_b30", "hq_detected_100gt",
        "sam_nonempty_b0", "sam_rand_multi_b30", "sam_conf_b30", "sam_t1l_b30", "hq_t1l_filter50"
    ]:
        sub = df_all[df_all.arm == arm_name].sort_values("seed")
        arm_seed_details[arm_name] = {
            "n_seeds": int(len(sub)),
            "seeds": [int(x) for x in sub.seed],
            "seg_map50_per_seed": [float(x) for x in sub.seg_map50],
            "seg_map50_95_per_seed": [float(x) for x in sub.seg_map50_95],
            "train_sec_per_seed": [float(x) for x in sub.train_sec],
            "mean_m50": float(sub.seg_map50.mean()),
            "sd_m50": float(sub.seg_map50.std(ddof=1)),
            "min_m50": float(sub.seg_map50.min()),
            "max_m50": float(sub.seg_map50.max()),
        }

    # Cleanup heavy temp copy folder
    shutil.rmtree(work, ignore_errors=True)

    return {
        "reconstruction_check": {
            "n_seed_train": len(seed_train),
            "n_seed_val": len(seed_val),
            "n_pool_total": len(pool),
            "n_pool_nonempty": len(items),
            "n_human_gt": len(reviewed_ids),
            "mean_pool_iou": mean_pool_iou,
            "n_test_imgs": 137,
        },
        "run1_s0": {
            "seg_map50": float(r1_row["seg_map50"]),
            "seg_map50_95": float(r1_row["seg_map50_95"]),
            "box_map50": float(r1_row["box_map50"]),
            "train_sec": float(r1_row["train_sec"]),
        },
        "run2_s0": run2_metrics,
        "deltas_r2_minus_r1": {
            "seg_map50": round(run2_metrics["seg_map50"] - float(r1_row["seg_map50"]), 4),
            "seg_map50_95": round(run2_metrics["seg_map50_95"] - float(r1_row["seg_map50_95"]), 4),
            "box_map50": round(run2_metrics["box_map50"] - float(r1_row["box_map50"]), 4),
            "max_abs_val_map50_diff_across_epochs": float(np.max(np.abs(df_r2["metrics/mAP50(M)"].to_numpy() - df_r1["metrics/mAP50(M)"].to_numpy()))),
            "max_abs_train_seg_loss_diff": float(np.max(np.abs(df_r2["train/seg_loss"].to_numpy() - df_r1["train/seg_loss"].to_numpy()))),
            "r1_best_val_epoch": int(df_r1.loc[df_r1["metrics/mAP50(M)"].idxmax(), "epoch"]),
            "r2_best_val_epoch": int(df_r2.loc[df_r2["metrics/mAP50(M)"].idxmax(), "epoch"]),
            "r1_ep1_train_seg_loss": float(df_r1.iloc[0]["train/seg_loss"]),
            "r2_ep1_train_seg_loss": float(df_r2.iloc[0]["train/seg_loss"]),
        },
        "epoch_comparison": epoch_comp,
        "arm_seed_details": arm_seed_details,
    }


def main():
    t_start = time.perf_counter()
    env = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
    }
    stage_a = run_stage_a()
    stage_b = run_stage_b()
    stage_c = run_stage_c()

    summary = {
        "environment": env,
        "total_audit_sec": round(time.perf_counter() - t_start, 1),
        "stage_a_frozen_sam": stage_a,
        "stage_b_meta_classifiers": stage_b,
        "stage_c_yolo_downstream": stage_c,
    }
    out_json = OUT_DIR / "round2_audit_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nSAVED:", out_json, "| total sec:", summary["total_audit_sec"], flush=True)
    print("STAGE C RUN1 vs RUN2:", summary["stage_c_yolo_downstream"]["run1_s0"], "vs", summary["stage_c_yolo_downstream"]["run2_s0"], flush=True)


if __name__ == "__main__":
    main()
