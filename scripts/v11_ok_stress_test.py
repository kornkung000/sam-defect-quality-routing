"""PaperV11 Step 2b: Factory Defect-Free (OK-Image) Stress Test across 1,419 real normal images.

Evaluates upstream seed detector false positives and mask quality / gating behavior when
up to 1,419 real defect-free images (467 MVTec AD test/good + 952 Magnetic Tile MT_Free)
are mixed into the 414-image unlabelled pool across 4 OK-prevalence regimes (0%, 50%, 66.7%, 77.4%).

Usage (repo root):
  .venv/Scripts/python.exe scripts/v11_ok_stress_test.py --out results_v11/ok_stress
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

os.environ["YOLO_AUTOINSTALL"] = "false"
import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import analyze_v10 as av10  # noqa: E402
import stage1_benchmark_v6 as s1  # noqa: E402
import v7_quality_tiers as vt  # noqa: E402
from benchmark_v2_q1 import write_csv  # noqa: E402
from label_ai import LabelAI  # noqa: E402
from upgrade_v3 import DET  # noqa: E402
from v10_setting_b_hitl import det_boxes_with_conf, t1light_features  # noqa: E402

IB = ROOT.parent / "industrial_benchmark"
IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def collect_ok_images() -> list[dict]:
    mv_good = sorted(
        p for p in (IB / "mvtec_ad_full").glob("*/test/good/*")
        if p.is_file() and p.suffix.lower() in IMG_EXTS
    )
    mt_free = sorted(
        p for d in (IB / "magnetic_tile_raw").rglob("MT_Free") if d.is_dir()
        for p in d.rglob("*.jpg")
        if p.is_file()
    )
    assert len(mv_good) == 467, f"Expected 467 MVTec good images, got {len(mv_good)}"
    assert len(mt_free) == 952, f"Expected 952 MT_Free images, got {len(mt_free)}"

    items = []
    for p in mv_good:
        cat = p.parts[-4]
        items.append({
            "id": f"ok__mvtec__{cat}__{p.stem}",
            "suite": "MVTec_AD",
            "category": cat,
            "image_path": str(p),
        })
    for p in mt_free:
        items.append({
            "id": f"ok__mt__MT_Free__{p.stem}",
            "suite": "Magnetic_Tile",
            "category": "MT_Free",
            "image_path": str(p),
        })
    return items


def run_ok_inference(out: Path):
    from ultralytics import YOLO

    ok_items = collect_ok_images()
    det = YOLO(str(DET))
    hq = s1.load_hq_model()
    ai = LabelAI(model_path=s1.SAM_CKPT, default_domain_mode="agnostic", color_distance="opencv8")
    sam = vt.patch_sam2(ai._ensure_predictor())

    img_rows, hq_rows, sam_rows = [], [], []
    t0 = time.perf_counter()
    for k, item in enumerate(ok_items, 1):
        img = cv2.imread(item["image_path"])
        h, w = img.shape[:2]
        shape = (h, w)
        boxes, confs, _ = det_boxes_with_conf(det, img, h, w)
        img_rows.append({
            "id": item["id"],
            "suite": item["suite"],
            "category": item["category"],
            "n_boxes": len(boxes),
            "max_det_conf": round(float(max(confs)), 6) if confs else 0.0,
        })
        if boxes:
            hq.reset_image()
            hq.set_image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            with ai.lock:
                sam.reset_image()
                sam.set_image(img)  # BGR for Ultralytics SAM 2.1
                for ri, (b, dconf) in enumerate(zip(boxes, confs)):
                    mh, ch, sh = vt.hq_one(hq, shape, b)
                    fh = t1light_features(b, mh, ch, sh)
                    hq_rows.append({
                        "id": item["id"], "suite": item["suite"], "category": item["category"],
                        "region": ri, "is_ok_image": 1, "box_has_gt": 0,
                        "det_conf": round(float(dconf), 6), "iou_region": 0.0, "iou_union": 0.0,
                        **{kf: round(float(vf), 6) for kf, vf in fh.items()},
                    })
                    ms, cs, ss = vt.sam2_one(sam, shape, b)
                    fs = t1light_features(b, ms, cs, ss)
                    sam_rows.append({
                        "id": item["id"], "suite": item["suite"], "category": item["category"],
                        "region": ri, "is_ok_image": 1, "box_has_gt": 0,
                        "det_conf": round(float(dconf), 6), "iou_region": 0.0, "iou_union": 0.0,
                        **{kf: round(float(vf), 6) for kf, vf in fs.items()},
                    })
        if k % 200 == 0 or k == len(ok_items):
            print(f"[ok_infer] {k}/{len(ok_items)} | fp_boxes={len(hq_rows)} | {(time.perf_counter() - t0)/60:.1f} min", flush=True)

    write_csv(out / "ok_images.csv", img_rows)
    write_csv(out / "ok_hq_regions.csv", hq_rows)
    write_csv(out / "ok_sam_regions.csv", sam_rows)


def _score_ok_regions(out: Path, target: str) -> pd.DataFrame:
    d_v10, _ = av10.load_tiers([str(ROOT / "results_v10" / "tiers" / "tiers_main.csv")])
    F_t = av10.target_frame(d_v10, target)
    tr = F_t[F_t.suite == "VisA"].reset_index(drop=True)
    Xtr = tr[av10.T1L].to_numpy(float)
    ytr = (tr.iou_full < 0.5).to_numpy()

    df = pd.read_csv(out / f"ok_{target}_regions.csv")
    df["stability"] = np.nan_to_num(df["stability"].to_numpy(float), nan=0.0)
    df["conf"] = np.nan_to_num(df["conf"].to_numpy(float), nan=0.0)
    sol = df["solidity"].to_numpy(float)
    assert int(np.sum(sol > 1.0)) == 0 and int(np.sum(sol < 0.0)) == 0

    Xe = df[av10.T1L].to_numpy(float)
    pg, pl, _, _, _ = av10.fit_predict(Xtr, ytr, Xe)
    det_conf = df["det_conf"].to_numpy(float)
    df["risk_t1l_gbdt"] = pg
    df["risk_t1l_lr"] = pl
    df["risk_t1l_ens"] = 0.5 * (pg + pl)
    df["risk_det"] = 1.0 - det_conf
    df["risk_joint_gbdt"] = 1.0 - det_conf * (1.0 - pg)
    df["risk_joint_lr"] = 1.0 - det_conf * (1.0 - pl)
    df["risk_stab"] = -df["stability"].to_numpy(float)
    df["risk_conf"] = -df["conf"].to_numpy(float)
    df.to_csv(out / f"ok_{target}_regions_scored.csv", index=False)
    return df


def _stratified_ok_ids(ok_imgs: pd.DataFrame, target_n: int, seed: int = 2026) -> set[str]:
    if target_n <= 0:
        return set()
    if target_n >= len(ok_imgs):
        return set(ok_imgs["id"].tolist())
    rng = random.Random(seed)
    mv_ids = sorted(ok_imgs[ok_imgs.suite == "MVTec_AD"]["id"].tolist())
    mt_ids = sorted(ok_imgs[ok_imgs.suite == "Magnetic_Tile"]["id"].tolist())
    n_mv = round(target_n * len(mv_ids) / len(ok_imgs))
    n_mt = target_n - n_mv
    return set(rng.sample(mv_ids, n_mv)) | set(rng.sample(mt_ids, n_mt))


def evaluate_regimes(out: Path, setting_b_dir: Path, nboot: int = 10000):
    ok_imgs = pd.read_csv(out / "ok_images.csv")
    regimes_n_ok = [
        ("ok_0pct", 0),
        ("ok_50pct", 414),
        ("ok_67pct", 828),
        ("ok_77pct", len(ok_imgs)),
    ]
    ok_id_sets = {name: _stratified_ok_ids(ok_imgs, n_ok, seed=2026) for name, n_ok in regimes_n_ok}

    summary = {
        "n_defect_pool_imgs": 414,
        "n_ok_corpus_total": int(len(ok_imgs)),
        "n_ok_mvtec_good": int((ok_imgs.suite == "MVTec_AD").sum()),
        "n_ok_mt_free": int((ok_imgs.suite == "Magnetic_Tile").sum()),
        "ok_imgs_with_fp": int((ok_imgs.n_boxes > 0).sum()),
        "ok_imgs_fp_rate": float((ok_imgs.n_boxes > 0).mean()),
        "ok_total_fp_boxes": int(ok_imgs.n_boxes.sum()),
        "ok_mvtec_with_fp": int(((ok_imgs.suite == "MVTec_AD") & (ok_imgs.n_boxes > 0)).sum()),
        "ok_mt_with_fp": int(((ok_imgs.suite == "Magnetic_Tile") & (ok_imgs.n_boxes > 0)).sum()),
        "backbones": {},
    }

    for target in ("hq", "sam"):
        ok_reg = _score_ok_regions(out, target)
        def_reg = pd.read_csv(setting_b_dir / f"pool_{target}_regions_scored.csv")
        def_reg["is_ok_image"] = 0

        keep_cols = [
            "id", "suite", "category", "region", "is_ok_image", "box_has_gt",
            "det_conf", "iou_region", "iou_union",
            "risk_t1l_gbdt", "risk_t1l_lr", "risk_t1l_ens", "risk_det",
            "risk_joint_gbdt", "risk_joint_lr", "risk_stab", "risk_conf",
        ]
        def_sub = def_reg[keep_cols].copy()
        ok_sub_all = ok_reg[keep_cols].copy()

        bb_out = {}
        for rname, n_ok in regimes_n_ok:
            ok_ids = ok_id_sets[rname]
            ok_imgs_sub = ok_imgs[ok_imgs["id"].isin(ok_ids)]
            ok_reg_sub = ok_sub_all[ok_sub_all["id"].isin(ok_ids)]
            comb = pd.concat([def_sub, ok_reg_sub], ignore_index=True)

            ye_bad = (comb["iou_region"].to_numpy(float) < 0.5)
            ye_fp = (comb["box_has_gt"].to_numpy(int) == 0)
            groups = comb["id"].to_numpy()
            det_conf = comb["det_conf"].to_numpy(float)

            score_map = {
                "T1L_gbdt": comb["risk_t1l_gbdt"].to_numpy(float),
                "T1L_lr": comb["risk_t1l_lr"].to_numpy(float),
                "T1L_ens": comb["risk_t1l_ens"].to_numpy(float),
                "det_conf": comb["risk_det"].to_numpy(float),
                "joint_gbdt": comb["risk_joint_gbdt"].to_numpy(float),
                "joint_lr": comb["risk_joint_lr"].to_numpy(float),
                "stability": comb["risk_stab"].to_numpy(float),
                "conf": comb["risk_conf"].to_numpy(float),
            }

            def eval_y(y_vec):
                metrics = {}
                for k, v in score_map.items():
                    metrics[k] = {
                        "auroc": float(roc_auc_score(y_vec, v)),
                        "auprc": float(average_precision_score(y_vec, v)),
                        "escape@30": float(av10.escape(y_vec, v, 0.30)),
                    }

                def bfn(idx, y=y_vec, sm=score_map):
                    o = {k: av10.auroc(y[idx], v[idx]) for k, v in sm.items()}
                    o["joint_gbdt-T1L_gbdt"] = o["joint_gbdt"] - o["T1L_gbdt"]
                    o["joint_gbdt-det_conf"] = o["joint_gbdt"] - o["det_conf"]
                    o["joint_gbdt-stability"] = o["joint_gbdt"] - o["stability"]
                    o["joint_gbdt-conf"] = o["joint_gbdt"] - o["conf"]
                    return o

                cis = av10.cluster_boot(groups, bfn, nboot=nboot)
                return metrics, cis

            bad_m, bad_ci = eval_y(ye_bad)
            fp_m, fp_ci = eval_y(ye_fp)

            two_stage = {}
            k30 = round(0.30 * len(comb))
            pg = score_map["T1L_gbdt"]
            r_det = score_map["det_conf"]
            for tau in (0.35, 0.45, 0.55):
                s1_mask = det_conf < tau
                surv = ~s1_mask
                surv_auroc = float(roc_auc_score(ye_bad[surv], pg[surv])) if ye_bad[surv].sum() not in (0, surv.sum()) else float("nan")
                comb_score = np.where(s1_mask, 1.0 + r_det, pg)
                top_idx = np.argsort(-comb_score, kind="stable")[:k30]
                two_stage[f"tau={tau:.2f}"] = {
                    "stage1_flagged_regions": int(s1_mask.sum()),
                    "stage1_fp_recall": float((s1_mask & ye_fp).sum() / max(1, int(ye_fp.sum()))),
                    "stage1_fp_precision": float((s1_mask & ye_fp).sum() / max(1, int(s1_mask.sum()))),
                    "stage2_surviving_regions": int(surv.sum()),
                    "stage2_surviving_bad_rate": float(ye_bad[surv].mean()),
                    "stage2_surviving_t1l_auroc": surv_auroc,
                    "combined_top30_fp_recall": float(ye_fp[top_idx].sum() / max(1, int(ye_fp.sum()))),
                    "combined_top30_bad_precision": float(ye_bad[top_idx].mean()),
                }

            bb_out[rname] = {
                "n_defect_imgs": 414,
                "n_ok_imgs": int(n_ok),
                "ok_img_share": float(n_ok / (414 + n_ok)),
                "n_ok_imgs_with_fp": int((ok_imgs_sub["n_boxes"] > 0).sum()) if n_ok > 0 else 0,
                "n_ok_fp_boxes": int(len(ok_reg_sub)),
                "n_total_regions": int(len(comb)),
                "overall_fp_box_rate": float(ye_fp.mean()),
                "overall_bad_mask_rate": float(ye_bad.mean()),
                "bad_mask_detection": bad_m,
                "bad_mask_ci": bad_ci,
                "fp_box_detection": fp_m,
                "fp_box_ci": fp_ci,
                "two_stage_gating": two_stage,
            }
            print(
                f"OK-stress {target}/{rname}: fp_rate={ye_fp.mean():.3f} bad_rate={ye_bad.mean():.3f} | "
                f"T1L={bad_m['T1L_gbdt']['auroc']:.3f} det={bad_m['det_conf']['auroc']:.3f} "
                f"Joint={bad_m['joint_gbdt']['auroc']:.3f} JointLR={bad_m['joint_lr']['auroc']:.3f} | "
                f"Gate0.45_FPrec={two_stage['tau=0.45']['stage1_fp_recall']:.3f}",
                flush=True,
            )
        summary["backbones"][target] = bb_out

    (out / "ok_stress_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Saved", out / "ok_stress_summary.json", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "results_v11" / "ok_stress")
    ap.add_argument("--setting-b-dir", type=Path, default=ROOT / "results_v11" / "setting_b_v11")
    ap.add_argument("--recompute-summary", action="store_true")
    ap.add_argument("--nboot", type=int, default=10000)
    a = ap.parse_args()
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if not a.recompute_summary:
        run_ok_inference(out)
    evaluate_regimes(out, a.setting_b_dir.resolve(), nboot=a.nboot)


if __name__ == "__main__":
    main()
