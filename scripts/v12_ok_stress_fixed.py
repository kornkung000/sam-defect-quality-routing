"""PaperV12 Step 3: Fixed OK-Image Prevalence Stress Test & Budget-Matched Two-Stage Routing.

Fixes two flaws discovered in Paper V11 Sec. 5.7 (v11_ok_stress_test.py):
  1. Stage-1 threshold gating (tau=0.45) flagged 59.6%-65.9% of all regions, exceeding the
     b=30% review budget so combined_top30 came 100% from Stage-1 det_conf and Stage-2 T1-L was
     never reached, while surviving FPs depressed Stage-2 T1-L AUROC below 0.50.
     -> V12 transparently audits threshold gating (including exact stage1_flag_rate and
        true_defect_only_t1l_auroc) AND implements genuine budget-matched Two-Stage Routing
        at fixed total budget b=30% (Stage 1 det_conf allocates b1 in {10%, 15%, 20%},
        Stage 2 T1-L allocates the remaining 30%-b1 among survivors).
  2. Explicitly reports SAM 2.1-S native `conf` alongside T1-L, det_conf, Stability, and Joint
     Eq. (4) across all 4 OK regimes (0%, 50.0%, 66.7%, 77.4% OK) with cluster-bootstrap 95% CIs.

Reads cached V11 scored CSVs read-only and writes clean V12 JSON to results_v12/ok_stress/.

Usage (repo root):
  .venv/Scripts/python.exe scripts/v12_ok_stress_fixed.py --out results_v12/ok_stress
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import analyze_v10 as av10  # noqa: E402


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


def _eval_top_k(top_idx: np.ndarray, ye_bad: np.ndarray, ye_fp: np.ndarray, has_gt: np.ndarray) -> dict[str, float]:
    ye_def_err = ye_bad & (has_gt == 1)
    n_sel = max(1, int(len(top_idx)))
    return {
        "n_routed": int(len(top_idx)),
        "bad_precision": float(ye_bad[top_idx].mean()),
        "bad_recall": float(ye_bad[top_idx].sum() / max(1, int(ye_bad.sum()))),
        "fp_recall": float(ye_fp[top_idx].sum() / max(1, int(ye_fp.sum()))),
        "fp_precision": float(ye_fp[top_idx].sum() / n_sel),
        "true_defect_err_recall": float(ye_def_err[top_idx].sum() / max(1, int(ye_def_err.sum()))),
        "true_defect_err_precision": float(ye_def_err[top_idx].sum() / n_sel),
    }


def evaluate_fixed(out: Path, ok_dir: Path, setb_dir: Path, nboot: int = 10000) -> None:
    out.mkdir(parents=True, exist_ok=True)
    ok_imgs = pd.read_csv(ok_dir / "ok_images.csv")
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

    keep_cols = [
        "id", "suite", "category", "region", "is_ok_image", "box_has_gt",
        "det_conf", "iou_region", "iou_union",
        "risk_t1l_gbdt", "risk_t1l_lr", "risk_t1l_ens", "risk_det",
        "risk_joint_gbdt", "risk_joint_lr", "risk_stab", "risk_conf",
    ]

    for target in ("hq", "sam"):
        ok_reg = pd.read_csv(ok_dir / f"ok_{target}_regions_scored.csv")[keep_cols].copy()
        def_reg = pd.read_csv(setb_dir / f"pool_{target}_regions_scored.csv")
        def_reg["is_ok_image"] = 0
        def_sub = def_reg[keep_cols].copy()

        bb_out = {}
        for rname, n_ok in regimes_n_ok:
            ok_ids = ok_id_sets[rname]
            ok_imgs_sub = ok_imgs[ok_imgs["id"].isin(ok_ids)]
            ok_reg_sub = ok_reg[ok_reg["id"].isin(ok_ids)]
            comb = pd.concat([def_sub, ok_reg_sub], ignore_index=True)

            ye_bad = (comb["iou_region"].to_numpy(float) < 0.5)
            ye_fp = (comb["box_has_gt"].to_numpy(int) == 0)
            has_gt = comb["box_has_gt"].to_numpy(int)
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
                    o["T1L_gbdt-conf"] = o["T1L_gbdt"] - o["conf"]
                    o["det_conf-conf"] = o["det_conf"] - o["conf"]
                    o["det_conf-joint_gbdt"] = o["det_conf"] - o["joint_gbdt"]
                    return o

                cis = av10.cluster_boot(groups, bfn, nboot=nboot)
                return metrics, cis

            bad_m, bad_ci = eval_y(ye_bad)
            fp_m, fp_ci = eval_y(ye_fp)

            # Union-GT bad mask detection check for completeness
            ye_bad_union = (comb["iou_union"].to_numpy(float) < 0.5)
            bad_union_m = {
                k: {"auroc": float(roc_auc_score(ye_bad_union, v)), "auprc": float(average_precision_score(ye_bad_union, v))}
                for k, v in score_map.items()
            }

            # 1. Threshold gating audit (V11 transparency fix)
            pg = score_map["T1L_gbdt"]
            r_det = score_map["det_conf"]
            k30 = round(0.30 * len(comb))
            gt_mask = has_gt == 1
            true_def_t1l_auroc = float(roc_auc_score(ye_bad[gt_mask], pg[gt_mask]))

            thresh_audit = {}
            for tau in (0.35, 0.45, 0.55):
                s1_mask = det_conf < tau
                surv = ~s1_mask
                surv_auroc = float(roc_auc_score(ye_bad[surv], pg[surv])) if ye_bad[surv].sum() not in (0, surv.sum()) else float("nan")
                surv_gt_only_mask = surv & gt_mask
                surv_def_auroc = (
                    float(roc_auc_score(ye_bad[surv_gt_only_mask], pg[surv_gt_only_mask]))
                    if ye_bad[surv_gt_only_mask].sum() not in (0, surv_gt_only_mask.sum()) else float("nan")
                )
                comb_score = np.where(s1_mask, 1.0 + r_det, pg)
                top_idx = np.argsort(-comb_score, kind="stable")[:k30]
                stage1_share_of_top30 = float(s1_mask[top_idx].mean())
                thresh_audit[f"tau={tau:.2f}"] = {
                    "stage1_flag_rate": float(s1_mask.mean()),
                    "stage1_flagged_regions": int(s1_mask.sum()),
                    "stage1_exceeds_b30": bool(s1_mask.sum() >= k30),
                    "stage1_share_of_top30": stage1_share_of_top30,
                    "stage1_fp_recall": float((s1_mask & ye_fp).sum() / max(1, int(ye_fp.sum()))),
                    "stage1_fp_precision": float((s1_mask & ye_fp).sum() / max(1, int(s1_mask.sum()))),
                    "stage2_surviving_regions": int(surv.sum()),
                    "stage2_surviving_fp_rate": float(ye_fp[surv].mean()) if surv.any() else float("nan"),
                    "stage2_surviving_bad_rate": float(ye_bad[surv].mean()) if surv.any() else float("nan"),
                    "stage2_surviving_t1l_auroc": surv_auroc,
                    "stage2_surviving_true_defect_t1l_auroc": surv_def_auroc,
                    "combined_top30": _eval_top_k(top_idx, ye_bad, ye_fp, has_gt),
                }

            # 2. Genuine Budget-Matched Two-Stage vs Single-Stage at b=30%
            n_tot = len(comb)
            budget30 = {}
            for sname, svec in score_map.items():
                top_idx = np.argsort(-svec, kind="stable")[:k30]
                budget30[sname] = _eval_top_k(top_idx, ye_bad, ye_fp, has_gt)

            for b1_pct in (10, 15, 20):
                k1 = round((b1_pct / 100.0) * n_tot)
                k2 = max(0, k30 - k1)
                det_order = np.argsort(-r_det, kind="stable")
                s1_idx = det_order[:k1]
                surv_idx = det_order[k1:]
                s2_sub_order = np.argsort(-pg[surv_idx], kind="stable")[:k2]
                s2_idx = surv_idx[s2_sub_order]
                comb_idx = np.concatenate([s1_idx, s2_idx])
                assert len(comb_idx) == k30 and len(set(comb_idx.tolist())) == k30
                budget30[f"two_stage_b{b1_pct}_b{30 - b1_pct}"] = {
                    "b1_k": int(k1),
                    "b2_k": int(k2),
                    "b1_fp_recall": float(ye_fp[s1_idx].sum() / max(1, int(ye_fp.sum()))),
                    "b2_def_err_recall": float((ye_bad & gt_mask)[s2_idx].sum() / max(1, int((ye_bad & gt_mask).sum()))),
                    **_eval_top_k(comb_idx, ye_bad, ye_fp, has_gt),
                }

            bb_out[rname] = {
                "n_defect_imgs": 414,
                "n_ok_imgs": int(n_ok),
                "ok_img_share": float(n_ok / (414 + n_ok)),
                "n_ok_imgs_with_fp": int((ok_imgs_sub["n_boxes"] > 0).sum()) if n_ok > 0 else 0,
                "n_ok_fp_boxes": int(len(ok_reg_sub)),
                "n_total_regions": int(n_tot),
                "k30": int(k30),
                "overall_fp_box_rate": float(ye_fp.mean()),
                "overall_bad_mask_rate": float(ye_bad.mean()),
                "true_defect_err_count": int((ye_bad & gt_mask).sum()),
                "true_defect_only_t1l_auroc": true_def_t1l_auroc,
                "bad_mask_detection": bad_m,
                "bad_mask_ci": bad_ci,
                "bad_mask_union_detection": bad_union_m,
                "fp_box_detection": fp_m,
                "fp_box_ci": fp_ci,
                "two_stage_threshold_audit": thresh_audit,
                "budget30_comparison": budget30,
            }

            b30 = budget30
            print(
                f"{target}/{rname}: FP={ye_fp.mean():.1%} Bad={ye_bad.mean():.1%} | "
                f"AUROC T1L={bad_m['T1L_gbdt']['auroc']:.3f} det={bad_m['det_conf']['auroc']:.3f} "
                f"conf={bad_m['conf']['auroc']:.3f} Joint={bad_m['joint_gbdt']['auroc']:.3f} | "
                f"b30 Prec[T1L={b30['T1L_gbdt']['bad_precision']:.1%}, det={b30['det_conf']['bad_precision']:.1%}, "
                f"J={b30['joint_gbdt']['bad_precision']:.1%}, 2S15={b30['two_stage_b15_b15']['bad_precision']:.1%}] "
                f"DefRec[T1L={b30['T1L_gbdt']['true_defect_err_recall']:.1%}, det={b30['det_conf']['true_defect_err_recall']:.1%}, "
                f"J={b30['joint_gbdt']['true_defect_err_recall']:.1%}, 2S15={b30['two_stage_b15_b15']['true_defect_err_recall']:.1%}]",
                flush=True,
            )
        summary["backbones"][target] = bb_out

    (out / "ok_stress_v12_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Saved ->", out / "ok_stress_v12_summary.json", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "results_v12" / "ok_stress")
    ap.add_argument("--ok-dir", type=Path, default=ROOT / "results_v11" / "ok_stress")
    ap.add_argument("--setb-dir", type=Path, default=ROOT / "results_v11" / "setting_b_v11")
    ap.add_argument("--nboot", type=int, default=10000)
    a = ap.parse_args()
    evaluate_fixed(a.out.resolve(), a.ok_dir.resolve(), a.setb_dir.resolve(), nboot=a.nboot)


if __name__ == "__main__":
    main()
