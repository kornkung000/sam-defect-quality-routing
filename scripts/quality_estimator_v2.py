"""Learned mask-quality estimator for 2labelai review routing (Q1 revision, contribution C3).

Step 1 (features): for every GT defect region (coarse box, pad 0.35) run 2labelai and SAM prompt variants,
         extract training-free quality features of the 2labelai mask and its region IoU vs human GT.
Step 2 (evaluate): leave-one-category-out (20 folds) classifiers predicting "bad mask" (IoU < 0.5);
         compare with SAM confidence, the 5-rule audit, prompt-agreement heuristic and random routing
         via AUROC / AUPRC / Spearman and escape rate at fixed human-review budgets.

Usage: python scripts/quality_estimator_v2.py --step features|evaluate|all
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

os.environ["YOLO_AUTOINSTALL"] = "false"
import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

OUT_DIR = REPO_ROOT / "test-results" / "v2"
FEAT_CSV = OUT_DIR / "quality_features.csv"
SUMMARY_JSON = OUT_DIR / "quality_estimator_summary.json"
BAD_IOU = 0.5
BUDGETS = (0.10, 0.20, 0.30, 0.40, 0.50)
FEATURES = [
    "conf_2l", "layer2", "rollback", "rule_flag", "n_rule_reasons",
    "fill_box", "inside_frac", "area_img_frac", "n_cc", "solidity",
    "agree_box", "agree_click", "agree_box_click", "mm_stability", "mm_conf_spread", "conf_box", "conf_click",
    "sal_in", "sal_out", "sal_enrich", "sal_f1", "lab_contrast", "edge_ratio",
]


def iou(a, b):
    a, b = a > 0, b > 0
    u = int((a | b).sum())
    return float((a & b).sum() / u) if u else 0.0


def region_features(img, box, m, sam_box, sam_click, mm_list):
    h, w = m.shape
    x1, y1, x2, y2 = box
    bm = np.zeros((h, w), bool)
    bm[y1:y2, x1:x2] = True
    mb = m > 0
    area = int(mb.sum())
    f = {}
    f["fill_box"] = float((mb & bm).sum() / max(1, bm.sum()))
    f["inside_frac"] = float((mb & bm).sum() / max(1, area))
    f["area_img_frac"] = area / float(h * w)
    n_cc, cc, stats, _ = cv2.connectedComponentsWithStats(mb.astype(np.uint8))
    f["n_cc"] = max(0, n_cc - 1)
    if n_cc > 1:
        big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        cnts, _ = cv2.findContours((cc == big).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        hull = cv2.convexHull(max(cnts, key=cv2.contourArea))
        f["solidity"] = float(stats[big, cv2.CC_STAT_AREA] / max(1.0, cv2.contourArea(hull)))
    else:
        f["solidity"] = 0.0
    f["agree_box"] = iou(m, sam_box)
    f["agree_click"] = iou(m, sam_click)
    f["agree_box_click"] = iou(sam_box, sam_click)
    if len(mm_list) >= 2:
        pair = [iou(mm_list[i][0], mm_list[j][0]) for i in range(len(mm_list)) for j in range(i + 1, len(mm_list))]
        confs = [c for _, c in mm_list]
        f["mm_stability"] = float(np.mean(pair))
        f["mm_conf_spread"] = float(max(confs) - min(confs))
    else:
        f["mm_stability"], f["mm_conf_spread"] = 0.0, 0.0

    from mask_prompts import compute_saliency_map, _saliency_otsu_threshold
    score, roi, ring = compute_saliency_map(img, box, denoise=True)
    m_roi = mb & roi
    out_roi = roi & ~mb
    f["sal_in"] = float(score[m_roi].mean()) if m_roi.any() else 0.0
    f["sal_out"] = float(score[out_roi].mean()) if out_roi.any() else 0.0
    f["sal_enrich"] = (f["sal_in"] + 1.0) / (f["sal_out"] + 1.0)
    s_roi = score[roi]
    if s_roi.size and float(s_roi.max()) > 0:
        sup = (score >= _saliency_otsu_threshold(s_roi, 14.0)) & roi
        f["sal_f1"] = 2.0 * float((m_roi & sup).sum()) / max(1.0, float(m_roi.sum() + sup.sum()))
    else:
        f["sal_f1"] = 0.0

    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    band = cv2.dilate(mb.astype(np.uint8), np.ones((19, 19), np.uint8)) > 0
    band &= ~mb
    if mb.any() and band.any():
        f["lab_contrast"] = float(np.linalg.norm(lab[mb].mean(0) - lab[band].mean(0)))
    else:
        f["lab_contrast"] = 0.0
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gmag = cv2.magnitude(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1))
    edge = cv2.morphologyEx(mb.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    f["edge_ratio"] = float(gmag[edge].mean() / max(1e-3, gmag[bm].mean())) if edge.any() else 0.0
    return f


def step_features():
    from label_ai import LabelAI
    from benchmark_2labelai_research import load_industrial_dataset
    from benchmark_v2_q1 import gt_regions, pad_box, sam_call

    ai = LabelAI(model_path=REPO_ROOT / "models" / "sam2.1_s.pt", default_domain_mode="agnostic")
    pred = ai._ensure_predictor()
    samples = load_industrial_dataset()
    rows = []
    t0 = time.time()
    for idx, s in enumerate(samples):
        img = cv2.imread(s["image_path"])
        gt = (cv2.imread(s["mask_path"], cv2.IMREAD_GRAYSCALE) > 0).astype(np.uint8) * 255
        h, w = gt.shape
        boxes = [pad_box(b, w, h, 0.35, 24) for b in gt_regions(gt)]
        sam_out = []
        with ai.lock:
            pred.reset_image()
            pred.set_image(img)
            for b in boxes:
                o = sam_call(pred, img, bboxes=[b], multimask_output=False)
                mbx, cbx = o[0] if o else (np.zeros((h, w), np.uint8), 0.0)
                cx, cy = (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0
                o = sam_call(pred, img, bboxes=[b], points=[[cx, cy]], labels=[1], multimask_output=False)
                mcl, ccl = o[0] if o else (np.zeros((h, w), np.uint8), 0.0)
                mm = sam_call(pred, img, bboxes=[b], multimask_output=True)
                sam_out.append((mbx, cbx, mcl, ccl, mm))
        for ri, b in enumerate(boxes):
            m, prov = ai.segment_cross_domain(img, b, profile="micro_defect")
            mbx, cbx, mcl, ccl, mm = sam_out[ri]
            f = region_features(img, b, m, mbx, mcl, mm)
            x1, y1, x2, y2 = b
            g_reg = np.zeros_like(gt)
            g_reg[y1:y2, x1:x2] = gt[y1:y2, x1:x2]
            p_reg = np.zeros_like(m)
            p_reg[y1:y2, x1:x2] = m[y1:y2, x1:x2]
            f.update({
                "conf_2l": float(prov.get("quality_score", 0.0)),
                "layer2": int(prov.get("layer", 1) == 2),
                "rollback": int(bool(prov.get("rollback_triggered"))),
                "rule_flag": int(bool(prov.get("suspected_background") or prov.get("hitl_queued") or not m.any())),
                "n_rule_reasons": len(prov.get("audit_reasons") or []),
                "conf_box": cbx, "conf_click": ccl,
            })
            rows.append({"id": s["id"], "suite": s["suite"], "category": s["category"], "region": ri,
                         "region_iou": round(iou(p_reg, g_reg), 5),
                         **{k: round(float(v), 6) for k, v in f.items()}})
        if (idx + 1) % 50 == 0:
            print(f"[Q] {idx + 1}/{len(samples)}  {(time.time() - t0) / 60:.1f} min", flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(FEAT_CSV, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=keys)
        wr.writeheader()
        wr.writerows(rows)
    print(f"[Q] saved {len(rows)} regions -> {FEAT_CSV}", flush=True)


def _routing_metrics(score_bad, iou_vals, budgets=BUDGETS, rng=None):
    """Send the top-`budget` fraction (highest score_bad) to human review; report escape among accepted."""
    n = len(iou_vals)
    order = np.argsort(-score_bad, kind="stable") if rng is None else rng.permutation(n)
    out = {}
    bad = iou_vals < BAD_IOU
    for b in budgets:
        k = int(round(b * n))
        acc = order[k:]
        out[f"{int(b * 100)}"] = {
            "escape_rate": float(bad[acc].mean()) if len(acc) else 0.0,
            "bad_caught_pct": float(bad[order[:k]].sum() / max(1, bad.sum())),
            "accepted_mean_iou": float(iou_vals[acc].mean()) if len(acc) else 0.0,
        }
    return out


def step_evaluate():
    from scipy.stats import spearmanr
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    rows = list(csv.DictReader(open(FEAT_CSV, encoding="utf-8")))
    X = np.array([[float(r[k]) for k in FEATURES] for r in rows])
    y_iou = np.array([float(r["region_iou"]) for r in rows])
    y_bad = (y_iou < BAD_IOU).astype(int)
    groups = np.array([f"{r['suite']}:{r['category']}" for r in rows])
    cats = sorted(set(groups))

    preds = {"learned_gbdt": np.zeros(len(rows)), "learned_logreg": np.zeros(len(rows))}
    for c in cats:
        te = groups == c
        tr = ~te
        if len(set(y_bad[tr])) < 2:
            continue
        gb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                            min_samples_leaf=20, l2_regularization=1.0, random_state=0)
        gb.fit(X[tr], y_bad[tr])
        preds["learned_gbdt"][te] = gb.predict_proba(X[te])[:, 1]
        lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.5))
        lr.fit(X[tr], y_bad[tr])
        preds["learned_logreg"][te] = lr.predict_proba(X[te])[:, 1]

    fi = {k: i for i, k in enumerate(FEATURES)}
    scorers = {
        **preds,
        "sam_conf (1-conf_box)": 1.0 - X[:, fi["conf_box"]],
        "2labelai_conf (1-conf)": 1.0 - X[:, fi["conf_2l"]],
        "rule_audit (binary)": X[:, fi["rule_flag"]] + 1e-6 * (1.0 - X[:, fi["conf_2l"]]),
        "prompt_agreement (1-IoU 2l vs click)": 1.0 - X[:, fi["agree_click"]],
    }
    rng = np.random.default_rng(0)
    summary = {"n_regions": len(rows), "n_images": len(set(r["id"] for r in rows)), "bad_iou_threshold": BAD_IOU,
               "bad_rate": float(y_bad.mean()), "cv": "leave-one-category-out (20 folds)", "features": FEATURES,
               "rule_audit_review_rate": float(X[:, fi["rule_flag"]].mean()), "scorers": {}}
    for name, sc in scorers.items():
        summary["scorers"][name] = {
            "auroc": float(roc_auc_score(y_bad, sc)),
            "auprc": float(average_precision_score(y_bad, sc)),
            "spearman_vs_iou": float(spearmanr(-sc, y_iou).statistic),
            "routing": _routing_metrics(sc, y_iou),
        }
    rand = [_routing_metrics(np.zeros(len(rows)), y_iou, rng=rng) for _ in range(200)]
    summary["scorers"]["random"] = {"auroc": 0.5, "auprc": float(y_bad.mean()), "routing": {
        b: {k: float(np.mean([r[b][k] for r in rand])) for k in rand[0][b]} for b in rand[0]}}

    # cluster bootstrap (by category) for AUROC difference: learned_gbdt - rule_audit and - sam_conf
    def boot_diff(a, b, reps=5000):
        diffs = []
        idx_by = {c: np.where(groups == c)[0] for c in cats}
        for _ in range(reps):
            pick = rng.choice(cats, size=len(cats), replace=True)
            ii = np.concatenate([idx_by[c] for c in pick])
            if len(set(y_bad[ii])) < 2:
                continue
            diffs.append(roc_auc_score(y_bad[ii], scorers[a][ii]) - roc_auc_score(y_bad[ii], scorers[b][ii]))
        diffs = np.array(diffs)
        return {"mean": float(diffs.mean()), "ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
                "p_two_sided": float(min(1.0, 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())))}
    summary["auroc_differences"] = {
        "learned_gbdt - rule_audit": boot_diff("learned_gbdt", "rule_audit (binary)"),
        "learned_gbdt - sam_conf": boot_diff("learned_gbdt", "sam_conf (1-conf_box)"),
        "learned_gbdt - prompt_agreement": boot_diff("learned_gbdt", "prompt_agreement (1-IoU 2l vs click)"),
    }
    # single-feature AUROC (feature importance proxy, sign-agnostic)
    summary["single_feature_auroc"] = {k: float(max(roc_auc_score(y_bad, X[:, i]), 1 - roc_auc_score(y_bad, X[:, i])))
                                       for k, i in fi.items() if len(set(X[:, i])) > 1}
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for name, v in summary["scorers"].items():
        r20, r30 = v["routing"]["20"], v["routing"]["30"]
        print(f"{name:40s} AUROC={v['auroc']:.3f} AUPRC={v['auprc']:.3f}  esc@20%={r20['escape_rate']:.3f} esc@30%={r30['escape_rate']:.3f} caught@30%={r30['bad_caught_pct']:.3f}")
    print(json.dumps(summary["auroc_differences"], indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", choices=["features", "evaluate", "all"], default="all")
    a = ap.parse_args()
    if a.step in ("features", "all"):
        step_features()
    if a.step in ("evaluate", "all"):
        step_evaluate()
