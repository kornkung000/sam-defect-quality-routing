"""Q1 upgrade experiments (v3) for the Results in Engineering submission.

Phases (run in this order; each writes CSV/JSON under test-results/v3/):
  lite   : 2labelai-Lite (no CLAHE, 1-point DT seed) on Setting A + end-to-end per-image latency of every variant
  samL   : SAM 2.1-Large backbone on Setting A (35% padding): box, box+click, multimask, 2labelai-Lite
  visa   : frozen pipeline on a deterministic stratified VisA subset (unseen dataset) + external quality-estimator check
  poolq  : detector-guided pseudo-labels on pool/test with per-region quality features; quality estimator trained on
           SEED images only (no pool GT is used for training or selection); pool GT used only for evaluation
  filter : downstream YOLO11n-seg with quality-filtered pseudo-labels (3 seeds, identical protocol to v2)

Reproducibility: split IDs are read from test-results/v2/settingB_splits.json; the seed detector is the v2 best.pt;
all random choices use fixed seeds (42 for subsets, 0/1/2 for training).
"""
from __future__ import annotations

import argparse
import contextlib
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

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import mask_prompts  # noqa: E402
from label_ai import LabelAI  # noqa: E402
from benchmark_2labelai_research import compute_mask_metrics, load_industrial_dataset, _mask_to_yolo_seg_lines  # noqa: E402
from benchmark_v2_q1 import (gt_regions, pad_box, sam_call, union_masks, _legacy_single_point_seeds,  # noqa: E402
                             write_yolo_split, train_eval_yolo, write_csv, PROFILE)
from quality_estimator_v2 import region_features, FEATURES, iou as mask_iou  # noqa: E402

V2 = REPO_ROOT / "test-results" / "v2"
V3 = REPO_ROOT / "test-results" / "v3"
V3.mkdir(parents=True, exist_ok=True)
BENCH = REPO_ROOT.parent / "industrial_benchmark"
SAM_S = REPO_ROOT / "models" / "sam2.1_s.pt"
SAM_L = REPO_ROOT / "models" / "sam2.1_l.pt"
DET = V2 / "auto_20261125_180430_work" / "runs" / "seed_detector" / "weights" / "best.pt"
V2_WORK = V2 / "auto_20261125_180430_work"


# ------------------------------------------------------------------ helpers
@contextlib.contextmanager
def lite_mode():
    """2labelai-Lite: zoom + 1-point distance-transform seed + negative ring/rejected-pixel points + rollback; no CLAHE."""
    orig_clahe = LabelAI.__dict__["_clahe_enhance"]
    orig_seed = mask_prompts.extract_shape_adaptive_seeds
    LabelAI._clahe_enhance = staticmethod(lambda image: image)
    mask_prompts.extract_shape_adaptive_seeds = _legacy_single_point_seeds
    try:
        yield
    finally:
        LabelAI._clahe_enhance = orig_clahe
        mask_prompts.extract_shape_adaptive_seeds = orig_seed


@contextlib.contextmanager
def variant(name):
    if name == "lite":
        with lite_mode():
            yield
    elif name == "no_clahe":
        orig = LabelAI.__dict__["_clahe_enhance"]
        LabelAI._clahe_enhance = staticmethod(lambda image: image)
        try:
            yield
        finally:
            LabelAI._clahe_enhance = orig
    elif name == "legacy_seed":
        orig = mask_prompts.extract_shape_adaptive_seeds
        mask_prompts.extract_shape_adaptive_seeds = _legacy_single_point_seeds
        try:
            yield
        finally:
            mask_prompts.extract_shape_adaptive_seeds = orig
    else:
        yield


def flag_of(prov, m):
    return int(bool(prov.get("suspected_background") or prov.get("hitl_queued") or cv2.countNonZero(m) == 0))


def run_sam_variant(pred, img, boxes, mode):
    """End-to-end SAM baseline on one image (encode + all boxes). Returns union mask, min conf, ms."""
    h, w = img.shape[:2]
    t0 = time.perf_counter()
    pred.reset_image()
    pred.set_image(img)
    masks, confs = [], []
    for b in boxes:
        if mode == "box":
            o = sam_call(pred, img, bboxes=[b], multimask_output=False)
            m, c = o[0] if o else (np.zeros((h, w), np.uint8), 0.0)
        elif mode == "click":
            cx, cy = (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0
            o = sam_call(pred, img, bboxes=[b], points=[[cx, cy]], labels=[1], multimask_output=False)
            m, c = o[0] if o else (np.zeros((h, w), np.uint8), 0.0)
        else:  # multimask, highest confidence
            o = sam_call(pred, img, bboxes=[b], multimask_output=True)
            m, c = max(o, key=lambda z: z[1]) if o else (np.zeros((h, w), np.uint8), 0.0)
        masks.append(m)
        confs.append(c)
    ms = (time.perf_counter() - t0) * 1000.0
    return union_masks((h, w), masks), (min(confs) if confs else 0.0), ms


def run_2l_variant(ai, img, boxes, name):
    h, w = img.shape[:2]
    masks, flags, provs = [], [], []
    t0 = time.perf_counter()
    with variant(name):
        for b in boxes:
            m, prov = ai.segment_cross_domain(img, b, profile=PROFILE)
            masks.append(m)
            flags.append(flag_of(prov, m))
            provs.append(prov)
    ms = (time.perf_counter() - t0) * 1000.0
    return union_masks((h, w), masks), int(any(flags)), ms, masks, provs


def row(sample, method, mask, gt, n_regions, ms=None, flagged="", extra=None):
    met = compute_mask_metrics(mask, gt)
    r = {"id": sample["id"], "suite": sample["suite"], "category": sample["category"], "method": method,
         "n_regions": n_regions, "iou": round(met["iou"], 5), "dice": round(met["dice"], 5), "bf1": round(met["bf1"], 5),
         "pred_empty": int(cv2.countNonZero(mask) == 0), "flagged": flagged, "ms": round(ms, 2) if ms is not None else ""}
    if extra:
        r.update(extra)
    return r


def read_gt(path):
    m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    return (m > 0).astype(np.uint8) * 255


def settingA_run(ai, samples, methods, out_csv, pad=0.35, warmup=3, tag=""):
    pred = ai._ensure_predictor()
    rows = list(csv.DictReader(open(out_csv, encoding="utf-8"))) if out_csv.exists() else []  # resume after a crash
    tags = {f"sam_{m}{tag}" if m in ("box", "click", "multimask") else f"2labelai_{m}{tag}" for m in methods}
    have = {}
    for r in rows:
        have.setdefault(r["id"], set()).add(r["method"])
    done_ids = {i for i, ms_ in have.items() if tags <= ms_}
    rows = [r for r in rows if r["id"] in done_ids]
    samples = [s for s in samples if s["id"] not in done_ids]
    if done_ids:
        print(f"[{out_csv.stem}] resuming: {len(done_ids)} images already done", flush=True)
    for _ in range(warmup):  # GPU warm-up, excluded from logs
        s = samples[0]
        img = cv2.imread(s["image_path"])
        gt = read_gt(s["mask_path"])
        b = [pad_box(x, gt.shape[1], gt.shape[0], pad, 24) for x in gt_regions(gt)]
        run_sam_variant(pred, img, b, "box")
        run_2l_variant(ai, img, b, "full")
    t_start = time.time()
    for i, s in enumerate(samples):
        img = cv2.imread(s["image_path"])
        gt = read_gt(s["mask_path"])
        h, w = gt.shape
        boxes = [pad_box(b, w, h, pad, 24 if pad >= 0.35 else 6) for b in gt_regions(gt)]
        for m in methods:
            if m in ("box", "click", "multimask"):
                with ai.lock:
                    mask, conf, ms = run_sam_variant(pred, img, boxes, m)
                rows.append(row(s, f"sam_{m}{tag}", mask, gt, len(boxes), ms, extra={"conf_min": round(conf, 4)}))
            else:
                mask, fl, ms, _, _ = run_2l_variant(ai, img, boxes, m)
                rows.append(row(s, f"2labelai_{m}{tag}", mask, gt, len(boxes), ms, fl))
        if (i + 1) % 50 == 0:
            print(f"[{out_csv.stem}] {i + 1}/{len(samples)}  {(time.time() - t_start) / 60:.1f} min", flush=True)
            write_csv(out_csv, rows)
    write_csv(out_csv, rows)
    return rows


# ------------------------------------------------------------------ phases
def phase_lite():
    ai = LabelAI(model_path=SAM_S, default_domain_mode="agnostic")
    samples = load_industrial_dataset()
    settingA_run(ai, samples, ["box", "click", "multimask", "full", "no_clahe", "legacy_seed", "lite"], V3 / "lite_settingA_pad35.csv")
    for pad in (0.10, 0.60):
        settingA_run(ai, samples, ["lite"], V3 / f"lite_settingA_pad{int(pad * 100)}.csv", pad=pad, warmup=1, tag=f"@pad{int(pad * 100)}")


def phase_samL():
    if not SAM_L.exists():
        print("[samL] sam2.1_l.pt not found; skipped", flush=True)
        return
    ai = LabelAI(model_path=SAM_L, default_domain_mode="agnostic")
    samples = load_industrial_dataset()
    settingA_run(ai, samples, ["box", "click", "multimask", "lite", "full"], V3 / "samL_settingA_pad35.csv", tag="_L")


def visa_subset(per_cat=15, seed=42):
    root = BENCH / "visa_raw"
    csvs = list(root.rglob("1cls.csv"))
    if not csvs:
        raise FileNotFoundError("VisA split_csv/1cls.csv not found under industrial_benchmark/visa_raw")
    base = csvs[0].parent.parent  # .../VisA (contains category folders and split_csv)
    rows = list(csv.DictReader(open(csvs[0], encoding="utf-8")))
    by = {}
    for r in rows:
        if r.get("label") == "anomaly" and r.get("mask"):
            by.setdefault(r["object"], []).append(r)
    rng = random.Random(seed)
    out = []
    for cat in sorted(by):
        lst = sorted(by[cat], key=lambda r: r["image"])
        pick = rng.sample(lst, min(per_cat, len(lst)))
        for r in sorted(pick, key=lambda r: r["image"]):
            out.append({"id": f"visa_{cat}_{Path(r['image']).stem}", "suite": "VisA", "category": cat,
                        "image_path": str(base / r["image"]), "mask_path": str(base / r["mask"])})
    (V3 / "visa_subset.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def phase_visa():
    samples = visa_subset()
    print(f"[visa] {len(samples)} images, {len(set(s['category'] for s in samples))} categories", flush=True)
    ai = LabelAI(model_path=SAM_S, default_domain_mode="agnostic")
    pred = ai._ensure_predictor()
    rows, qrows = [], []
    for i, s in enumerate(samples):
        img = cv2.imread(s["image_path"])
        gt = read_gt(s["mask_path"])
        if img is None or gt is None or not gt.any():
            continue
        if gt.shape != img.shape[:2]:
            gt = cv2.resize(gt, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        h, w = gt.shape
        boxes = [pad_box(b, w, h, 0.35, 24) for b in gt_regions(gt)]
        sam_cache = []
        with ai.lock:
            for mode in ("box", "click", "multimask"):
                mask, conf, ms = run_sam_variant(pred, img, boxes, mode)
                rows.append(row(s, f"sam_{mode}", mask, gt, len(boxes), ms, extra={"conf_min": round(conf, 4)}))
            pred.reset_image()
            pred.set_image(img)
            for b in boxes:
                o = sam_call(pred, img, bboxes=[b], multimask_output=False)
                mbx, cbx = o[0] if o else (np.zeros((h, w), np.uint8), 0.0)
                cx, cy = (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0
                o = sam_call(pred, img, bboxes=[b], points=[[cx, cy]], labels=[1], multimask_output=False)
                mcl, ccl = o[0] if o else (np.zeros((h, w), np.uint8), 0.0)
                mm = sam_call(pred, img, bboxes=[b], multimask_output=True)
                sam_cache.append((mbx, cbx, mcl, ccl, mm))
        for name in ("full", "lite"):
            mask, fl, ms, rmasks, provs = run_2l_variant(ai, img, boxes, name)
            rows.append(row(s, f"2labelai_{name}", mask, gt, len(boxes), ms, fl))
            if name == "full":
                for ri, (b, m, prov) in enumerate(zip(boxes, rmasks, provs)):
                    mbx, cbx, mcl, ccl, mm = sam_cache[ri]
                    f = region_features(img, b, m, mbx, mcl, mm)
                    f.update({"conf_2l": float(prov.get("quality_score", 0.0)), "layer2": int(prov.get("layer", 1) == 2),
                              "rollback": int(bool(prov.get("rollback_triggered"))), "rule_flag": flag_of(prov, m),
                              "n_rule_reasons": len(prov.get("audit_reasons") or []), "conf_box": cbx, "conf_click": ccl})
                    x1, y1, x2, y2 = b
                    g = np.zeros_like(gt); g[y1:y2, x1:x2] = gt[y1:y2, x1:x2]
                    p = np.zeros_like(m); p[y1:y2, x1:x2] = m[y1:y2, x1:x2]
                    qrows.append({"id": s["id"], "suite": "VisA", "category": s["category"], "region": ri,
                                  "region_iou": round(mask_iou(p, g), 5), **{k: round(float(v), 6) for k, v in f.items()}})
        if (i + 1) % 25 == 0:
            print(f"[visa] {i + 1}/{len(samples)}", flush=True)
            write_csv(V3 / "visa_settingA.csv", rows)
    write_csv(V3 / "visa_settingA.csv", rows)
    write_csv(V3 / "visa_quality_features.csv", qrows)


def fit_estimators(X, y):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    gb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=20,
                                        l2_regularization=1.0, random_state=0).fit(X, y)
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.5)).fit(X, y)
    return gb, lr


def phase_poolq():
    """Detector-guided pseudo-labels on pool/test with per-region features (and Lite masks for Setting B)."""
    from ultralytics import YOLO
    splits = json.loads((V2 / "settingB_splits.json").read_text(encoding="utf-8"))
    samples = {s["id"]: s for s in load_industrial_dataset()}
    det = YOLO(str(DET))
    ai = LabelAI(model_path=SAM_S, default_domain_mode="agnostic")
    pred = ai._ensure_predictor()
    cache = V3 / "pool_masks"
    cache.mkdir(exist_ok=True)
    reg_rows, img_rows = [], []
    ids = [("pool", i) for i in splits["pool"]] + [("test", i) for i in splits["test"]] + [("seed_val", i) for i in splits["seed_val"]]
    for k, (split, sid) in enumerate(ids):
        s = samples[sid]
        img = cv2.imread(s["image_path"])
        gt = read_gt(s["mask_path"])
        h, w = gt.shape
        r = det.predict(img, conf=0.25, imgsz=512, max_det=10, verbose=False, save=False)[0]
        boxes, ymask = [], np.zeros((h, w), np.uint8)
        if r.boxes is not None and len(r.boxes):
            for b in r.boxes.xyxy.cpu().numpy():
                boxes.append(pad_box([int(b[0]), int(b[1]), int(np.ceil(b[2])), int(np.ceil(b[3]))], w, h, 0.15, 8))
            if r.masks is not None:
                for mm in r.masks.data.cpu().numpy():
                    ymask = np.maximum(ymask, cv2.resize((mm > 0.5).astype(np.uint8) * 255, (w, h), interpolation=cv2.INTER_NEAREST))
        sam_cache = []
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
                sam_cache.append((mbx, cbx, mcl, ccl, mm))
        full_u, _, _, rmasks, provs = run_2l_variant(ai, img, boxes, "full")
        lite_u, _, _, _, _ = run_2l_variant(ai, img, boxes, "lite")
        for ri, (b, m, prov) in enumerate(zip(boxes, rmasks, provs)):
            mbx, cbx, mcl, ccl, mm = sam_cache[ri]
            f = region_features(img, b, m, mbx, mcl, mm)
            f.update({"conf_2l": float(prov.get("quality_score", 0.0)), "layer2": int(prov.get("layer", 1) == 2),
                      "rollback": int(bool(prov.get("rollback_triggered"))), "rule_flag": flag_of(prov, m),
                      "n_rule_reasons": len(prov.get("audit_reasons") or []), "conf_box": cbx, "conf_click": ccl})
            x1, y1, x2, y2 = b
            g = np.zeros_like(gt); g[y1:y2, x1:x2] = gt[y1:y2, x1:x2]
            p = np.zeros_like(m); p[y1:y2, x1:x2] = m[y1:y2, x1:x2]
            reg_rows.append({"id": sid, "split": split, "suite": s["suite"], "category": s["category"], "region": ri,
                             "region_iou": round(mask_iou(p, g), 5), **{kk: round(float(v), 6) for kk, v in f.items()}})
        for name, m in (("2labelai", full_u), ("lite", lite_u), ("yolo", ymask)):
            cv2.imwrite(str(cache / f"{sid}__{name}.png"), m)
            met = compute_mask_metrics(m, gt)
            img_rows.append({"id": sid, "split": split, "suite": s["suite"], "category": s["category"], "method": name,
                             "n_boxes": len(boxes), "iou": round(met["iou"], 5), "dice": round(met["dice"], 5),
                             "pred_empty": int(cv2.countNonZero(m) == 0)})
        if (k + 1) % 50 == 0:
            print(f"[poolq] {k + 1}/{len(ids)}", flush=True)
    write_csv(V3 / "poolq_region_features.csv", reg_rows)
    write_csv(V3 / "poolq_image_masks.csv", img_rows)
    score_pool()


def score_pool():
    """Train the quality estimator on SEED images only and score pool/test regions; image score = max region P(bad)."""
    from sklearn.metrics import roc_auc_score
    splits = json.loads((V2 / "settingB_splits.json").read_text(encoding="utf-8"))
    seed_ids = set(splits["seed_train"]) | set(splits["seed_val"])
    qa = list(csv.DictReader(open(V2 / "quality_features.csv", encoding="utf-8")))  # Setting A regions (GT boxes)
    rb = list(csv.DictReader(open(V3 / "poolq_region_features.csv", encoding="utf-8")))  # detector-box regions
    train = [r for r in qa if r["id"] in seed_ids] + [r for r in rb if r["split"] == "seed_val"]
    X = np.array([[float(r[k]) for k in FEATURES] for r in train])
    y = np.array([float(r["region_iou"]) < 0.5 for r in train], int)
    gb, lr = fit_estimators(X, y)
    ev = [r for r in rb if r["split"] in ("pool", "test")]
    Xe = np.array([[float(r[k]) for k in FEATURES] for r in ev])
    ye = np.array([float(r["region_iou"]) < 0.5 for r in ev], int)
    p_gb, p_lr = gb.predict_proba(Xe)[:, 1], lr.predict_proba(Xe)[:, 1]
    p_ens = (p_gb + p_lr) / 2.0
    summ = {"n_train_regions": len(train), "train_bad_rate": float(y.mean()), "n_eval_regions": len(ev), "eval_bad_rate": float(ye.mean()),
            "auroc_gbdt": float(roc_auc_score(ye, p_gb)), "auroc_logreg": float(roc_auc_score(ye, p_lr)), "auroc_ensemble": float(roc_auc_score(ye, p_ens)),
            "auroc_sam_conf": float(roc_auc_score(ye, -Xe[:, FEATURES.index("conf_box")])),
            "auroc_2l_conf": float(roc_auc_score(ye, -Xe[:, FEATURES.index("conf_2l")])),
            "auroc_rule": float(roc_auc_score(ye, Xe[:, FEATURES.index("rule_flag")] - 1e-6 * Xe[:, FEATURES.index("conf_2l")])),
            "note": "estimator trained on seed_train+seed_val only; pool/test GT used only for this evaluation"}
    img_score = {}
    for r, p in zip(ev, p_ens):
        img_score[r["id"]] = max(img_score.get(r["id"], 0.0), float(p))
    (V3 / "poolq_estimator_summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    (V3 / "pool_image_risk.json").write_text(json.dumps(img_score, indent=1), encoding="utf-8")
    print(json.dumps(summ, indent=1), flush=True)


def phase_filter(epochs=30, seeds=(0, 1, 2), imgsz=512):
    splits = json.loads((V2 / "settingB_splits.json").read_text(encoding="utf-8"))
    samples = {s["id"]: s for s in load_industrial_dataset()}
    gts = {sid: read_gt(samples[sid]["mask_path"]) for sid in samples}
    risk = json.loads((V3 / "pool_image_risk.json").read_text(encoding="utf-8"))
    imgq = {(r["id"], r["method"]): r for r in csv.DictReader(open(V3 / "poolq_image_masks.csv", encoding="utf-8"))}
    cache = V3 / "pool_masks"
    load = lambda sid, name: cv2.imread(str(cache / f"{sid}__{name}.png"), cv2.IMREAD_GRAYSCALE)
    seed_train = [samples[i] for i in splits["seed_train"]]
    seed_val = [samples[i] for i in splits["seed_val"]]
    pool = [samples[i] for i in splits["pool"]]
    nonempty = [s for s in pool if imgq[(s["id"], "2labelai")]["pred_empty"] == "0"]
    ranked = sorted(nonempty, key=lambda s: (risk.get(s["id"], 1.0), s["id"]))  # lowest predicted risk first
    oracle = sorted(nonempty, key=lambda s: (-float(imgq[(s["id"], "2labelai")]["iou"]), s["id"]))
    rng = random.Random(42)
    rand50 = rng.sample(nonempty, round(0.5 * len(nonempty)))
    top = lambda lst, frac: lst[:round(frac * len(lst))]
    arms = {
        "f_nonempty_2l": [(s, "2labelai") for s in nonempty],
        "f_top70_2l": [(s, "2labelai") for s in top(ranked, 0.70)],
        "f_top50_2l": [(s, "2labelai") for s in top(ranked, 0.50)],
        "f_top30_2l": [(s, "2labelai") for s in top(ranked, 0.30)],
        "f_rand50_2l": [(s, "2labelai") for s in rand50],
        "f_oracle50_2l": [(s, "2labelai") for s in top(oracle, 0.50)],
        "f_nonempty_yolo": [(s, "yolo") for s in nonempty],
        "f_hybrid50": [(s, "2labelai") for s in top(ranked, 0.50)] + [(s, "yolo") for s in ranked[round(0.5 * len(ranked)):]],
    }
    meta = {a: {"n_pool": len(v), "pool_ids": [s["id"] for s, _ in v],
                "mean_true_iou": float(np.mean([float(imgq[(s["id"], src)]["iou"]) for s, src in v])) if v else None}
            for a, v in arms.items()}
    meta["_info"] = {"n_pool": len(pool), "n_nonempty": len(nonempty), "risk": "max region P(bad), ensemble GBDT+LR trained on seed only"}
    (V3 / "filter_arms.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print({a: (m["n_pool"], round(m["mean_true_iou"], 3)) for a, m in meta.items() if a != "_info"}, flush=True)

    work = V3 / "filter_work"
    work.mkdir(exist_ok=True)
    test_yaml = V2_WORK / "test.yaml"
    out_csv = V3 / "filter_downstream.csv"
    results = list(csv.DictReader(open(out_csv, encoding="utf-8"))) if out_csv.exists() else []
    done = {(r["arm"], int(r["seed"])) for r in results}
    for arm, items in arms.items():
        root = work / f"arm_{arm}"
        mb = dict(gts)
        for s, src in items:
            mb[s["id"]] = load(s["id"], src)
        train_items = list(seed_train) + [s for s, _ in items]
        if root.exists():
            shutil.rmtree(root)
        write_yolo_split(root, "train", train_items, mb)
        write_yolo_split(root, "val", seed_val, gts)
        for sd in seeds:
            if (arm, sd) in done:
                continue
            met, _ = train_eval_yolo(root, train_items, seed_val, test_yaml, f"{arm}_s{sd}", sd, epochs, imgsz, work)
            met.update({"arm": arm, "seed": sd, "n_train": len(train_items), "n_pool": len(items)})
            results.append(met)
            print(f"[filter] {arm} seed{sd}: {met}", flush=True)
            write_csv(out_csv, results)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", nargs="+", default=["lite", "samL", "visa", "poolq", "filter"])
    a = ap.parse_args()
    import torch
    print(f"torch {torch.__version__} cuda={torch.cuda.is_available()}", flush=True)
    for ph in a.phase:
        t0 = time.time()
        {"lite": phase_lite, "samL": phase_samL, "visa": phase_visa, "poolq": phase_poolq, "score": score_pool, "filter": phase_filter}[ph]()
        print(f"=== phase {ph} done in {(time.time() - t0) / 60:.1f} min", flush=True)
