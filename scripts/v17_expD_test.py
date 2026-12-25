"""V17 Experiment D, step 2: one-shot test of the LOCKED routers on MPDD and MVTec AD 2 (test_public).

Phases (run in this order, from bananafinisforjernal/):
  --selftest   re-computes masks and features for the first 6 main-benchmark images with THIS script's code and
               compares them with results_v10/tiers/tiers_main.csv (must match to 1e-6). No new data is touched.
  --list       finds the defective test images and masks of the new datasets and writes the sample lists with counts
               (no model is run, no feature is computed). Check the counts before --run.
  --run        verifies the SHA-256 hashes in results_v17/D_lock/LOCK.json, runs SAM 2.1-S and HQ-SAM with the four box
               conditions, applies the locked routers, evaluates and writes RUN_DONE. Refuses to run a second time.
  --evaluate   recomputes the evaluation from the saved region tables (same locked models; no new inference).

Expected folders (override with --mpdd / --ad2):
  ../industrial_benchmark/MPDD/<category>/test/<defect>/*.png  with  <category>/ground_truth/<defect>/<stem>_mask.png
  ../industrial_benchmark/mvtec_ad_2/<object>/test_public/bad/*.png  with  test_public/ground_truth/bad/<stem>_mask.png
Rules: results_v17/D_lock/LOCK.json ("rules"). Outputs: results_v17/D/.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import analyze_v10 as av10  # noqa: E402

LOCK = ROOT / "results_v17" / "D_lock"
OUT = ROOT / "results_v17" / "D"
BENCH = ROOT.parent / "industrial_benchmark"
SEED = 2026
IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
NBOOT = 10000


# ----------------------------------------------------------------------------- data
def _find_mask(img: Path, roots: list[Path]):
    for r in roots:
        for ext in IMG_EXT:
            for name in (f"{img.stem}_mask{ext}", f"{img.stem}{ext}"):
                p = r / name
                if p.is_file():
                    return p
    return None


def _single_child(root: Path) -> Path:
    kids = [p for p in root.iterdir() if p.is_dir()] if root.is_dir() else []
    return kids[0] if len(kids) == 1 and not any((root / k.name / "test").is_dir() or (root / k.name / "test_public").is_dir() for k in kids) else root


def list_dataset(root: Path, suite: str, test_name: str, prefix: str) -> tuple[list[dict], dict]:
    root = _single_child(root)
    samples, missing, empty = [], [], 0
    for cat in sorted(p for p in root.iterdir() if p.is_dir()):
        tdir = cat / test_name
        if not tdir.is_dir():
            continue
        for ddir in sorted(p for p in tdir.iterdir() if p.is_dir() and p.name not in ("good", "ground_truth")):
            for img in sorted(p for p in ddir.iterdir() if p.suffix.lower() in IMG_EXT):
                m = _find_mask(img, [tdir / "ground_truth" / ddir.name, cat / "ground_truth" / ddir.name])
                if m is None:
                    missing.append(str(img))
                    continue
                g = cv2.imread(str(m), cv2.IMREAD_GRAYSCALE)
                if g is None or not (g > 0).any():
                    empty += 1
                    continue
                samples.append({"id": f"{prefix}_{cat.name}_{ddir.name}_{img.stem}", "suite": suite, "category": cat.name,
                                "defect": ddir.name, "image_path": str(img), "mask_path": str(m)})
    info = {"root": str(root), "n_images": len(samples), "n_missing_mask": len(missing), "n_empty_mask": empty,
            "missing_examples": missing[:5], "per_category": pd.Series([s["category"] for s in samples]).value_counts().sort_index().to_dict()}
    return samples, info


# ----------------------------------------------------------------------------- masks and features (same code as tiers)
class Seg:
    def __init__(self):
        import stage1_benchmark_v6 as s1
        import v7_quality_tiers as vt
        from label_ai import LabelAI
        self.s1, self.vt = s1, vt
        self.ai = LabelAI(model_path=s1.SAM_CKPT, default_domain_mode="agnostic", color_distance="opencv8")
        self.sam = vt.patch_sam2(self.ai._ensure_predictor())
        self.hq = s1.load_hq_model()

    def image_rows(self, s: dict) -> list[dict]:
        from benchmark_v2_q1 import gt_regions
        from v10_setting_b_hitl import t1light_features
        s1, vt = self.s1, self.vt
        img = cv2.imread(s["image_path"])
        gt = s1._read_mask(Path(s["mask_path"]))
        if img.shape[:2] != gt.shape:
            gt = cv2.resize(gt, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        h, w = gt.shape
        regions = gt_regions(gt)
        rows = []
        with self.ai.lock:
            self.sam.reset_image()
            self.sam.set_image(img)
            self.hq.reset_image()
            self.hq.set_image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            for cond in s1.CONDITIONS:
                boxes, meta = s1.make_boxes(gt, cond, f"{SEED}:{s['id']}:{cond}")
                for ri, box in enumerate(boxes):
                    gx1, gy1, gx2, gy2 = regions[ri]
                    r_gt = np.zeros_like(gt)
                    r_gt[gy1:gy2, gx1:gx2] = gt[gy1:gy2, gx1:gx2]
                    row = {"id": s["id"], "suite": s["suite"], "category": s["category"], "defect": s.get("defect", ""),
                           "condition": cond, "region": ri, "box": json.dumps([int(v) for v in box]),
                           "box_gt_coverage": meta[ri]["box_gt_coverage"], "gt_area_frac": float((r_gt > 0).sum()) / (h * w)}
                    for t, one in (("sam", lambda b: vt.sam2_one(self.sam, (h, w), b)), ("hq", lambda b: vt.hq_one(self.hq, (h, w), b))):
                        m, c, st = one(box)
                        for k, v in t1light_features(box, m, c, st).items():
                            row[f"{t}_{k}"] = v
                        row[f"{t}_iou_full"] = vt.iou(m, r_gt)
                    rows.append(row)
        return rows


def selftest(n_images: int = 6) -> dict:
    import stage1_benchmark_v6 as s1
    samples = s1.load_samples({"MVTec_AD", "VisA", "Magnetic_Tile"})[0][:n_images]
    ref = pd.read_csv(ROOT / "results_v10/tiers/tiers_main.csv").drop_duplicates(["id", "condition", "region"], keep="last")
    seg = Seg()
    new = pd.DataFrame([r for s in samples for r in seg.image_rows(s)])
    cols = [f"{t}_{c}" for t in ("sam", "hq") for c in ("fill_box", "inside_frac", "area_img_frac", "n_cc", "solidity", "conf", "stability", "iou_full")]
    j = new.merge(ref, on=["id", "condition", "region"], suffixes=("_new", "_ref"), validate="one_to_one")
    diffs = {}
    for c in cols:
        a, b = j[f"{c}_new"].to_numpy(float), j[f"{c}_ref"].to_numpy(float)
        both_nan = np.isnan(a) & np.isnan(b)
        diffs[c] = float(np.nanmax(np.where(both_nan, 0.0, np.abs(a - b)))) if len(a) else None
        if (np.isnan(a) ^ np.isnan(b)).any():
            diffs[c] = float("inf")
    res = {"n_images": n_images, "n_rows": int(len(j)), "n_rows_expected": int(ref.id.isin(new.id).sum()),
           "max_abs_diff": diffs, "pass": bool(len(j) == ref.id.isin(new.id).sum() and all(v is not None and v < 1e-6 for v in diffs.values()))}
    return res


# ----------------------------------------------------------------------------- locked models
def load_locked() -> dict:
    lock = json.loads((LOCK / "LOCK.json").read_text(encoding="utf-8"))
    models = {}
    for name, h in lock["files_sha256"].items():
        p = LOCK / name
        got = hashlib.sha256(p.read_bytes()).hexdigest()
        if got != h:
            raise SystemExit(f"STOP: {name} hash {got} differs from LOCK.json {h}")
        with open(p, "rb") as fh:
            models[name[:-4]] = pickle.load(fh)
    # fingerprints: the loaded models must reproduce the stored predictions
    d = pd.read_csv(ROOT / lock["training_data"]["file"]).drop_duplicates(["id", "condition", "region"], keep="last").reset_index(drop=True)
    for key, m in models.items():
        X = d[[f"{m['seg_model']}_{c}" for c in m["features"]]].to_numpy(float)[:200]
        X = np.where(np.isfinite(X), X, m["train_median"])
        fp = hashlib.sha256(np.round(m["model"].predict_proba(X)[:, 1], 10).tobytes()).hexdigest()
        if fp != lock["prediction_fingerprints"][f"{key}.pkl"]["sha256_of_rounded_probs"]:
            raise SystemExit(f"STOP: {key} does not reproduce its locked predictions (software version change?)")
    return {"lock": lock, "models": models}


def apply_locked(L: dict, f: pd.DataFrame, t: str) -> dict:
    out = {}
    for fs in ("T1L", "T1L_noArea"):
        m = L["models"][f"{t}_{fs}"]
        X = f[[f"{t}_{c}" for c in m["features"]]].to_numpy(float)
        X = np.where(np.isfinite(X), X, m["train_median"])
        out[fs] = m["model"].predict_proba(X)[:, 1]
    return out


# ----------------------------------------------------------------------------- evaluation
def ece(y, p, bins=10):
    p, y = np.clip(np.asarray(p, float), 0, 1), np.asarray(y, float)
    b = np.clip(np.digitize(p, np.linspace(0, 1, bins + 1)[1:-1]), 0, bins - 1)
    return float(sum(abs(y[b == k].mean() - p[b == k].mean()) * (b == k).mean() for k in range(bins) if (b == k).any()))


def metrics(y, s, prob):
    y, s = av10._fin(y, s)
    d = {"n": int(len(y)), "error_rate": float(np.mean(y)), "auroc": av10.auroc(y, s),
         "auprc": float(average_precision_score(y, s)) if 0 < np.mean(y) < 1 else None, "escape@30": av10.escape(y, s, 0.3)}
    if prob:
        d["ece10"], d["brier"] = ece(y, s), float(np.mean((s - y) ** 2))
    return d


def platt(p_fit, y_fit, p_apply):
    lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))  # noqa: E731
    lr = LogisticRegression(C=1.0, solver="lbfgs").fit(lg(p_fit).reshape(-1, 1), y_fit)
    return lr.predict_proba(lg(p_apply).reshape(-1, 1))[:, 1]


def recalibration(y, p) -> dict:
    out = {}
    N = len(y)
    for n in (10, 20, 50):
        raw_e, cal_e, raw_b, cal_b, single = [], [], [], [], 0
        for sd in range(200):
            idx = np.random.default_rng(sd).choice(N, n, replace=False)
            rest = np.setdiff1d(np.arange(N), idx)
            if len(np.unique(y[idx])) < 2:
                single += 1
                pc = p[rest]
            else:
                pc = platt(p[idx], y[idx], p[rest])
            raw_e.append(ece(y[rest], p[rest]))
            cal_e.append(ece(y[rest], pc))
            raw_b.append(float(np.mean((p[rest] - y[rest]) ** 2)))
            cal_b.append(float(np.mean((pc - y[rest]) ** 2)))
        q = lambda v: {"mean": float(np.mean(v)), "p2.5": float(np.percentile(v, 2.5)), "p97.5": float(np.percentile(v, 97.5))}  # noqa: E731
        out[str(n)] = {"ece_raw": q(raw_e), "ece_platt": q(cal_e), "brier_raw": q(raw_b), "brier_platt": q(cal_b),
                       "ece_platt_minus_raw": q(np.array(cal_e) - np.array(raw_e)), "single_class_draws": single}
    return out


def evaluate(L: dict, regions: dict) -> dict:
    res = {}
    for ds, f in regions.items():
        f = f.reset_index(drop=True)
        for t in ("sam", "hq"):
            y = (f[f"{t}_iou_full"] < 0.5).to_numpy().astype(int)
            p = apply_locked(L, f, t)
            stab = f[f"{t}_stability"].to_numpy(float)
            sc = {"T1L": (p["T1L"], True), "T1L_noArea": (p["T1L_noArea"], True), "native": (-f[f"{t}_conf"].to_numpy(float), False),
                  "stability": (-np.nan_to_num(stab, nan=0.0), False), "stability_dropNaN": (-stab, False)}
            g = f.id.to_numpy()
            cell = {"n_regions": int(len(f)), "n_images": int(f.id.nunique()), "error_rate": float(y.mean()),
                    "n_stability_nan": int(np.isnan(stab).sum()), "signals": {k: metrics(y, s, pr) for k, (s, pr) in sc.items()}}
            fn = lambda idx: {f"{a}-{b}": av10.auroc(y[idx], sc[a][0][idx]) - av10.auroc(y[idx], sc[b][0][idx])  # noqa: E731
                              for a in ("T1L_noArea", "T1L") for b in ("native", "stability")}
            ci = av10.cluster_boot(g, fn, nboot=NBOOT, seed=2026)
            cell["differences"] = {k: {"point": cell["signals"][k.split("-")[0]]["auroc"] - cell["signals"][k.split("-")[1]]["auroc"],
                                       "ci95": v, "cluster": "image", "n_clusters": int(len(np.unique(g)))} for k, v in ci.items()}
            cell["H-D1_supported"] = bool(all(cell["differences"][f"T1L_noArea-{b}"]["ci95"][0] > 0 for b in ("native", "stability")))
            cell["H-D2_supported"] = bool(all(cell["differences"][f"T1L-{b}"]["ci95"][0] > 0 for b in ("native", "stability")))
            cell["per_condition_auroc"] = {c: {k: av10.auroc(y[f.condition == c], s[(f.condition == c).to_numpy()]) for k, (s, _) in sc.items()}
                                           for c in sorted(f.condition.unique())}
            cell["recalibration"] = {fs: recalibration(y, p[fs]) for fs in ("T1L", "T1L_noArea")}
            res[f"{ds}/{t}"] = cell
            print(f"[{ds}/{t}] n={len(f)} err={y.mean():.3f} AUROC T1L {cell['signals']['T1L']['auroc']:.3f} noArea "
                  f"{cell['signals']['T1L_noArea']['auroc']:.3f} native {cell['signals']['native']['auroc']:.3f} "
                  f"stab {cell['signals']['stability']['auroc']:.3f}", flush=True)
    return res


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    for k in ("selftest", "list", "run", "evaluate"):
        g.add_argument(f"--{k}", action="store_true")
    ap.add_argument("--mpdd", type=Path, default=BENCH / "MPDD")
    ap.add_argument("--ad2", type=Path, default=BENCH / "mvtec_ad_2")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.selftest:
        r = selftest()
        (OUT / "selftest.json").write_text(json.dumps(r, indent=1), encoding="utf-8")
        print(json.dumps(r, indent=1))
        return
    if a.list:
        info = {}
        for name, root, suite, test_name, prefix in (("MPDD", a.mpdd, "MPDD", "test", "mpdd"), ("MVTec_AD_2", a.ad2, "MVTec_AD_2", "test_public", "mvad2")):
            if not root.is_dir():
                info[name] = {"error": f"not found: {root}"}
                continue
            s, i = list_dataset(root, suite, test_name, prefix)
            (OUT / f"samples_{name}.json").write_text(json.dumps(s, indent=1), encoding="utf-8")
            info[name] = i
        (OUT / "samples_info.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
        print(json.dumps(info, indent=1))
        return
    L = load_locked()
    if a.run:
        if (OUT / "RUN_DONE").exists():
            raise SystemExit("STOP: the one-shot test has already been run (results_v17/D/RUN_DONE)")
        st = json.loads((OUT / "selftest.json").read_text(encoding="utf-8")) if (OUT / "selftest.json").is_file() else {}
        if not st.get("pass"):
            raise SystemExit("STOP: run --selftest first; it must pass")
        seg = Seg()
        for name in ("MPDD", "MVTec_AD_2"):
            sp = OUT / f"samples_{name}.json"
            if not sp.is_file():
                raise SystemExit(f"STOP: run --list first ({sp} missing)")
            samples = json.loads(sp.read_text(encoding="utf-8"))
            rows, t0 = [], time.perf_counter()
            for k, s in enumerate(samples, 1):
                rows += seg.image_rows(s)
                if k % 50 == 0 or k == len(samples):
                    print(f"  [{name}] {k}/{len(samples)} images, {(time.perf_counter() - t0) / 60:.1f} min", flush=True)
            pd.DataFrame(rows).to_csv(OUT / f"regions_{name}.csv", index=False)
    regions = {n: pd.read_csv(OUT / f"regions_{n}.csv") for n in ("MPDD", "MVTec_AD_2") if (OUT / f"regions_{n}.csv").is_file()}
    res = {"lock_sha256": hashlib.sha256((LOCK / "LOCK.json").read_bytes()).hexdigest(), "evaluated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "python": platform.python_version(), "cells": evaluate(L, regions)}
    (OUT / "results.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    if a.run:
        (OUT / "RUN_DONE").write_text(res["evaluated_utc"] + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
