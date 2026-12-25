"""V17 Experiment D, step 1: lock the routers BEFORE any image of the new datasets is loaded.

Trains, on all three main datasets (MVTec AD, VisA, Magnetic Tile; all four box conditions; results_v10/tiers/tiers_main.csv),
one GBDT per segmentation model (SAM 2.1-S, HQ-SAM) and feature set (T1-L, T1-L without area), with the V16
hyperparameters, and writes results_v17/D_lock/:
  <model>_<fset>.pkl     dict(model=fitted HistGradientBoostingClassifier, features=list, train_median=array)
  LOCK.json              SHA-256 of every file, feature lists, the D section of ANALYSIS_PLAN.md (verbatim), the
                         evaluation and recalibration rules below, prediction fingerprints, software versions
Refuses to run if LOCK.json already exists. Reads no file of the new datasets.

Usage (from bananafinisforjernal/):  .venv/Scripts/python.exe scripts/v17_expD_lock.py
"""
from __future__ import annotations

import hashlib
import json
import pickle
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results_v17" / "D_lock"
GBDT = dict(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=1.0, random_state=0)
FSETS = {"T1L": ["fill_box", "inside_frac", "area_img_frac", "n_cc", "solidity", "conf", "stability"],
         "T1L_noArea": ["fill_box", "inside_frac", "n_cc", "solidity", "conf", "stability"]}
RULES = {
    "data": "MPDD (test, defective images with pixel masks) and MVTec AD 2 (test_public, defective images with masks); "
            "every GT region gets the four box conditions pad10/pad30/pad50/jitter from s1.make_boxes with seed text '2026:<id>:<condition>'",
    "masks_and_features": "SAM 2.1-S (vt.sam2_one, BGR) and HQ-SAM (vt.hq_one, RGB), box prompt, single mask; features by "
                          "v10_setting_b_hitl.t1light_features (discrete raster solidity), identical to tiers_main (checked by --selftest "
                          "of scripts/v17_expD_test.py before the run)",
    "label": "iou_full < 0.5 against the region GT",
    "imputation_for_routers": "missing feature values (stability of empty masks) replaced by the stored training median",
    "baselines": {"native": "risk = -conf", "stability": "risk = -stability with NaN (empty mask) set to 0, as stated in Section 3.1; "
                  "the variant that drops NaN rows is reported as a sensitivity analysis"},
    "metrics": "AUROC, AUPRC, escape@30 (share of erroneous masks among the 70 % lowest-risk masks, tie-break rng(0) 1e-9), "
               "ECE (10 equal-width bins), Brier",
    "hypotheses": {"H-D1": "T1L_noArea AUROC > native and > stability", "H-D2": "T1L AUROC > native and > stability",
                   "ci": "image-cluster bootstrap of the AUROC difference, 10,000 replicates, seed 2026; per dataset and model; "
                         "every result reported whatever the outcome"},
    "recalibration": {"n_local": [10, 20, 50], "draws": 200, "draw_seeds": "0..199", "unit": "masks drawn at random without replacement "
                      "within one dataset x model", "method": "Platt: sklearn LogisticRegression(C=1.0, lbfgs) on logit(clip(p, 1e-6, 1 - 1e-6)) "
                      "of the locked T1-L (and T1L_noArea) probability", "evaluation": "ECE and Brier on the remaining masks, raw vs recalibrated "
                      "on the same masks; mean and 2.5/97.5 percentiles over the 200 draws", "single_class_draw": "Platt cannot be fitted: "
                      "the raw probability is kept for that draw and the number of such draws is reported", "isotonic": "not used"},
    "one_shot": "the test is run once; any later change of a locked model or rule is reported as a deviation",
}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def plan_section() -> str:
    t = (ROOT / "results_v17" / "ANALYSIS_PLAN.md").read_text(encoding="utf-8")
    a = t.index("## Experiment D")
    return t[a:t.index("\n---", a)].strip()


def main():
    if (OUT / "LOCK.json").exists():
        raise SystemExit(f"{OUT / 'LOCK.json'} exists: the lock is final")
    OUT.mkdir(parents=True, exist_ok=True)
    src = ROOT / "results_v10" / "tiers" / "tiers_main.csv"
    d = pd.read_csv(src).drop_duplicates(["id", "condition", "region"], keep="last").reset_index(drop=True)
    files, fp = {}, {}
    for t in ("sam", "hq"):
        y = (d[f"{t}_iou_full"] < 0.5).to_numpy()
        for name, feats in FSETS.items():
            X = d[[f"{t}_{c}" for c in feats]].to_numpy(float)
            med = np.nanmedian(X, axis=0)
            med[~np.isfinite(med)] = 0.0
            Xi = np.where(np.isfinite(X), X, med)
            m = HistGradientBoostingClassifier(**GBDT).fit(Xi, y)
            f = OUT / f"{t}_{name}.pkl"
            with open(f, "wb") as fh:
                pickle.dump({"model": m, "features": feats, "train_median": med, "seg_model": t}, fh, protocol=5)
            files[f.name] = sha(f)
            p = m.predict_proba(Xi[:200])[:, 1]
            fp[f.name] = {"rows": "first 200 rows of tiers_main (after dedup), imputed", "sha256_of_rounded_probs": hashlib.sha256(np.round(p, 10).tobytes()).hexdigest(),
                          "n_train": int(len(y)), "train_error_rate": round(float(y.mean()), 6), "n_missing_imputed": int((~np.isfinite(X)).sum())}
    lock = {"created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "script": "scripts/v17_expD_lock.py",
            "training_data": {"file": str(src.relative_to(ROOT)), "sha256": sha(src), "rows": int(len(d)),
                              "datasets": sorted(d.suite.unique().tolist()), "conditions": sorted(d.condition.unique().tolist())},
            "gbdt": GBDT, "feature_sets": FSETS, "files_sha256": files, "prediction_fingerprints": fp, "rules": RULES,
            "plan_section_verbatim": plan_section(),
            "env": {"python": platform.python_version(), "sklearn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__},
            "new_data_seen_before_lock": "none: MPDD and MVTec AD 2 were not downloaded when this lock was created"}
    (OUT / "LOCK.json").write_text(json.dumps(lock, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"files_sha256": files, "lock_sha256": sha(OUT / "LOCK.json")}, indent=1))


if __name__ == "__main__":
    main()
