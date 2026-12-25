"""V17 Step 0a: independent re-run of PaperV16 Table 5 (LOCO error detection).

Re-trains every LOCO fold from the per-region feature table (results_v10/tiers/tiers_main.csv)
instead of reading stored predictions. Metrics are computed with sklearn.roc_auc_score (not the
project's own rank-sum AUROC) so that the metric code is also checked. The escape rate uses the
paper's definition: share of IoU<0.5 masks among the (1-b) lowest-risk masks.

Nothing under results_v10..v16 is written. Output: results_v17/step0/table5_rerun.{json,csv}

Usage (from bananafinisforjernal/):
  .venv/Scripts/python.exe -I scripts/v17_step0_table5.py
"""
from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results_v17" / "step0"

GEOM = ["fill_box", "inside_frac", "area_img_frac", "n_cc", "solidity"]
NAT = ["conf", "stability"]
APP = ["sal_in", "sal_out", "sal_enrich", "sal_f1", "lab_contrast", "edge_ratio"]
FSETS = {
    "T1L": GEOM + NAT,
    "T1L_noArea": ["fill_box", "inside_frac", "n_cc", "solidity", "conf", "stability"],
    "T1F": GEOM + NAT + APP,
}
MS = ["ms_mean_ent", "ms_bdry_ent", "ms_inner_ent", "ms_ent_ratio", "ms_margin_mean", "ms_prob_std", "ms_frac_uncertain"]
SUITES = ["MVTec_AD", "VisA", "Magnetic_Tile"]
GBDT = dict(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=1.0, random_state=0)

# Values printed in PaperV16_Full.pdf, Table 5: AUROC (escape@30 in %)
PAPER = {
    ("sam", "MVTec_AD"): {"T1L": (0.878, 42.2), "T1L_noArea": (0.879, 42.3), "T1F": (0.880, 41.5), "conf": (0.675, 47.9), "stability": (0.741, 47.1)},
    ("sam", "VisA"): {"T1L": (0.865, 61.6), "T1L_noArea": (0.861, 61.4), "T1F": (0.872, 61.3), "conf": (0.740, 63.7), "stability": (0.720, 65.1)},
    ("sam", "Magnetic_Tile"): {"T1L": (0.780, 29.3), "T1L_noArea": (0.760, 29.8), "T1F": (0.675, 35.8), "conf": (0.778, 32.4), "stability": (0.733, 33.6)},
    ("hq", "MVTec_AD"): {"T1L": (0.859, 28.6), "T1L_noArea": (0.858, 28.3), "T1F": (0.854, 28.3), "MetaSeg": (0.804, 31.7), "conf": (0.665, 35.9), "stability": (0.791, 31.3)},
    ("hq", "VisA"): {"T1L": (0.874, 34.5), "T1L_noArea": (0.871, 34.6), "T1F": (0.876, 34.3), "MetaSeg": (0.781, 36.8), "conf": (0.721, 39.1), "stability": (0.745, 38.7)},
    ("hq", "Magnetic_Tile"): {"T1L": (0.868, 23.1), "T1L_noArea": (0.855, 24.0), "T1F": (0.849, 24.5), "MetaSeg": (0.826, 24.9), "conf": (0.726, 27.3), "stability": (0.870, 23.2)},
}


def escape(y, risk, b, seed=0):
    y = np.asarray(y, float)
    tie = np.random.default_rng(seed).random(len(y)) * 1e-9
    order = np.argsort(np.asarray(risk, float) + tie, kind="stable")
    k = len(y) - int(round(b * len(y)))
    return float(y[order[:k]].mean())


def loco_gbdt(X, y, g):
    p = np.full(len(y), np.nan)
    for c in np.unique(g):
        te = g == c
        xtr, xte = X[~te], X[te]
        med = np.nanmedian(xtr, axis=0)
        med[~np.isfinite(med)] = 0.0
        xtr = np.where(np.isfinite(xtr), xtr, med)
        xte = np.where(np.isfinite(xte), xte, med)
        m = HistGradientBoostingClassifier(**GBDT).fit(xtr, y[~te])
        p[te] = m.predict_proba(xte)[:, 1]
    return p


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(ROOT / "results_v10" / "tiers" / "tiers_main.csv")
    d = d.drop_duplicates(["id", "condition", "region"], keep="last").reset_index(drop=True)
    ms = pd.read_csv(ROOT / "results_v12" / "sam1_metaseg" / "sam1_metaseg_main.csv")
    ms = ms[["id", "condition", "region"] + [f"hq_{c}" for c in MS]]
    d = d.merge(ms, on=["id", "condition", "region"], how="left", validate="one_to_one")
    rows = []
    for t in ["sam", "hq"]:
        for s in SUITES:
            f = d[d.suite == s].reset_index(drop=True)
            y = (f[f"{t}_iou_full"] < 0.5).to_numpy()
            g = f.category.to_numpy()
            scores = {k: loco_gbdt(f[[f"{t}_{c}" for c in cols]].to_numpy(float), y, g) for k, cols in FSETS.items()}
            if t == "hq":
                scores["MetaSeg"] = loco_gbdt(f[[f"hq_{c}" for c in MS]].to_numpy(float), y, g)
            scores["conf"] = -f[f"{t}_conf"].to_numpy(float)
            scores["stability"] = -f[f"{t}_stability"].to_numpy(float)
            for k, v in scores.items():
                ok = np.isfinite(v)
                au = float(roc_auc_score(y[ok], v[ok]))
                es = 100 * escape(y[ok], v[ok], 0.3)
                pa, pe = PAPER[(t, s)][k]
                rows.append(dict(model=t, dataset=s, signal=k, n=int(ok.sum()), err_rate=float(y.mean()),
                                 auroc_rerun=round(au, 4), auroc_paper=pa, d_auroc=round(au - pa, 4),
                                 escape30_rerun=round(es, 2), escape30_paper=pe, d_escape=round(es - pe, 2),
                                 match=bool(abs(round(au, 3) - pa) < 1e-9 and abs(round(es, 1) - pe) < 1e-9)))
            print(t, s, {k: r["auroc_rerun"] for k, r in [(r["signal"], r) for r in rows if r["model"] == t and r["dataset"] == s]}, flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "table5_rerun.csv", index=False)
    meta = {
        "script": "scripts/v17_step0_table5.py",
        "inputs": ["results_v10/tiers/tiers_main.csv", "results_v12/sam1_metaseg/sam1_metaseg_main.csv"],
        "gbdt": GBDT, "label": "iou_full < 0.5", "cv": "leave-one-category-out within dataset",
        "python": sys.version, "platform": platform.platform(), "sklearn": sklearn.__version__,
        "numpy": np.__version__, "pandas": pd.__version__, "runtime_s": round(time.time() - t0, 1),
        "all_match": bool(R.match.all()), "n_cells": len(R), "n_match": int(R.match.sum()),
        "max_abs_d_auroc": float(R.d_auroc.abs().max()), "max_abs_d_escape_pp": float(R.d_escape.abs().max()),
        "rows": rows,
    }
    (OUT / "table5_rerun.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(R.to_string(index=False))
    print("ALL MATCH:", meta["all_match"], f"{meta['n_match']}/{meta['n_cells']}", "runtime", meta["runtime_s"], "s")


if __name__ == "__main__":
    main()
