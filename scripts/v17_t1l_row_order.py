"""V17 check found while comparing B1 with Table 6: sensitivity of the T1-L GBDT to the order of the training rows.

The V16 router (analyze_v10.make_models) is sklearn HistGradientBoostingClassifier with the default early_stopping="auto",
which switches early stopping on when the training set has more than 10,000 rows and then holds out a random 10 %
validation split (random_state 0) that depends on the row order. The transfer settings that train on MVTec AD + VisA
(13,220 rows) or on all three datasets (14,948 rows) are affected; LOCO folds and MVTec AD (+ Magnetic Tile) -> VisA
(<= 8,100 rows) are not. This script re-trains T1-L in the stored order (V11 code, reproduces Table 6) and in 20 random
row orders (seeds 0-19) and reports the AUROC range. Nothing is selected from it; the stored Table 6 values stay.
Output: results_v17/B/t1l_row_order.json
Usage (from bananafinisforjernal/): .venv/Scripts/python.exe -X utf8 scripts/v17_t1l_row_order.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import analyze_v10 as av10  # noqa: E402

PLANS = [("MVTec_AD+Magnetic_Tile", ["MVTec_AD", "Magnetic_Tile"], "VisA"), ("MVTec_AD", ["MVTec_AD"], "VisA"),
         ("MVTec_AD+VisA", ["MVTec_AD", "VisA"], "Magnetic_Tile"), ("MVTec_AD+VisA+Magnetic_Tile", ["MVTec_AD", "VisA", "Magnetic_Tile"], "KSDD2")]
SEEDS = list(range(20))


def main():
    d, _ = av10.load_tiers([str(ROOT / "results_v10/tiers/tiers_main.csv")])
    dk, _ = av10.load_tiers([str(ROOT / "results_v10/tiers/tiers_ksdd2.csv")])
    X = av10.FSETS["T1L"]
    out = {"note": __doc__.split("Output:")[0].strip(), "seeds": SEEDS, "settings": {}}
    for t in ("sam", "hq"):
        F, FK = av10.target_frame(d, t), av10.target_frame(dk, t)
        for name, train, test in PLANS:
            tr = F[F.suite.isin(train)]
            te = (FK if test == "KSDD2" else F[F.suite == test]).reset_index(drop=True)
            yte = (te.iou_full < 0.5).to_numpy()
            xte = te[X].to_numpy(float)

            def auc(tr_):
                pg, *_ = av10.fit_predict(tr_[X].to_numpy(float), (tr_.iou_full < 0.5).to_numpy(), xte)
                return float(av10.auroc(yte, pg))

            stored = auc(tr)
            perm = [auc(tr.sample(frac=1.0, random_state=s)) for s in SEEDS]
            conf = float(av10.auroc(yte, av10.risk_of(te, "conf")))
            key = f"{t}/{name}->{test}"
            out["settings"][key] = {"n_train": int(len(tr)), "early_stopping_active": bool(len(tr) > 10000), "auroc_stored_order": stored,
                                    "auroc_permuted": perm, "min": min(perm), "max": max(perm), "mean": float(np.mean(perm)),
                                    "sd": float(np.std(perm, ddof=1)), "native_auroc": conf}
            print(f"{key:45s} n_train {len(tr):6d}  stored {stored:.4f}  permuted {min(perm):.4f}-{max(perm):.4f} (mean {np.mean(perm):.4f})", flush=True)
    p = ROOT / "results_v17/B/t1l_row_order.json"
    p.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("wrote", p)


if __name__ == "__main__":
    main()
