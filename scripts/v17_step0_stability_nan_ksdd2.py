"""V17 Step 0 / A.0: KSDD2 part of finding F0.1 (stability NaN for empty masks; rows dropped vs NaN set to 0).

Input: results_v10/tiers/tiers_ksdd2.csv (no training; stability is used directly as a score).
Output: results_v17/step0/stability_nan_check_ksdd2.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]


def main():
    d = pd.read_csv(ROOT / "results_v10/tiers/tiers_ksdd2.csv").drop_duplicates(["id", "condition", "region"], keep="last")
    out = {"input": "results_v10/tiers/tiers_ksdd2.csv", "rows": {}, "python": sys.version.split()[0]}
    for t in ("sam", "hq"):
        y = (d[f"{t}_iou_full"] < 0.5).to_numpy()
        s = d[f"{t}_stability"].to_numpy(float)
        nan = np.isnan(s)
        out["rows"][t] = {"n": int(len(d)), "n_nan": int(nan.sum()),
                          "share_erroneous_of_nan": float(y[nan].mean()) if nan.any() else None,
                          "max_mask_area_frac_of_nan": float(d.loc[nan, f"{t}_area_img_frac"].max()) if nan.any() else None,
                          "auroc_rows_dropped": round(float(roc_auc_score(y[~nan], -s[~nan])), 4),
                          "auroc_nan_as_0": round(float(roc_auc_score(y, -np.nan_to_num(s, nan=0.0))), 4)}
    (ROOT / "results_v17/step0/stability_nan_check_ksdd2.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
