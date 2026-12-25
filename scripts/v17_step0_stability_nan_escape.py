"""V17 Step 0 / F0.1: escape@30 of the stability baseline (HQ-SAM), rows with NaN dropped (as printed) vs NaN set to 0.

Inputs: results_v10/tiers/tiers_main.csv, results_v10/tiers/tiers_ksdd2.csv. Escape as in the paper (tie-break rng(0) 1e-9).
Output: results_v17/step0/stability_nan_escape.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import analyze_v10 as av10  # noqa: E402

out = {}
for part in ("main", "ksdd2"):
    d = pd.read_csv(ROOT / f"results_v10/tiers/tiers_{part}.csv").drop_duplicates(["id", "condition", "region"], keep="last")
    for su, f in d.groupby("suite"):
        y = (f.hq_iou_full < 0.5).to_numpy()
        s = f.hq_stability.to_numpy(float)
        nan = np.isnan(s)
        out[f"hq/{su}"] = {"n_nan": int(nan.sum()),
                           "auroc_dropped": round(av10.auroc(y[~nan], -s[~nan]), 4), "auroc_nan0": round(av10.auroc(y, -np.nan_to_num(s)), 4),
                           "escape30_pct_dropped": round(100 * av10.escape(y[~nan], -s[~nan], 0.3), 2),
                           "escape30_pct_nan0": round(100 * av10.escape(y, -np.nan_to_num(s), 0.3), 2)}
(ROOT / "results_v17/step0/stability_nan_escape.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print(json.dumps(out, indent=1))
