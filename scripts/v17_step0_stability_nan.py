"""V17 Step 0c: effect of empty HQ-SAM masks (NaN stability) on the stability baseline of Table 5.
Paper text (Sec. 3.1): stability = 0 when the denominator is empty. Stored analysis drops these rows.
Output: results_v17/step0/stability_nan_check.json"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, sklearn
from sklearn.metrics import roc_auc_score
ROOT = Path(__file__).resolve().parents[1]
d = pd.read_csv(ROOT / "results_v10/tiers/tiers_main.csv").drop_duplicates(["id", "condition", "region"], keep="last")
out = {"input": "results_v10/tiers/tiers_main.csv", "sklearn": sklearn.__version__, "python": sys.version, "rows": {}}
for t in ["sam", "hq"]:
    m = d[f"{t}_stability"].isna()
    out[f"{t}_nan_rows"] = {"n": int(m.sum()), "by_suite": d[m].suite.value_counts().to_dict(),
                            "share_erroneous": float((d.loc[m, f"{t}_iou_full"] < 0.5).mean()) if m.any() else None,
                            "max_mask_area_frac": float(d.loc[m, f"{t}_area_img_frac"].max()) if m.any() else None}
    for s in ["MVTec_AD", "VisA", "Magnetic_Tile"]:
        f = d[d.suite == s]; y = (f[f"{t}_iou_full"] < 0.5).to_numpy(); st = f[f"{t}_stability"].to_numpy(float); ok = np.isfinite(st)
        out["rows"][f"{t}/{s}"] = {"auroc_rows_dropped": round(float(roc_auc_score(y[ok], -st[ok])), 4),
                                   "auroc_nan_as_0": round(float(roc_auc_score(y, -np.nan_to_num(st, nan=0.0))), 4), "n_dropped": int((~ok).sum())}
(ROOT / "results_v17/step0/stability_nan_check.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print(json.dumps(out, indent=1))
