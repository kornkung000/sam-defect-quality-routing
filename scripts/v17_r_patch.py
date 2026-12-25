"""V17: replacement values that the V17 manuscript generator applies on top of results_v12/analysis/v12_results.json (R).

Two corrections found in Step 0 / the source check (RESULTS_SUMMARY 2.1–2.4, 2.7, 2.11):
  1. HQ-SAM stability baseline with NaN (empty mask) = 0, as stated in Section 3.1 (V16 code dropped those rows in
     av10.summary/auroc and sorted them as lowest risk in the click-first cost). Router inputs are unchanged.
  2. t_click = 3 s (Benenson et al. 2019, Sec. 5.2.2) instead of 2 s in the cost model.
Every other entry of R stays as it is. The generator must use these values wherever R would be read for them.

Output: results_v17/step0/r_patch_v17.json
  loco_stability["hq/<suite>"]          -> replaces R.loco[...].scores.stability
  transfer_stability["hq/<a>-><b>"]     -> replaces R.transfer[...].scores.stability
  thresholds_stability["hq/<s>/<thr>"]  -> replaces R.thresholds[...].auroc_stability
  condition_holdout_stability["hq/<s>"] -> replaces V16.condition_holdout[...].mean.stability (and per condition)
  cost_v10                              -> replaces R.cost_v10 (all regimes, both models; t_click 3, NaN = 0)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import analyze_v10 as av10  # noqa: E402
import v17_time_model_params as tm  # noqa: E402

OUT = ROOT / "results_v17" / "step0" / "r_patch_v17.json"
CONDS = ["pad10", "pad30", "pad50", "jitter"]


def stab_summary(f: pd.DataFrame) -> dict:
    y = (f.iou_full < 0.5).to_numpy()
    r = -f["stability"].fillna(0.0).to_numpy(float)
    s = av10.summary(y, r)
    s["per_condition_auroc"] = {c: av10.auroc(y[f.condition.to_numpy() == c], r[f.condition.to_numpy() == c]) for c in CONDS}
    return s


def main():
    R = json.loads((ROOT / "results_v12/analysis/v12_results.json").read_text(encoding="utf-8"))
    d, _ = av10.load_tiers([str(ROOT / "results_v10/tiers/tiers_main.csv")])
    dk, _ = av10.load_tiers([str(ROOT / "results_v10/tiers/tiers_ksdd2.csv")])
    F = pd.concat([av10.target_frame(d, "hq"), av10.target_frame(dk, "hq")], ignore_index=True)
    rest = json.loads((ROOT / "results_v17/step0/stability_nan0_rest.json").read_text(encoding="utf-8"))
    out = {"rules": {"hq_stability_nan": 0.0, "t_click_s": 3.0, "t_box_s": 7.0}, "loco_stability": {}, "transfer_stability": {}}

    for s in ("MVTec_AD", "VisA", "Magnetic_Tile"):
        new = stab_summary(F[F.suite == s])
        old = R["loco"][f"hq/{s}"]["scores"]["stability"]
        out["loco_stability"][f"hq/{s}"] = new
        print(f"loco hq/{s}: auroc {old['auroc']:.4f} -> {new['auroc']:.4f}; esc30 {old['escape@30']:.4f} -> {new['escape@30']:.4f}")
    for k in R["transfer"]:
        if k.startswith("hq/"):
            test = k.split("->")[1]
            new = stab_summary(F[F.suite == test])
            out["transfer_stability"][k] = new
            print(f"transfer {k}: auroc {R['transfer'][k]['scores']['stability']['auroc']:.4f} -> {new['auroc']:.4f}")
    out["thresholds_stability"] = {k: v["auroc_stability_new"] for k, v in rest["thresholds"].items()}
    out["condition_holdout_stability"] = {k: {"mean": v["stability_mean_new"], "per_condition": v["stability_per_condition_new"]}
                                          for k, v in rest["condition_holdout"].items()}

    # cost model with t_click = 3 and NaN = 0 (all regimes, both models)
    cb, _ = tm.make_block(7.0, 3.0)
    P = pd.read_csv(ROOT / "results_v12/analysis/loco_predictions_v12.csv")
    regimes = {"pooled": None, "tight_pad10": lambda df: df["condition"] == "pad10",
               "coarse_pad50_jitter": lambda df: df["condition"].isin(["pad50", "jitter"])}
    out["cost_v10"] = {}
    for name, fn in regimes.items():
        out["cost_v10"][name] = {}
        for t in ("sam", "hq"):
            sub = P[P.target == t].reset_index(drop=True)
            if t == "hq":
                sub["stability"] = sub["stability"].fillna(0.0)
            blk = cb(sub, d, t, mask_filter=fn(sub) if fn else None)
            # redraw cases do not use t_click: they must equal the stored ones for T1-L
            for ck, case in blk["redraw_cases"].items():
                a, b = R["cost_v10"][name][t]["redraw_cases"][ck]["T1L_gbdt"]["res<=20%"], case["T1L_gbdt"]["res<=20%"]
                assert (a is None and b is None) or abs(a["T_s"] - b["T_s"]) < 1e-9, (name, t, ck)
            out["cost_v10"][name][t] = blk
    OUT.write_text(json.dumps(out, default=float), encoding="utf-8")
    print("saved", OUT)


if __name__ == "__main__":
    main()
