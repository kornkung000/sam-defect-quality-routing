"""V17 Step 0, finding F0.1 (rest): recompute every remaining HQ-SAM stability-baseline number with the rule stated in
Section 3.1 (stability of an empty mask, NaN, set to 0, i.e. risk = -0 = maximum risk).

The original code treated the 58 NaN rows of the main datasets in three different ways:
  * av10.auroc / av10.escape (via _fin): rows dropped                      -> LOCO / transfer / thresholds / condition hold-out
  * av10.escape_curve, high_budget_diag (ascending argsort): NaN sorted last = highest risk (same as the 0 rule up to ties)
  * compute_cost_block interactive cases (argsort(-risk)): NaN sorted last = LOWEST risk  -> click-first cost numbers
Setting B and the OK-image stress test already set NaN to 0 (v11_setting_b_dual.py:60, v11_ok_stress_test.py:136).

This script reruns the same functions on the same inputs with only that column changed and writes old and new values.
The router (T1-L) inputs are not touched: in these analyses the router replaces missing values by the training median.
Usage: .venv/Scripts/python.exe scripts/v17_step0_stability_nan0_rest.py
Output: results_v17/step0/stability_nan0_rest.json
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

OUT = ROOT / "results_v17" / "step0" / "stability_nan0_rest.json"
CONDS = ["pad10", "pad30", "pad50", "jitter"]


def main():
    R = json.loads((ROOT / "results_v12/analysis/v12_results.json").read_text(encoding="utf-8"))
    V16 = json.loads((ROOT / "results_v16/v16_robustness.json").read_text(encoding="utf-8"))
    P = pd.read_csv(ROOT / "results_v12/analysis/loco_predictions_v12.csv")
    d, _ = av10.load_tiers([str(ROOT / "results_v10/tiers/tiers_main.csv")])
    av10.SUITES = [x for x in av10.SUITES if x in set(d.suite)]
    res = {"rule": "HQ-SAM stability NaN (empty mask) -> 0, risk = -stability", "checks": {}}

    hq = P[P.target == "hq"].reset_index(drop=True)
    assert np.nanmax(hq.stability.to_numpy(float)) <= 0, "P.stability is expected to be the risk (-stability)"
    res["n_nan_hq_main"] = int(hq.stability.isna().sum())
    hq0 = hq.copy()
    hq0["stability"] = hq0["stability"].fillna(0.0)

    # 1. cost model (Table 8, Fig. 4, Table S6, routing gain)
    regimes = {"pooled": None, "tight_pad10": lambda df: df["condition"] == "pad10",
               "coarse_pad50_jitter": lambda df: df["condition"].isin(["pad50", "jitter"])}
    res["cost"] = {}
    for name, fn in regimes.items():
        old = R["cost_v10"][name]["hq"]
        rerun_orig = av10.compute_cost_block(hq, d, "hq", mask_filter=fn(hq) if fn else None)
        new = av10.compute_cost_block(hq0, d, "hq", mask_filter=fn(hq0) if fn else None)
        # sanity: re-running the original input reproduces the stored block for T1-L and stability
        for k in ("T1L_gbdt", "stability", "conf"):
            assert np.allclose(rerun_orig["escape_curves"][k], old["escape_curves"][k]), (name, k)
        assert np.allclose(new["escape_curves"]["T1L_gbdt"], old["escape_curves"]["T1L_gbdt"])
        blk = {"escape_curve_stability_max_abs_change": float(np.max(np.abs(np.array(new["escape_curves"]["stability"]) - np.array(old["escape_curves"]["stability"])))),
               "redraw": {}, "interactive": {}}
        for mode, key in (("redraw", "redraw_cases"), ("interactive", "interactive_cases")):
            for ck, case in new[key].items():
                for tgt in ("res<=10%", "res<=20%", "res<=30%"):
                    o, n = old[key][ck]["stability"].get(tgt), case["stability"].get(tgt)
                    oo, nn = rerun_orig[key][ck]["stability"].get(tgt), None
                    assert (o is None and oo is None) or (abs(o["T_s"] - oo["T_s"]) < 1e-9), (name, mode, ck, tgt)
                    if o != n:
                        blk[mode][f"{ck}/{tgt}"] = {"old": o, "new": n}
        res["cost"][name] = blk
        if name == "pooled":
            pooled_new = new

    # routing gain (V16: redraw tpoly=79.2/tedit=10.0)
    res["routing_gain"] = {}
    cases = pooled_new["redraw_cases"]["tpoly=79.2/tedit=10.0"]
    for tgt in ("res<=10%", "res<=20%", "res<=30%"):
        rnd, orc = cases["random"][tgt], cases["oracle"][tgt]
        new_share = (rnd["b"] - cases["stability"][tgt]["b"]) / (rnd["b"] - orc["b"])
        res["routing_gain"][tgt] = {"old_share_stability": V16["routing_gain"][f"hq/{tgt}"]["share_of_oracle"]["stability"],
                                    "new_share_stability": new_share, "T1L_share": V16["routing_gain"][f"hq/{tgt}"]["share_of_oracle"]["T1L_gbdt"]}

    # 2. high-budget diagnostic (safest 10/20/30 %)
    y = (hq0.iou_full < 0.5).to_numpy()
    res["high_budget_diag"] = {}
    for pct in (10, 20, 30):
        order = np.argsort(hq0["stability"].to_numpy(float), kind="stable")
        k = int(round(pct / 100 * len(hq0)))
        res["high_budget_diag"][f"lowest_{pct}pct"] = {
            "old": R["high_budget_diag"]["hq"]["stability"][f"lowest_{pct}pct"],
            "new": {"erroneous": float(y[order[:k]].mean()), "mean_iou": float(hq0.iou_full.to_numpy()[order[:k]].mean()),
                    "mean_gt_area_frac": float(hq0.gt_area_frac.to_numpy()[order[:k]].mean())}}

    # 3. IoU thresholds and 4. condition hold-out (stability AUROC only; T1-L unchanged)
    F = av10.target_frame(d, "hq")
    res["thresholds"], res["condition_holdout"] = {}, {}
    for s in av10.SUITES:
        f = F[F.suite == s].reset_index(drop=True)
        r0 = -f["stability"].fillna(0.0).to_numpy(float)
        for thr in (0.3, 0.5, 0.7):
            yy = (f.iou_full < thr).to_numpy()
            old = R["thresholds"][f"hq/{s}/{thr}"]
            res["thresholds"][f"hq/{s}/{thr}"] = {"auroc_T1L": old["auroc_T1L"], "auroc_conf": old["auroc_conf"],
                                                   "auroc_stability_old": old["auroc_stability"], "auroc_stability_new": av10.auroc(yy, r0),
                                                   "T1L_above_both_new": bool(old["auroc_T1L"] > max(old["auroc_conf"], av10.auroc(yy, r0)))}
        yy, cond = (f.iou_full < 0.5).to_numpy(), f.condition.to_numpy()
        ch = V16["condition_holdout"][f"hq/{s}"]
        per = {c: av10.auroc(yy[cond == c], r0[cond == c]) for c in CONDS}
        res["condition_holdout"][f"hq/{s}"] = {"unseen_T1L_mean": ch["mean"]["unseen"], "conf_mean": ch["mean"]["conf"],
                                               "stability_mean_old": ch["mean"]["stability"], "stability_mean_new": float(np.mean(list(per.values()))),
                                               "stability_per_condition_new": per}

    OUT.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print(json.dumps({"routing_gain": res["routing_gain"], "high_budget_diag_10": res["high_budget_diag"]["lowest_10pct"],
                      "cost_changes": {k: {m: len(v[m]) for m in ("redraw", "interactive")} for k, v in res["cost"].items()},
                      "escape_curve_change": {k: v["escape_curve_stability_max_abs_change"] for k, v in res["cost"].items()},
                      "thresholds": {k: (round(v["auroc_stability_old"], 4), round(v["auroc_stability_new"], 4), v["T1L_above_both_new"]) for k, v in res["thresholds"].items()},
                      "holdout": {k: (round(v["stability_mean_old"], 4), round(v["stability_mean_new"], 4), round(v["unseen_T1L_mean"], 4), round(v["conf_mean"], 4)) for k, v in res["condition_holdout"].items()}},
                     indent=1, default=float))


if __name__ == "__main__":
    main()
