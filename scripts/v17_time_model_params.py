"""V17: time model (Section 3.4, Table 8, Table S6) with literature values re-checked against the sources.

Source check (2026-12-23, see results_v17/CLAIM_EVIDENCE.md):
  * Papadopoulos et al. 2017: 7 s is the time of EXTREME CLICKING per box; drawing a box the traditional way is taken
    as 34.5 s (25.5 s drawing + 9.0 s verification, from Su et al.). V16 wrote "drawing a bounding box takes about 7 s".
  * Benenson et al. 2019 (Sec. 5.2.2): "it takes about 3s per additional click"; V16 used t_click = 2 s (no source value).
  * Lin et al. 2014: "over 22 worker hours per 1,000 segmentations" = 79.2 s per instance (unchanged).

This script runs analyze_v10.compute_cost_block unchanged except for the two constants (t_box was the literal 7.0,
t_click the local 2.0), on the stored LOCO predictions, with HQ-SAM stability NaN -> 0 (F0.1).
Check: t_box = 7, t_click = 2 reproduces the stored cost_v10 blocks for T1-L.
Output: results_v17/step0/time_model_params.json
"""
from __future__ import annotations

import inspect
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import analyze_v10 as av10  # noqa: E402

OUT = ROOT / "results_v17" / "step0" / "time_model_params.json"
SETTINGS = {"v16 (t_box 7, t_click 2)": (7.0, 2.0), "corrected t_click (t_box 7 extreme clicking, t_click 3)": (7.0, 3.0),
            "traditional box (t_box 34.5, t_click 3)": (34.5, 3.0)}


def make_block(tbox: float, tclick: float):
    src = inspect.getsource(av10.compute_cost_block)
    n_t = src.count("7.0 +")
    assert n_t >= 4 and src.count("tclick = 2.0") == 1, "unexpected source of compute_cost_block"
    src = src.replace("tclick = 2.0", f"tclick = {tclick!r}").replace("7.0 +", f"{tbox!r} +")
    src = re.sub(r"^def compute_cost_block", "def _cb", src)
    ns = dict(vars(av10))
    exec(src, ns)
    return ns["_cb"], n_t


def table8(block, t):
    out = {}
    for tp in (15.0, 30.0, 45.0, 79.2):
        ck = f"tpoly={tp}/tedit=10.0"
        rd, ic = block["redraw_cases"][ck], block["interactive_cases"][ck]
        cell = lambda c: None if c is None else {"T_s": round(c["T_s"], 2), "saving": round(c["saving"], 4), "b": c.get("b")}  # noqa: E731
        out[str(tp)] = {"manual_s": round(rd["manual_s"], 2),
                        "3clicks_no_review_fixed": {"T_s": round(rd["box+3clicks_no_review"]["T_s"], 2), "residual": round(rd["box+3clicks_no_review"]["residual"], 4)},
                        "adaptive3clicks_no_review (Table 8 column)": {"T_s": round(rd["box+adaptive3clicks"]["T_s"], 2), "residual": round(rd["box+adaptive3clicks"]["residual"], 4)},
                        "T1L_redraw": cell(rd["T1L_gbdt"]["res<=20%"]), "random_redraw": cell(rd["random"]["res<=20%"]),
                        "T1L_clickfirst": cell(ic["T1L_gbdt"]["res<=20%"]), "stability_clickfirst": cell(ic["stability"]["res<=20%"]),
                        "random_clickfirst": cell(ic["random"]["res<=20%"]), "oracle_redraw": cell(rd["oracle"]["res<=20%"])}
    return out


def main():
    R = json.loads((ROOT / "results_v12/analysis/v12_results.json").read_text(encoding="utf-8"))
    P = pd.read_csv(ROOT / "results_v12/analysis/loco_predictions_v12.csv")
    d, _ = av10.load_tiers([str(ROOT / "results_v10/tiers/tiers_main.csv")])
    res = {"sources": {"t_box": "Papadopoulos 2017: 7.0 s extreme clicking; 34.5 s traditional drawing",
                       "t_click": "Benenson 2019 Sec. 5.2.2: about 3 s per additional click", "t_poly_max": "Lin 2014: 22 h / 1,000 = 79.2 s"},
           "stability_rule": "HQ-SAM NaN -> 0", "settings": {}}
    for name, (tbox, tclick) in SETTINGS.items():
        cb, n_t = make_block(tbox, tclick)
        res["settings"][name] = {"t_box": tbox, "t_click": tclick, "replaced_literals": n_t}
        for t in ("hq", "sam"):
            sub = P[P.target == t].reset_index(drop=True)
            if t == "hq":
                sub["stability"] = sub["stability"].fillna(0.0)
            blk = cb(sub, d, t)
            if (tbox, tclick) == (7.0, 2.0):  # reproduces the stored block (T1-L is independent of the NaN rule)
                old = R["cost_v10"]["pooled"][t]
                for ck in old["interactive_cases"]:
                    a, b = old["interactive_cases"][ck]["T1L_gbdt"]["res<=20%"], blk["interactive_cases"][ck]["T1L_gbdt"]["res<=20%"]
                    assert (a is None and b is None) or abs(a["T_s"] - b["T_s"]) < 1e-9, (t, ck)
                    a, b = old["redraw_cases"][ck]["T1L_gbdt"]["res<=20%"], blk["redraw_cases"][ck]["T1L_gbdt"]["res<=20%"]
                    assert (a is None and b is None) or abs(a["T_s"] - b["T_s"]) < 1e-9, (t, ck)
            tight = cb(sub, d, t, mask_filter=sub["condition"] == "pad10")
            ta = tight["redraw_cases"]["tpoly=79.2/tedit=10.0"]["box+adaptive3clicks"]
            res["settings"][name][t] = {"regions_per_image": blk["regions_per_image"], "table8": table8(blk, t),
                                        "tight_pad10_adaptive3clicks": {"T_s": ta["T_s"], "residual": ta["residual"]}}
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    for name, s in res["settings"].items():
        print("==", name, {t: s[t]["tight_pad10_adaptive3clicks"] for t in ("hq", "sam")})
        for t in ("hq", "sam"):
            for tp, c in s[t]["table8"].items():
                print(f"  {t} tpoly={tp}: manual {c['manual_s']}  adapt3 {c['adaptive3clicks_no_review (Table 8 column)']}  "
                      f"T1L-redraw {c['T1L_redraw']['T_s']} ({c['T1L_redraw']['saving']:+.3f})  rand-redraw {c['random_redraw']['T_s']}  "
                      f"T1L-click {c['T1L_clickfirst']['T_s']} ({c['T1L_clickfirst']['saving']:+.3f}, b={c['T1L_clickfirst']['b']})  "
                      f"stab-click {c['stability_clickfirst']['T_s']} ({c['stability_clickfirst']['saving']:+.3f}, b={c['stability_clickfirst']['b']})")


if __name__ == "__main__":
    main()
