"""PaperV16 robustness checks (CPU only, reads the released region tables).

1. Leave-one-category-out AND leave-one-box-condition-out: the router never sees the tested product category or the tested
   box condition. Reference: ordinary LOCO, evaluated on the same box condition.
2. AUROC on detector boxes (annotation pool of Section 4.7, no defect-free images), for all boxes and for boxes that hit a defect.
3. Share of the routing gain of a perfect router (oracle) that each signal reaches in the review-time model.

Usage (from bananafinisforjernal/):  .venv/Scripts/python.exe scripts/v16_robustness.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import analyze_v10 as av10  # noqa: E402

OUT = ROOT / "results_v16"
OUT.mkdir(exist_ok=True)
CONDS = ["pad10", "pad30", "pad50", "jitter"]
R = json.loads((ROOT / "results_v12/analysis/v12_results.json").read_text(encoding="utf-8"))
res = {"condition_holdout": {}, "detector_boxes": {}, "routing_gain": {}}

d, _ = av10.load_tiers([ROOT / "results_v10/tiers/tiers_main.csv"])
for t in ("sam", "hq"):
    F = av10.target_frame(d, t)
    for s in av10.SUITES:
        f = F[F.suite == s].reset_index(drop=True)
        X, y = f[av10.T1L].to_numpy(float), (f.iou_full < 0.5).to_numpy()
        cat, cond = f.category.to_numpy(), f.condition.to_numpy()
        seen, unseen = np.full(len(y), np.nan), np.full(len(y), np.nan)
        for g in np.unique(cat):
            te = cat == g
            seen[te] = av10.fit_predict(X[~te], y[~te], X[te])[0]
            for c in CONDS:
                m = te & (cond == c)
                tr = ~te & (cond != c)
                unseen[m] = av10.fit_predict(X[tr], y[tr], X[m])[0]
        pub = R["loco"][f"{t}/{s}"]["scores"]["T1L_gbdt"]["auroc"]
        assert abs(av10.auroc(y, seen) - pub) < 5e-3, (t, s, av10.auroc(y, seen), pub)
        row = {c: {"seen": av10.auroc(y[cond == c], seen[cond == c]), "unseen": av10.auroc(y[cond == c], unseen[cond == c]),
                   "conf": av10.auroc(y[cond == c], av10.risk_of(f, "conf")[cond == c]),
                   "stability": av10.auroc(y[cond == c], av10.risk_of(f, "stability")[cond == c])} for c in CONDS}
        row["mean"] = {k: float(np.mean([row[c][k] for c in CONDS])) for k in ("seen", "unseen", "conf", "stability")}
        res["condition_holdout"][f"{t}/{s}"] = row
        print(t, s, {k: round(v, 3) for k, v in row["mean"].items()}, flush=True)

SC = {"T1L_gbdt": "risk_t1l_gbdt", "T1L_lr": "risk_t1l_lr", "det_conf": "risk_det", "joint_lr": "risk_joint_lr", "stability": "risk_stab", "conf": "risk_conf"}
for t in ("sam", "hq"):
    p = pd.read_csv(ROOT / f"results_v11/setting_b_v11/pool_{t}_regions_scored.csv")
    for name, q in (("all", p), ("defect_boxes", p[p.box_has_gt == 1])):
        y = (q.iou_region < 0.5).to_numpy()
        sc = {k: q[v].to_numpy(float) for k, v in SC.items()}

        def fn(i):
            o = {k: av10.auroc(y[i], v[i]) for k, v in sc.items()}
            o.update({f"T1L_gbdt-{k}": o["T1L_gbdt"] - o[k] for k in sc if k != "T1L_gbdt"})
            return o
        res["detector_boxes"][f"{t}/{name}"] = {"n": len(q), "erroneous": float(y.mean()), "auroc": {k: av10.auroc(y, v) for k, v in sc.items()},
                                                "ci": av10.cluster_boot(q.id.to_numpy(), fn, nboot=10000)}
        print(t, name, len(q), {k: round(v, 3) for k, v in res["detector_boxes"][f"{t}/{name}"]["auroc"].items()}, flush=True)

for t in ("sam", "hq"):
    cases = R["cost_v10"]["pooled"][t]["redraw_cases"]["tpoly=79.2/tedit=10.0"]
    for tgt in ("res<=10%", "res<=20%", "res<=30%"):
        rnd, orc = cases["random"][tgt], cases["oracle"][tgt]
        res["routing_gain"][f"{t}/{tgt}"] = {"b": {k: cases[k][tgt]["b"] for k in ("random", "conf", "stability", "T1L_gbdt", "oracle")},
            "T_s": {k: cases[k][tgt]["T_s"] for k in ("random", "conf", "stability", "T1L_gbdt", "oracle")},
            "share_of_oracle": {k: (rnd["b"] - cases[k][tgt]["b"]) / (rnd["b"] - orc["b"]) for k in ("conf", "stability", "T1L_gbdt")}}
        print(t, tgt, res["routing_gain"][f"{t}/{tgt}"])
(OUT / "v16_robustness.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
