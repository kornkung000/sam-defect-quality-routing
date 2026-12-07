"""PaperV10 Step 3: Statistical, ablation, calibration, and equal-quality cost analysis.

Builds directly on the exact-raster-solidity tier tables produced by v10_recompute_solidity.py:
  - results_v10/tiers/tiers_main.csv (14,948 main rows)
  - results_v10/tiers/tiers_ksdd2.csv (1,536 KSDD2 hold-out rows)
  - results_v6/stage1_litepaper/s0, s1 and results_v6/stage1_final (reconciliation checks)

Key upgrades over analyze_v9.py:
  1. Zero solidity clipping needed: asserts raw solidity in [0.0, 1.0] (gt_1 == 0, lt_0 == 0)
     across all 16,484 rows and records solidity_recompute_audit.json in verification.
  2. Writes outputs under results_v10/analysis/ (v10_results.json, *_v10.csv) with key cost_v10.

Usage (repo root):
  .venv/Scripts/python.exe -I scripts/analyze_v10.py --out results_v10/analysis
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]

GEOM = ["fill_box", "inside_frac", "area_img_frac", "n_cc", "solidity"]
NAT = ["conf", "stability"]
APP = ["sal_in", "sal_out", "sal_enrich", "sal_f1", "lab_contrast", "edge_ratio"]

T1L = GEOM + NAT
T1F = T1L + APP
BOXF = ["box_log_area_frac", "box_aspect"]
T2X = ["agree_click", "conf_click", "agree_mm", "conf_mm", "agree_tta", "conf_tta"]
T3X = ["xagree_box", "xconf_box", "xagree_click"]

FSETS = {
    "T1L": T1L,
    "T1F": T1F,
    "T1Lbox": T1L + BOXF,
    "T1Fbox": T1F + BOXF,
    "T2L": T1L + T2X,
    "T2F": T1F + T2X,
    "T3L": T1L + T2X + T3X,
    "T3F": T1F + T2X + T3X,
}
BASELINES = ["conf", "stability", "inside_frac", "agree_tta", "agree_mm", "agree_click"]
SUITES = ["MVTec_AD", "VisA", "Magnetic_Tile"]
CONDS = ["pad10", "pad30", "pad50", "jitter"]
BUDGETS = [0.2, 0.3]
NBOOT = 10000


def _fin(y, s):
    s = np.asarray(s, float)
    m = np.isfinite(s)
    return np.asarray(y)[m], s[m]


def auroc(y, s):
    y, s = _fin(y, s)
    y = np.asarray(y, bool)
    p, n = y.sum(), (~y).sum()
    if p == 0 or n == 0:
        return np.nan
    r = rankdata(s)
    return float((r[y].sum() - p * (p + 1) / 2) / (p * n))


def escape(y, risk, b, seed=0):
    """Share of erroneous masks among the (1-b) lowest-risk masks accepted without review."""
    y, risk = _fin(y, risk)
    y = np.asarray(y, float)
    n = len(y)
    tie = np.random.default_rng(seed).random(n) * 1e-9
    order = np.argsort(np.asarray(risk, float) + tie, kind="stable")
    k = n - int(round(b * n))
    return float(y[order[:k]].mean()) if k > 0 else 0.0


def escape_curve(y, risk, grid):
    y = np.asarray(y, float)
    n = len(y)
    tie = np.random.default_rng(0).random(n) * 1e-9
    order = np.argsort(np.asarray(risk, float) + tie, kind="stable")
    cs = np.concatenate([[0.0], np.cumsum(y[order])])
    out = []
    for b in grid:
        k = n - int(round(b * n))
        out.append(float(cs[k] / k) if k > 0 else 0.0)
    return np.array(out)


def summary(y, risk):
    y, risk = _fin(y, risk)
    d = {
        "auroc": auroc(y, risk),
        "auprc": float(average_precision_score(y, risk)) if 0 < np.mean(y) < 1 else np.nan,
    }
    for b in BUDGETS:
        d[f"escape@{int(b * 100)}"] = escape(y, risk, b)
    return d


def cluster_boot(groups, fn, nboot=None, seed=2026):
    nboot = NBOOT if nboot is None else nboot
    rng = np.random.default_rng(seed)
    labels = np.unique(groups)
    idx_by = {g: np.where(groups == g)[0] for g in labels}
    res = []
    for _ in range(nboot):
        pick = rng.choice(labels, len(labels), replace=True)
        idx = np.concatenate([idx_by[g] for g in pick])
        res.append(fn(idx))
    keys = res[0].keys()
    return {
        k: (float(np.nanpercentile([r[k] for r in res], 2.5)),
            float(np.nanpercentile([r[k] for r in res], 97.5)))
        for k in keys
    }


def make_models():
    gb = HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
        min_samples_leaf=20, l2_regularization=1.0, random_state=0,
    )
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.5))
    return gb, lr


def make_reg_gbdt():
    return HistGradientBoostingClassifier(
        max_iter=150, learning_rate=0.05, max_leaf_nodes=7,
        min_samples_leaf=50, l2_regularization=5.0, random_state=0,
    )


def impute(xtr, xte):
    med = np.nanmedian(xtr, axis=0)
    med[~np.isfinite(med)] = 0.0
    return np.where(np.isfinite(xtr), xtr, med), np.where(np.isfinite(xte), xte, med)


def fit_predict(Xtr, ytr, Xte, also_reg=False):
    xtr, xte = impute(Xtr, Xte)
    gb, lr = make_models()
    gb.fit(xtr, ytr)
    lr.fit(xtr, ytr)
    pg, pl = gb.predict_proba(xte)[:, 1], lr.predict_proba(xte)[:, 1]
    if not also_reg:
        return pg, pl, gb, lr, xte
    rgb = make_reg_gbdt()
    rgb.fit(xtr, ytr)
    return pg, pl, rgb.predict_proba(xte)[:, 1], gb, lr, xte


def loco(X, y, groups, also_reg=False):
    pg = np.full(len(y), np.nan)
    pl = np.full(len(y), np.nan)
    pr = np.full(len(y), np.nan) if also_reg else None
    for g in np.unique(groups):
        te = groups == g
        if len(np.unique(y[~te])) < 2:
            continue
        if also_reg:
            pg[te], pl[te], pr[te], _, _, _ = fit_predict(X[~te], y[~te], X[te], also_reg=True)
        else:
            pg[te], pl[te], _, _, _ = fit_predict(X[~te], y[~te], X[te])
    return (pg, pl, pr) if also_reg else (pg, pl)


def loco_per_condition(df, feats, y, groups, conds):
    p = np.full(len(y), np.nan)
    for c in np.unique(conds):
        m = conds == c
        pg, _ = loco(df.loc[m, feats].to_numpy(float), y[m], groups[m])
        p[m] = pg
    return p


def load_tiers(paths):
    frames = []
    for p in paths:
        pp = Path(p)
        csv_p = pp if pp.is_file() else (pp / "tiers.csv")
        frames.append(pd.read_csv(csv_p))
    d = pd.concat(frames, ignore_index=True)
    n0 = len(d)
    d = d.drop_duplicates(["id", "condition", "region"], keep="last").reset_index(drop=True)
    bounds = {}
    for col in ("sam_solidity", "hq_solidity", "samL_solidity"):
        if col in d.columns:
            raw = d[col].to_numpy(float)
            gt_1 = int(np.sum(raw > 1.0))
            lt_0 = int(np.sum(raw < 0.0))
            raw_min = float(np.nanmin(raw))
            raw_max = float(np.nanmax(raw))
            assert gt_1 == 0 and lt_0 == 0, f"{col} out of [0, 1]: gt_1={gt_1}, lt_0={lt_0}"
            bounds[col] = {"gt_1": gt_1, "lt_0": lt_0, "min": raw_min, "max": raw_max}
    d.attrs["solidity_bounds"] = bounds
    return d, n0 - len(d)


def target_frame(d, t):
    cols = {c: c[len(t) + 1:] for c in d.columns if c.startswith(t + "_")}
    f = d[["id", "suite", "category", "condition", "region", "gt_area_px", "gt_area_frac", "box_gt_coverage"]].copy()
    for c, k in cols.items():
        f[k] = d[c].to_numpy()
    return f


def risk_of(f, name):
    return -f[name].to_numpy(float)


def _attach_random_deltas(case_dict, score_keys, targets=(10, 20, 30)):
    rnd = case_dict.get("random")
    if not rnd:
        return
    for sc in score_keys:
        if sc not in case_dict:
            continue
        for tgt in targets:
            tk = f"res<={tgt}%"
            rec = case_dict[sc].get(tk)
            rref = rnd.get(tk)
            if rec is not None and rref is not None:
                rec["review_load_vs_random"] = float(1.0 - rec["b"] / rref["b"]) if rref["b"] > 0 else 0.0
                rec["delta_T_vs_random"] = float(rec["T_s"] - rref["T_s"])


def compute_cost_block(sub, d_ref, t, mask_filter=None):
    """Compute equal-quality Eq. (5) & Eq. (6) cost curves, targets, and review-load deltas."""
    grid = np.round(np.arange(0, 1.0001, 0.01), 2)
    if mask_filter is not None:
        sub = sub[mask_filter].reset_index(drop=True)
        keys = set(zip(sub["id"], sub["condition"], sub["region"]))
        m_d = [((r_id, r_c, r_reg) in keys) for r_id, r_c, r_reg in zip(d_ref["id"], d_ref["condition"], d_ref["region"])]
        d_sub = d_ref[m_d].reset_index(drop=True)
    else:
        sub = sub.reset_index(drop=True)
        d_sub = d_ref.reset_index(drop=True)

    n_img_cond = d_sub.groupby(["id", "condition"]).ngroups
    Rr = len(d_sub) / n_img_cond
    y = (sub.iou_full < 0.5).to_numpy()
    e0 = float(y.mean())

    score_keys = ["T1L_gbdt", "T1L_lr", "T1L_ens", "T1F_gbdt", "T2L_gbdt", "stability", "conf", "agree_tta"]
    curves = {sc: escape_curve(y, sub[sc], grid) for sc in score_keys}
    curves["random"] = np.full(len(grid), e0)
    curves["random"][-1] = 0.0
    curves["oracle"] = escape_curve(y, y.astype(float), grid)

    key_idx = d_sub.set_index(["id", "condition", "region"])
    idx = pd.MultiIndex.from_frame(sub[["id", "condition", "region"]])
    orc = np.stack([key_idx.loc[idx, f"{t}_oracle{k}_iou_full"].to_numpy(float) for k in (1, 2, 3)], 1)
    box_ok = sub.iou_full.to_numpy() >= 0.5
    first_ok = np.where((orc >= 0.5).any(1), (orc >= 0.5).argmax(1) + 1, 0)

    redraw_cases = {}
    inter_cases = {}
    for tpoly in [15.0, 30.0, 45.0, 79.2]:
        for tedit in [5.0, 10.0, 20.0]:
            ck = f"tpoly={tpoly}/tedit={tedit}"
            tman = Rr * tpoly
            tclick = 2.0
            rcase = {"manual_s": tman}
            for k, eps in curves.items():
                E = (1.0 - grid) * eps
                cb = e0 - E
                T = Rr * (7.0 + grid * tedit + cb * tpoly)
                rec = {"manual_s": tman}
                for tgt in [0.10, 0.20, 0.30]:
                    ok = np.where(E <= tgt + 1e-12)[0]
                    if len(ok):
                        i = int(ok[0])
                        rec[f"res<={int(tgt * 100)}%"] = {
                            "b": float(grid[i]), "T_s": float(T[i]), "saving": float(1.0 - T[i] / tman)
                        }
                    else:
                        rec[f"res<={int(tgt * 100)}%"] = None
                be = np.where(T >= tman)[0]
                rec["break_even_b"] = float(grid[be[0]]) if len(be) else None
                rec["b20"] = {"T_s": float(T[20]), "saving": float(1.0 - T[20] / tman), "residual": float(E[20])}
                rec["b30"] = {"T_s": float(T[30]), "saving": float(1.0 - T[30] / tman), "residual": float(E[30])}
                rcase[k] = rec
            _attach_random_deltas(rcase, list(curves.keys()))

            for kk in [1, 2, 3]:
                col = f"{t}_oracle{kk}_iou_full"
                resid = float((d_sub[col] < 0.5).mean())
                Ti = Rr * (7.0 + kk * tclick)
                rcase[f"box+{kk}clicks_no_review"] = {"T_s": Ti, "saving": float(1.0 - Ti / tman), "residual": resid}
            cc_res = float((d_sub[f"{t}_click_iou_full"] < 0.5).mean())
            rcase["box+centre_click_no_review"] = {"T_s": Rr * (7.0 + tclick), "saving": float(1.0 - Rr * (7.0 + tclick) / tman), "residual": cc_res}

            for kk in [1, 2, 3]:
                ok_k = (orc[:, :kk] >= 0.5).any(1)
                first_k = np.where(ok_k, (orc[:, :kk] >= 0.5).argmax(1) + 1, kk)
                clicks_k = np.where(box_ok, 0.0, first_k)
                T_adapt = Rr * (7.0 + tedit + float(np.mean(clicks_k)) * tclick)
                resid_k = float(np.mean((~box_ok) & (~ok_k)))
                rcase[f"box+adaptive{kk}clicks"] = {
                    "T_s": float(T_adapt),
                    "saving": float(1.0 - T_adapt / tman),
                    "residual": resid_k,
                    "mean_clicks_per_region": float(np.mean(clicks_k)),
                }
            redraw_cases[ck] = rcase

            c_route = np.where(box_ok, tedit, tedit + np.where(first_ok > 0, first_ok * tclick, 3 * tclick + tpoly))
            icase = {"manual_s": tman}
            n = len(sub)
            for sc in score_keys + ["random", "oracle"]:
                if sc == "random":
                    risk = np.random.default_rng(0).random(n)
                elif sc == "oracle":
                    risk = (~box_ok).astype(float) + 1e-9 * np.random.default_rng(0).random(n)
                else:
                    risk = sub[sc].to_numpy(float)
                order = np.argsort(-risk, kind="stable")
                cum_cost = np.concatenate([[0.0], np.cumsum(c_route[order])])
                cum_bad_routed = np.concatenate([[0], np.cumsum((~box_ok)[order])])
                curve = []
                for b in grid:
                    k_idx = int(round(b * n))
                    resid = float((~box_ok).sum() - cum_bad_routed[k_idx]) / n
                    T_val = float(Rr * (7.0 + cum_cost[k_idx] / n))
                    curve.append((float(b), T_val, resid))
                rec = {"curve": curve}
                for tgt in [0.10, 0.20, 0.30]:
                    ok = [c for c in curve if c[2] <= tgt + 1e-12]
                    rec[f"res<={int(tgt * 100)}%"] = {
                        "b": ok[0][0], "T_s": ok[0][1], "saving": 1.0 - ok[0][1] / tman
                    } if ok else None
                icase[sc] = rec
            _attach_random_deltas(icase, score_keys + ["random", "oracle"])
            inter_cases[ck] = icase

    return {
        "regions_per_image": float(Rr),
        "n_regions": int(len(sub)),
        "e0": e0,
        "grid": grid.tolist(),
        "escape_curves": {k: v.tolist() for k, v in curves.items()},
        "redraw_cases": redraw_cases,
        "interactive_cases": inter_cases,
    }


def main():
    global NBOOT, SUITES
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiers", nargs="+", default=[str(ROOT / "results_v10" / "tiers" / "tiers_main.csv")])
    ap.add_argument("--ksdd2", default=str(ROOT / "results_v10" / "tiers" / "tiers_ksdd2.csv"))
    ap.add_argument("--audit", default=str(ROOT / "results_v10" / "tiers" / "solidity_recompute_audit.json"))
    ap.add_argument("--litepaper", nargs="*", default=[
        str(ROOT / "results_v6" / "stage1_litepaper" / "s0"),
        str(ROOT / "results_v6" / "stage1_litepaper" / "s1"),
    ])
    ap.add_argument("--stage1", default=str(ROOT / "results_v6" / "stage1_final"))
    ap.add_argument("--out", type=Path, default=ROOT / "results_v10" / "analysis")
    ap.add_argument("--nboot", type=int, default=NBOOT)
    a = ap.parse_args()
    NBOOT = a.nboot
    out = a.out
    out.mkdir(parents=True, exist_ok=True)

    R = {
        "protocol": {
            "unit": "GT region x box condition",
            "label": "iou_full < 0.5",
            "solidity": "exact_discrete_raster_convex_hull (zero clipping)",
            "gbdt": "HistGradientBoosting max_iter=200 lr=0.05 max_leaf_nodes=15 min_samples_leaf=20 l2=1.0",
            "reg_gbdt": "HistGradientBoosting max_iter=150 lr=0.05 max_leaf_nodes=7 min_samples_leaf=50 l2=5.0",
            "logistic": "standardised, L2, C=0.5",
            "bootstrap": f"category-cluster percentile, {NBOOT} reps",
            "tiers": {k: v for k, v in FSETS.items()},
        }
    }

    d, ndup = load_tiers(a.tiers)
    SUITES = [x for x in SUITES if x in set(d.suite)]
    R["verification"] = {
        "rows": len(d),
        "duplicates_dropped": ndup,
        "solidity_bounds": d.attrs.get("solidity_bounds", {}),
        "images": {s: int(d.loc[d.suite == s, "id"].nunique()) for s in SUITES},
        "regions_per_condition": {
            s: {c: int(((d.suite == s) & (d.condition == c)).sum()) for c in CONDS} for s in SUITES
        },
        "categories": {s: int(d.loc[d.suite == s, "category"].nunique()) for s in SUITES},
    }
    dk, _ = load_tiers([a.ksdd2])
    R["verification"]["ksdd2"] = {"images": int(dk.id.nunique()), "rows": len(dk)}
    R["verification"]["ksdd2_solidity_bounds"] = dk.attrs.get("solidity_bounds", {})
    if a.audit and Path(a.audit).is_file():
        R["verification"]["solidity_recompute_audit"] = json.loads(Path(a.audit).read_text(encoding="utf-8"))

    preds = []
    # ---------------------------------------------------------------- 1. LOCO within dataset
    R["loco"] = {}
    for t in ["sam", "hq"]:
        F = target_frame(d, t)
        for s in SUITES:
            f = F[F.suite == s].reset_index(drop=True)
            y = (f.iou_full < 0.5).to_numpy()
            g = f.category.to_numpy()
            scores = {}
            for fs, feats in FSETS.items():
                if fs == "T1L":
                    pg, pl, pr = loco(f[feats].to_numpy(float), y, g, also_reg=True)
                    scores["T1L_gbdt"], scores["T1L_lr"], scores["T1L_reg_gbdt"] = pg, pl, pr
                    scores["T1L_ens"] = 0.5 * (pg + pl)
                else:
                    pg, pl = loco(f[feats].to_numpy(float), y, g)
                    scores[f"{fs}_gbdt"], scores[f"{fs}_lr"] = pg, pl
            for b in BASELINES:
                scores[b] = risk_of(f, b)

            res = {
                "n": len(f),
                "erroneous": float(y.mean()),
                "erroneous_iou_box_def": float((f.iou_box < 0.5).mean()),
                "scores": {},
            }
            for k, v in scores.items():
                res["scores"][k] = summary(y, v)
                res["scores"][k]["per_condition_auroc"] = {
                    c: auroc(y[f.condition == c], v[(f.condition == c).to_numpy()]) for c in CONDS
                }

            boot_keys = ["T1L_gbdt", "T1L_lr", "T1L_ens", "T1F_gbdt", "T2L_gbdt", "T2F_gbdt",
                         "T3L_gbdt", "T3F_gbdt", "conf", "stability", "inside_frac", "agree_tta"]

            def bfn(idx, boot_keys=boot_keys, y=y, scores=scores):
                o = {k: auroc(y[idx], scores[k][idx]) for k in boot_keys}
                for m in ["T1L_gbdt", "T1L_lr", "T1L_ens", "T1F_gbdt", "T2L_gbdt"]:
                    for base in ["conf", "stability", "inside_frac", "agree_tta"]:
                        o[f"{m}-{base}"] = o[m] - o[base]
                o["T2L_gbdt-T1L_gbdt"] = o["T2L_gbdt"] - o["T1L_gbdt"]
                o["T3L_gbdt-T2L_gbdt"] = o["T3L_gbdt"] - o["T2L_gbdt"]
                o["T1L_gbdt-T1F_gbdt"] = o["T1L_gbdt"] - o["T1F_gbdt"]
                for bb in BUDGETS:
                    o[f"T1L_gbdt_escape@{int(bb * 100)}"] = escape(y[idx], scores["T1L_gbdt"][idx], bb)
                    o[f"stability_escape@{int(bb * 100)}"] = escape(y[idx], scores["stability"][idx], bb)
                    o[f"conf_escape@{int(bb * 100)}"] = escape(y[idx], scores["conf"][idx], bb)
                return o

            res["ci"] = cluster_boot(g, bfn)
            R["loco"][f"{t}/{s}"] = res
            pf = f[["id", "suite", "category", "condition", "region", "iou_full", "iou_box", "gt_area_frac"]].copy()
            pf["target"] = t
            for k, v in scores.items():
                pf[k] = v
            preds.append(pf)
            print(f"LOCO {t}/{s}: T1L={res['scores']['T1L_gbdt']['auroc']:.3f} "
                  f"T1F={res['scores']['T1F_gbdt']['auroc']:.3f} T2L={res['scores']['T2L_gbdt']['auroc']:.3f} "
                  f"stab={res['scores']['stability']['auroc']:.3f} tta={res['scores']['agree_tta']['auroc']:.3f}", flush=True)

    P = pd.concat(preds, ignore_index=True)
    P.to_csv(out / "loco_predictions_v10.csv", index=False)

    # ---------------------------------------------------------------- 1b. Cross-dataset transfer + KSDD2
    R["transfer"] = {}
    plans = [
        ("MVTec_AD+Magnetic_Tile", ["MVTec_AD", "Magnetic_Tile"], "VisA"),
        ("MVTec_AD", ["MVTec_AD"], "VisA"),
        ("MVTec_AD+VisA", ["MVTec_AD", "VisA"], "Magnetic_Tile"),
        ("MVTec_AD+VisA+Magnetic_Tile", SUITES, "KSDD2"),
    ]
    for t in ["sam", "hq"]:
        F = target_frame(d, t)
        FK = target_frame(dk, t)
        for name, train, test in plans:
            tr = F[F.suite.isin(train)]
            te = (FK if test == "KSDD2" else F[F.suite == test]).reset_index(drop=True)
            ytr, yte = (tr.iou_full < 0.5).to_numpy(), (te.iou_full < 0.5).to_numpy()
            scores = {}
            for fs in ["T1L", "T1F", "T2L", "T2F", "T3L", "T3F"]:
                if fs == "T1L":
                    pg, pl, pr, _, _, _ = fit_predict(tr[FSETS[fs]].to_numpy(float), ytr, te[FSETS[fs]].to_numpy(float), also_reg=True)
                    scores["T1L_gbdt"], scores["T1L_lr"], scores["T1L_reg_gbdt"] = pg, pl, pr
                    scores["T1L_ens"] = 0.5 * (pg + pl)
                else:
                    pg, pl, _, _, _ = fit_predict(tr[FSETS[fs]].to_numpy(float), ytr, te[FSETS[fs]].to_numpy(float))
                    scores[f"{fs}_gbdt"], scores[f"{fs}_lr"] = pg, pl
            for b in ["conf", "stability", "inside_frac", "agree_tta"]:
                scores[b] = risk_of(te, b)
            res = {"n_test": len(te), "erroneous": float(yte.mean()), "scores": {k: summary(yte, v) for k, v in scores.items()}}
            for k, v in scores.items():
                res["scores"][k]["per_condition_auroc"] = {
                    c: auroc(yte[(te.condition == c).to_numpy()], v[(te.condition == c).to_numpy()]) for c in CONDS
                }
            groups = te.id.to_numpy() if test == "KSDD2" else te.category.to_numpy()
            boot_keys = ["T1L_gbdt", "T1L_lr", "T1L_ens", "T1F_gbdt", "T2L_gbdt", "T2F_gbdt",
                         "T3L_gbdt", "conf", "stability", "inside_frac", "agree_tta"]

            def bfn(idx, boot_keys=boot_keys, y=yte, scores=scores):
                o = {k: auroc(y[idx], scores[k][idx]) for k in boot_keys}
                for m in ["T1L_gbdt", "T1L_lr", "T1L_ens", "T1F_gbdt", "T2L_gbdt"]:
                    for base in ["conf", "stability", "inside_frac", "agree_tta"]:
                        o[f"{m}-{base}"] = o[m] - o[base]
                o["T2L_gbdt-T1L_gbdt"] = o["T2L_gbdt"] - o["T1L_gbdt"]
                o["T1L_gbdt-T1F_gbdt"] = o["T1L_gbdt"] - o["T1F_gbdt"]
                return o

            res["ci"] = cluster_boot(groups, bfn)
            res["ci_cluster"] = "image" if test == "KSDD2" else "category"
            R["transfer"][f"{t}/{name}->{test}"] = res
            if test == "KSDD2":
                pk = te[["id", "suite", "category", "condition", "region", "iou_full", "iou_box", "gt_area_frac"]].copy()
                pk["target"] = t
                for k, v in scores.items():
                    pk[k] = v
                pk.to_csv(out / f"ksdd2_predictions_{t}_v10.csv", index=False)
            print(f"Transfer {t} {name}->{test}: T1L={res['scores']['T1L_gbdt']['auroc']:.3f} "
                  f"T1L_lr={res['scores']['T1L_lr']['auroc']:.3f} T1L_ens={res['scores']['T1L_ens']['auroc']:.3f} "
                  f"T2L={res['scores']['T2L_gbdt']['auroc']:.3f} stab={res['scores']['stability']['auroc']:.3f}", flush=True)

    # ---------------------------------------------------------------- 2. Ablation across ALL 4 datasets + Permutation Importance
    GROUPS = {"geometry": GEOM, "native": NAT, "appearance": APP}
    R["ablation"] = {}
    for t in ["sam", "hq"]:
        F = target_frame(d, t)
        FK = target_frame(dk, t)
        for s in SUITES + ["KSDD2"]:
            if s == "KSDD2":
                tr = F
                te = FK.reset_index(drop=True)
                ytr, yte = (tr.iou_full < 0.5).to_numpy(), (te.iou_full < 0.5).to_numpy()
                res = {}
                for tag, cols in [("T1F", T1F), ("T1L_without_appearance", T1L)] + [
                    (f"only_{gn}", gf) for gn, gf in GROUPS.items()
                ] + [(f"without_{gn}", [x for x in T1F if x not in gf]) for gn, gf in GROUPS.items()]:
                    pg, pl, _, _, _ = fit_predict(tr[cols].to_numpy(float), ytr, te[cols].to_numpy(float))
                    res[tag] = summary(yte, pg)
                    res[f"{tag}_lr"] = summary(yte, pl)
                R["ablation"][f"{t}/KSDD2"] = res
            else:
                f = F[F.suite == s].reset_index(drop=True)
                y = (f.iou_full < 0.5).to_numpy()
                g = f.category.to_numpy()
                res = {}
                for tag, cols in [("T1F", T1F), ("T1L_without_appearance", T1L)] + [
                    (f"only_{gn}", gf) for gn, gf in GROUPS.items()
                ] + [(f"without_{gn}", [x for x in T1F if x not in gf]) for gn, gf in GROUPS.items()]:
                    pg, pl = loco(f[cols].to_numpy(float), y, g)
                    res[tag] = summary(y, pg)
                    res[f"{tag}_lr"] = summary(y, pl)
                R["ablation"][f"{t}/{s}"] = res

    R["perm_importance"] = {}
    for t in ["sam", "hq"]:
        F = target_frame(d, t)
        FK = target_frame(dk, t)
        xtr, xte = impute(F[T1L].to_numpy(float), FK[T1L].to_numpy(float))
        ytr, yte = (F.iou_full < 0.5).to_numpy(), (FK.iou_full < 0.5).to_numpy()
        gb, lr = make_models()
        gb.fit(xtr, ytr)
        lr.fit(xtr, ytr)
        pi_gb = permutation_importance(gb, xte, yte, n_repeats=10, scoring="roc_auc", random_state=0)
        pi_lr = permutation_importance(lr, xte, yte, n_repeats=10, scoring="roc_auc", random_state=0)
        R["perm_importance"][f"{t}/KSDD2"] = {
            "gbdt": {feat: {"mean": float(pi_gb.importances_mean[i]), "std": float(pi_gb.importances_std[i])} for i, feat in enumerate(T1L)},
            "lr": {feat: {"mean": float(pi_lr.importances_mean[i]), "std": float(pi_lr.importances_std[i])} for i, feat in enumerate(T1L)},
        }
        for s in ["MVTec_AD", "VisA"]:
            f = F[F.suite == s].reset_index(drop=True)
            y = (f.iou_full < 0.5).to_numpy()
            g = f.category.to_numpy()
            X = f[T1L].to_numpy(float)
            fold_imp = []
            for gg in np.unique(g):
                te = g == gg
                x_tr, x_te = impute(X[~te], X[te])
                if len(np.unique(y[te])) < 2:
                    continue
                gb_f, _ = make_models()
                gb_f.fit(x_tr, y[~te])
                pi_f = permutation_importance(gb_f, x_te, y[te], n_repeats=10, scoring="roc_auc", random_state=0)
                fold_imp.append(pi_f.importances_mean)
            arr = np.mean(fold_imp, axis=0)
            arr_sd = np.std(fold_imp, axis=0)
            R["perm_importance"][f"{t}/{s}"] = {
                "gbdt": {feat: {"mean": float(arr[i]), "std": float(arr_sd[i])} for i, feat in enumerate(T1L)}
            }

    R["feature_shift_ksdd2"] = {}
    for t in ["sam", "hq"]:
        F = target_frame(d, t)
        FK = target_frame(dk, t)
        shift = {}
        for feat in T1L + ["agree_tta"]:
            v_tr = F[feat].to_numpy(float)
            v_te = FK[feat].to_numpy(float)
            shift[feat] = {
                "train_q25": float(np.nanpercentile(v_tr, 25)),
                "train_med": float(np.nanpercentile(v_tr, 50)),
                "train_q75": float(np.nanpercentile(v_tr, 75)),
                "ksdd2_q25": float(np.nanpercentile(v_te, 25)),
                "ksdd2_med": float(np.nanpercentile(v_te, 50)),
                "ksdd2_q75": float(np.nanpercentile(v_te, 75)),
            }
        R["feature_shift_ksdd2"][t] = shift

    R["high_budget_diag"] = {}
    for t in ["sam", "hq"]:
        sub = P[P.target == t].reset_index(drop=True)
        y = (sub.iou_full < 0.5).to_numpy()
        diag = {}
        for sc in ["T1L_gbdt", "stability", "conf"]:
            risk = sub[sc].to_numpy(float)
            order = np.argsort(risk, kind="stable")
            n = len(sub)
            dec = {}
            for pct in [10, 20, 30]:
                k = int(round((pct / 100.0) * n))
                dec[f"lowest_{pct}pct"] = {
                    "erroneous": float(y[order[:k]].mean()),
                    "mean_iou": float(sub.iou_full.to_numpy()[order[:k]].mean()),
                    "mean_gt_area_frac": float(sub.gt_area_frac.to_numpy()[order[:k]].mean()),
                }
            diag[sc] = dec
        R["high_budget_diag"][t] = diag

    # ---------------------------------------------------------------- 3. Calibration across mixed box conditions
    R["calibration"] = {}
    for t in ["sam", "hq"]:
        F = target_frame(d, t)
        for s in SUITES:
            f = F[F.suite == s].reset_index(drop=True)
            y = (f.iou_full < 0.5).to_numpy()
            g, c = f.category.to_numpy(), f.condition.to_numpy()
            sub = P[(P.target == t) & (P.suite == s)].reset_index(drop=True)
            assert (sub.id.to_numpy() == f.id.to_numpy()).all()
            variants = {
                "pooled_T1L": sub["T1L_gbdt"].to_numpy(),
                "pooled_T1Lbox": sub["T1Lbox_gbdt"].to_numpy(),
                "pooled_T1F": sub["T1F_gbdt"].to_numpy(),
                "pooled_T2L": sub["T2L_gbdt"].to_numpy(),
            }
            variants["per_condition_models_T1L"] = loco_per_condition(f, FSETS["T1L"], y, g, c)
            rn = np.zeros(len(y))
            for cc in CONDS:
                m = c == cc
                rn[m] = rankdata(variants["pooled_T1L"][m]) / m.sum()
            variants["pooled_T1L_rank_within_condition"] = rn
            iso = np.full(len(y), np.nan)
            base = variants["pooled_T1L"]
            for gg in np.unique(g):
                te = g == gg
                for cc in CONDS:
                    trm, tem = (~te) & (c == cc), te & (c == cc)
                    if tem.sum() == 0 or len(np.unique(y[trm])) < 2:
                        continue
                    ir = IsotonicRegression(out_of_bounds="clip").fit(base[trm], y[trm])
                    iso[tem] = ir.predict(base[tem]) + 1e-6 * base[tem]
            variants["pooled_T1L_isotonic_per_condition"] = iso

            res = {"base_rate_per_condition": {cc: float(y[c == cc].mean()) for cc in CONDS}, "variants": {}}
            for k, v in variants.items():
                Ptot, Ntot = y.sum(), (~y).sum()
                within_num, within_den = 0.0, 0.0
                per = {}
                for cc in CONDS:
                    m = c == cc
                    pc, nc = (y & m).sum(), ((~y) & m).sum()
                    ac = auroc(y[m], v[m])
                    per[cc] = ac
                    within_num += ac * pc * nc
                    within_den += pc * nc
                pooled = auroc(y, v)
                cross = (pooled * Ptot * Ntot - within_num) / (Ptot * Ntot - within_den)
                res["variants"][k] = {
                    "pooled_auroc": pooled,
                    "within_condition_pairs_auroc": within_num / within_den,
                    "cross_condition_pairs_auroc": float(cross),
                    "per_condition_auroc": per,
                    **{f"escape@{int(b * 100)}": escape(y, v, b) for b in BUDGETS},
                    "mean_score_per_condition": {cc: float(np.nanmean(v[c == cc])) for cc in CONDS},
                }
            R["calibration"][f"{t}/{s}"] = res

    # ---------------------------------------------------------------- 4. Segmentation & reconciliation
    seg = {}
    base_m = {
        "sam_box": "sam_iou", "sam_centre_click": "sam_click_iou", "sam_multimask": "sam_mm_iou",
        "sam_oracle1": "sam_oracle1_iou", "sam_oracle2": "sam_oracle2_iou", "sam_oracle3": "sam_oracle3_iou",
        "hq_box": "hq_iou", "hq_centre_click": "hq_click_iou", "hq_multimask": "hq_mm_iou",
        "hq_oracle1": "hq_oracle1_iou", "hq_oracle2": "hq_oracle2_iou", "hq_oracle3": "hq_oracle3_iou",
        "lite": "lite_iou",
    }
    meth = {k: v + "_full" for k, v in base_m.items()}
    meth_box = {k: v + "_box" for k, v in base_m.items()}
    D = d.copy()
    if a.stage1 and Path(a.stage1).exists():
        s1 = pd.read_csv(Path(a.stage1) / "per_region.csv")
        for mname, col in [("sam_box", "sam_iou_box"), ("hq_sam_box", "hq_iou_box"), ("sam_box_click", "sam_click_iou_box")]:
            sm = s1[s1.method == mname][["id", "condition", "region", "region_iou"]]
            chk = d.merge(sm, on=["id", "condition", "region"])
            R["verification"][f"stage1_{mname}_region_iou_vs_{col}_maxabs"] = float((chk[col] - chk.region_iou).abs().max())
            R["verification"][f"stage1_{mname}_matched"] = int(len(chk))
    if a.litepaper and all(Path(p).exists() for p in a.litepaper):
        lp = pd.concat([pd.read_csv(Path(p) / "per_region.csv") for p in a.litepaper], ignore_index=True)
        lp = lp.drop_duplicates(["id", "condition", "region"], keep="last")
        chk = d.merge(lp, on=["id", "condition", "region"])
        R["verification"]["v6_lite_region_iou_vs_lite_iou_box_maxabs"] = float((chk.lite_iou_box - chk.region_iou).abs().max())
        R["verification"]["v6_lite_matched"] = int(len(chk))

    R["segmentation_iou_box_definition"] = {}
    for s in SUITES:
        for cc in CONDS:
            f = D[(D.suite == s) & (D.condition == cc)]
            R["segmentation_iou_box_definition"][f"{s}/{cc}"] = {
                mname: {
                    "macro_mean_iou": float(f.groupby("category")[col].mean().mean()),
                    "share_below_0.5": float((f[col] < 0.5).mean()),
                }
                for mname, col in meth_box.items() if col in f
            }

    for s in SUITES:
        for cc in CONDS:
            f = D[(D.suite == s) & (D.condition == cc)]
            row = {}
            for mname, col in meth.items():
                if col not in f:
                    continue
                v = f[col].to_numpy(float)
                cm = f.groupby("category")[col].mean()
                cm_vals = cm.to_numpy(float)
                rng_ci = np.random.default_rng(2026)
                draws = cm_vals[rng_ci.integers(0, len(cm_vals), size=(min(NBOOT, 10000), len(cm_vals)))].mean(axis=1)
                ci = (float(np.nanpercentile(draws, 2.5)), float(np.nanpercentile(draws, 97.5)))
                row[mname] = {
                    "macro_mean_iou": float(cm.mean()),
                    "ci": ci,
                    "region_mean_iou": float(np.nanmean(v)),
                    "share_below_0.5": float(np.mean(v < 0.5)),
                    "n": int(len(v)),
                }
            tests = {}
            pairs = [
                ("hq_box", "sam_box"), ("sam_centre_click", "sam_box"), ("hq_centre_click", "hq_box"),
                ("sam_oracle1", "sam_centre_click"), ("hq_oracle1", "hq_centre_click"),
                ("hq_oracle3", "hq_box"), ("lite", "sam_box"), ("hq_box", "lite"), ("sam_centre_click", "lite"),
            ]
            pv = []
            for x, yname in pairs:
                cm = f.groupby("category")[[meth[x], meth[yname]]].mean()
                diff = (cm[meth[x]] - cm[meth[yname]]).to_numpy()
                try:
                    p = float(wilcoxon(diff).pvalue) if np.any(diff != 0) else 1.0
                except ValueError:
                    p = 1.0
                tests[f"{x}-{yname}"] = {
                    "macro_diff": float(diff.mean()),
                    "cats_better": int((diff > 0).sum()),
                    "n_cats": int(len(diff)),
                    "p": p,
                }
                pv.append((f"{x}-{yname}", p))
            order = sorted(pv, key=lambda z: z[1])
            m_ = len(order)
            running = 0.0
            for i, (k, p) in enumerate(order):
                running = max(running, min(1.0, (m_ - i) * p))
                tests[k]["p_holm"] = running
            seg[f"{s}/{cc}"] = {"methods": row, "tests": tests}

    for cc in CONDS:
        f = dk[dk.condition == cc]
        ids = f.id.to_numpy()
        row = {}
        for mname, col in meth.items():
            if col not in f:
                continue
            v = f[col].to_numpy(float)
            ci = cluster_boot(ids, lambda idx, v=v: {"m": float(np.mean(v[idx]))}, nboot=2000)["m"]
            row[mname] = {
                "region_mean_iou": float(np.mean(v)),
                "ci_image_boot": ci,
                "share_below_0.5": float(np.mean(v < 0.5)),
                "n": int(len(v)),
            }
        seg[f"KSDD2/{cc}"] = {"methods": row}
    R["segmentation"] = seg

    # ---------------------------------------------------------------- 5. Size bins, thresholds, Magnetic Tile details
    R["size"] = {}
    edges = [0, 0.001, 0.005, 0.02, 1.0]
    for t in ["sam", "hq"]:
        sub = P[P.target == t]
        y = (sub.iou_full < 0.5).to_numpy()
        bins = pd.cut(sub.gt_area_frac, edges, include_lowest=True, labels=["<0.1%", "0.1-0.5%", "0.5-2%", ">2%"])
        R["size"][t] = {
            str(bl): {
                "n": int((bins == bl).sum()),
                "erroneous": float(y[(bins == bl).to_numpy()].mean()),
                "auroc_T1L": auroc(y[(bins == bl).to_numpy()], sub.T1L_gbdt.to_numpy()[(bins == bl).to_numpy()]),
                "auroc_T1F": auroc(y[(bins == bl).to_numpy()], sub.T1F_gbdt.to_numpy()[(bins == bl).to_numpy()]),
                "auroc_T2L": auroc(y[(bins == bl).to_numpy()], sub.T2L_gbdt.to_numpy()[(bins == bl).to_numpy()]),
                "auroc_stability": auroc(y[(bins == bl).to_numpy()], sub.stability.to_numpy()[(bins == bl).to_numpy()]),
                "auroc_conf": auroc(y[(bins == bl).to_numpy()], sub.conf.to_numpy()[(bins == bl).to_numpy()]),
            }
            for bl in bins.cat.categories
        }

    R["thresholds"] = {}
    for t in ["sam", "hq"]:
        F = target_frame(d, t)
        for thr in [0.3, 0.5, 0.7]:
            for s in SUITES:
                f = F[F.suite == s].reset_index(drop=True)
                y = (f.iou_full < thr).to_numpy()
                pg_l, _ = loco(f[T1L].to_numpy(float), y, f.category.to_numpy())
                pg_f, _ = loco(f[T1F].to_numpy(float), y, f.category.to_numpy())
                R["thresholds"][f"{t}/{s}/{thr}"] = {
                    "erroneous": float(y.mean()),
                    "auroc_T1L": auroc(y, pg_l),
                    "auroc_T1F": auroc(y, pg_f),
                    "auroc_conf": auroc(y, risk_of(f, "conf")),
                    "auroc_stability": auroc(y, risk_of(f, "stability")),
                }

    mt = {}
    for t in ["sam", "hq"]:
        sub = P[(P.target == t) & (P.suite == "Magnetic_Tile")]
        y = (sub.iou_full < 0.5).to_numpy()
        mt[t] = {
            "per_category": {
                cat: {
                    "n": int((sub.category == cat).sum()),
                    "erroneous": float(y[(sub.category == cat).to_numpy()].mean()),
                    "auroc_T1L": auroc(y[(sub.category == cat).to_numpy()], sub.T1L_gbdt.to_numpy()[(sub.category == cat).to_numpy()]),
                    "auroc_T1F": auroc(y[(sub.category == cat).to_numpy()], sub.T1F_gbdt.to_numpy()[(sub.category == cat).to_numpy()]),
                    "auroc_conf": auroc(y[(sub.category == cat).to_numpy()], sub.conf.to_numpy()[(sub.category == cat).to_numpy()]),
                    "auroc_stability": auroc(y[(sub.category == cat).to_numpy()], sub.stability.to_numpy()[(sub.category == cat).to_numpy()]),
                }
                for cat in sorted(sub.category.unique())
            }
        }
        F = target_frame(d, t)
        mt[t]["feature_medians"] = {
            s: {k: float(F.loc[F.suite == s, k].median()) for k in ["lab_contrast", "sal_enrich", "sal_f1", "edge_ratio", "conf", "stability", "gt_area_frac"]}
            for s in SUITES
        }
    R["magnetic_tile"] = mt

    # ---------------------------------------------------------------- 6. Equal-quality & stratified cost model
    cost_regimes = {}
    for regime_name, cond_fn in [
        ("pooled", None),
        ("tight_pad10", lambda df: df["condition"] == "pad10"),
        ("coarse_pad50_jitter", lambda df: df["condition"].isin(["pad50", "jitter"])),
    ]:
        cost_regimes[regime_name] = {}
        for t in ["sam", "hq"]:
            sub = P[P.target == t].reset_index(drop=True)
            filt = cond_fn(sub) if cond_fn is not None else None
            cost_regimes[regime_name][t] = compute_cost_block(sub, d, t, mask_filter=filt)
    R["cost_v10"] = cost_regimes

    (out / "v10_results.json").write_text(json.dumps(R, indent=1, default=float), encoding="utf-8")
    print("saved", out / "v10_results.json")


if __name__ == "__main__":
    main()
