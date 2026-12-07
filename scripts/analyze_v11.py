"""PaperV11 Step 1: Statistical, calibration (ECE/Brier), classifier-ablation, and cost analysis.

Extends analyze_v10.py on the exact-discrete-raster-solidity tier tables
(results_v10/tiers/tiers_main.csv and results_v10/tiers/tiers_ksdd2.csv) while
preserving every V10 key bit-for-bit and adding:
  1. prob_calibration: 10-bin ECE, Brier score, reliability bin statistics, and
     10,000-replicate cluster-bootstrap 95% CIs across MVTec AD, VisA, Magnetic Tile,
     pooled_main, and untouched external KSDD2 (plus ECE/Brier inside R["calibration"]).
  2. classifier_ablation: 4 classifier families (GBDT, LR, Random Forest, MLP) on
     the exact 7-feature T1-L set across all 4 benchmarks.

Usage (repo root):
  .venv/Scripts/python.exe -I scripts/analyze_v11.py --out results_v11/analysis
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import analyze_v10 as av10  # noqa: E402


def brier_score(y, p) -> float:
    y, p = av10._fin(y, p)
    if len(y) == 0:
        return float("nan")
    p = np.clip(np.asarray(p, float), 0.0, 1.0)
    return float(np.mean((p - np.asarray(y, float)) ** 2))


def ece_score(y, p, n_bins: int = 10) -> float:
    y, p = av10._fin(y, p)
    n = len(y)
    if n == 0:
        return float("nan")
    p = np.clip(np.asarray(p, float), 0.0, 1.0)
    y = np.asarray(y, float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        if b == n_bins - 1:
            m = (p >= edges[b]) & (p <= edges[b + 1])
        else:
            m = (p >= edges[b]) & (p < edges[b + 1])
        cnt = int(m.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(y[m].mean()) - float(p[m].mean()))
    return float(ece)


def reliability_bins(y, p, n_bins: int = 10) -> dict:
    y, p = av10._fin(y, p)
    p = np.clip(np.asarray(p, float), 0.0, 1.0)
    y = np.asarray(y, float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    mean_pred, frac_pos, count = [], [], []
    for b in range(n_bins):
        if b == n_bins - 1:
            m = (p >= edges[b]) & (p <= edges[b + 1])
        else:
            m = (p >= edges[b]) & (p < edges[b + 1])
        cnt = int(m.sum())
        count.append(cnt)
        if cnt > 0:
            mean_pred.append(float(p[m].mean()))
            frac_pos.append(float(y[m].mean()))
        else:
            mean_pred.append(None)
            frac_pos.append(None)
    return {
        "bin_edges": [float(x) for x in edges],
        "mean_pred": mean_pred,
        "frac_pos": frac_pos,
        "count": count,
    }


def _prob_summary(y, p, n_bins: int = 10) -> dict:
    y_fin, p_fin = av10._fin(y, p)
    p_clip = np.clip(np.asarray(p_fin, float), 0.0, 1.0)
    return {
        "n": int(len(y_fin)),
        "erroneous": float(np.mean(y_fin)),
        "mean_pred": float(np.mean(p_clip)),
        "brier": brier_score(y_fin, p_clip),
        "ece": ece_score(y_fin, p_clip, n_bins=n_bins),
        "auroc": av10.auroc(y_fin, p_clip),
        "reliability": reliability_bins(y_fin, p_clip, n_bins=n_bins),
    }


def compute_calibration_block(d: pd.DataFrame, P: pd.DataFrame, suites: list[str]) -> dict:
    """Compute mixed-condition calibration table (within/cross AUROC + Brier & ECE)."""
    cal_out = {}
    prob_keys = {
        "pooled_T1L", "pooled_T1Lbox", "pooled_T1F", "pooled_T2L",
        "per_condition_models_T1L", "pooled_T1L_isotonic_per_condition",
        "native_risk", "stab_risk",
    }
    for t in ["sam", "hq"]:
        F = av10.target_frame(d, t)
        P_t = P[P.target == t].reset_index(drop=True)
        for s in suites:
            f = F[F.suite == s].reset_index(drop=True)
            sub = P_t[P_t.suite == s][["id", "condition", "region", "T1L_gbdt", "T1Lbox_gbdt", "T1F_gbdt", "T2L_gbdt"]]
            m_df = f.merge(sub, on=["id", "condition", "region"], how="inner", validate="one_to_one")
            assert len(m_df) == len(f) == len(sub)
            y = (m_df.iou_full < 0.5).to_numpy()
            g, c = m_df.category.to_numpy(), m_df.condition.to_numpy()
            variants = {
                "pooled_T1L": m_df["T1L_gbdt"].to_numpy(),
                "pooled_T1Lbox": m_df["T1Lbox_gbdt"].to_numpy(),
                "pooled_T1F": m_df["T1F_gbdt"].to_numpy(),
                "pooled_T2L": m_df["T2L_gbdt"].to_numpy(),
            }
            variants["per_condition_models_T1L"] = av10.loco_per_condition(m_df, av10.FSETS["T1L"], y, g, c)
            rn = np.zeros(len(y))
            for cc in av10.CONDS:
                m = c == cc
                rn[m] = rankdata(variants["pooled_T1L"][m]) / m.sum()
            variants["pooled_T1L_rank_within_condition"] = rn
            iso = np.full(len(y), np.nan)
            base = variants["pooled_T1L"]
            for gg in np.unique(g):
                te = g == gg
                for cc in av10.CONDS:
                    trm, tem = (~te) & (c == cc), te & (c == cc)
                    if tem.sum() == 0 or len(np.unique(y[trm])) < 2:
                        continue
                    ir = IsotonicRegression(out_of_bounds="clip").fit(base[trm], y[trm])
                    iso[tem] = ir.predict(base[tem]) + 1e-6 * base[tem]
            variants["pooled_T1L_isotonic_per_condition"] = iso
            variants["native_risk"] = np.clip(1.0 - np.nan_to_num(m_df["conf"].to_numpy(float), nan=0.0), 0.0, 1.0)
            variants["stab_risk"] = np.clip(1.0 - np.nan_to_num(m_df["stability"].to_numpy(float), nan=0.0), 0.0, 1.0)

            res = {"base_rate_per_condition": {cc: float(y[c == cc].mean()) for cc in av10.CONDS}, "variants": {}}
            for k, v in variants.items():
                Ptot, Ntot = y.sum(), (~y).sum()
                within_num, within_den = 0.0, 0.0
                per = {}
                for cc in av10.CONDS:
                    m = c == cc
                    pc, nc = (y & m).sum(), ((~y) & m).sum()
                    ac = av10.auroc(y[m], v[m])
                    per[cc] = ac
                    within_num += ac * pc * nc
                    within_den += pc * nc
                pooled = av10.auroc(y, v)
                cross = (pooled * Ptot * Ntot - within_num) / (Ptot * Ntot - within_den)
                vrec = {
                    "pooled_auroc": pooled,
                    "within_condition_pairs_auroc": within_num / within_den,
                    "cross_condition_pairs_auroc": float(cross),
                    "per_condition_auroc": per,
                    **{f"escape@{int(b * 100)}": av10.escape(y, v, b) for b in av10.BUDGETS},
                    "mean_score_per_condition": {cc: float(np.nanmean(v[c == cc])) for cc in av10.CONDS},
                }
                if k in prob_keys:
                    vrec["brier"] = brier_score(y, v)
                    vrec["ece"] = ece_score(y, v, n_bins=10)
                res["variants"][k] = vrec
            cal_out[f"{t}/{s}"] = res
    return cal_out


def compute_prob_calibration(d: pd.DataFrame, dk: pd.DataFrame, P: pd.DataFrame, PK: dict[str, pd.DataFrame], nboot: int) -> dict:
    """Compute ECE, Brier score, reliability curves, and cluster-bootstrap CIs."""
    out = {}
    models = ["native_risk", "stab_risk", "T1L_gbdt", "T1L_lr", "T1L_ens", "T1L_reg_gbdt"]

    for t in ["sam", "hq"]:
        F = av10.target_frame(d, t)
        FK = av10.target_frame(dk, t)
        P_t = P[P.target == t].reset_index(drop=True)
        PK_t = PK[t].reset_index(drop=True)

        M = P_t.merge(
            F[["id", "condition", "region", "conf", "stability"]],
            on=["id", "condition", "region"],
            how="inner",
            validate="one_to_one",
            suffixes=("_risk", "_raw"),
        )
        MK = PK_t.merge(
            FK[["id", "condition", "region", "conf", "stability"]],
            on=["id", "condition", "region"],
            how="inner",
            validate="one_to_one",
            suffixes=("_risk", "_raw"),
        )
        assert len(M) == len(P_t) == len(F), f"Alignment mismatch on {t} main: {len(M)} vs {len(P_t)} vs {len(F)}"
        assert len(MK) == len(PK_t) == len(FK), f"Alignment mismatch on {t} KSDD2: {len(MK)} vs {len(PK_t)} vs {len(FK)}"

        datasets = []
        for s in av10.SUITES:
            sub_m = M[M.suite == s].reset_index(drop=True)
            datasets.append((s, sub_m, sub_m["category"].to_numpy()))
        datasets.append((
            "pooled_main",
            M.reset_index(drop=True),
            (M["suite"].astype(str) + "/" + M["category"].astype(str)).to_numpy(),
        ))
        datasets.append((
            "KSDD2",
            MK.reset_index(drop=True),
            MK["id"].to_numpy(),
        ))

        for ds_name, m_sub, groups in datasets:
            y = (m_sub.iou_full < 0.5).to_numpy()
            probs = {
                "native_risk": np.clip(1.0 - np.nan_to_num(m_sub["conf_raw"].to_numpy(float), nan=0.0), 0.0, 1.0),
                "stab_risk": np.clip(1.0 - np.nan_to_num(m_sub["stability_raw"].to_numpy(float), nan=0.0), 0.0, 1.0),
                "T1L_gbdt": np.clip(m_sub["T1L_gbdt"].to_numpy(float), 0.0, 1.0),
                "T1L_lr": np.clip(m_sub["T1L_lr"].to_numpy(float), 0.0, 1.0),
                "T1L_ens": np.clip(m_sub["T1L_ens"].to_numpy(float), 0.0, 1.0),
                "T1L_reg_gbdt": np.clip(m_sub["T1L_reg_gbdt"].to_numpy(float), 0.0, 1.0),
            }
            metrics = {mname: _prob_summary(y, probs[mname], n_bins=10) for mname in models}

            def bfn(idx, y=y, probs=probs):
                res = {}
                for mn in ("native_risk", "stab_risk", "T1L_gbdt", "T1L_lr", "T1L_ens", "T1L_reg_gbdt"):
                    res[f"ece_{mn}"] = ece_score(y[idx], probs[mn][idx], n_bins=10)
                    res[f"brier_{mn}"] = brier_score(y[idx], probs[mn][idx])
                for mn in ("T1L_gbdt", "T1L_lr", "T1L_ens", "T1L_reg_gbdt"):
                    res[f"ece_{mn}-native_risk"] = res[f"ece_{mn}"] - res["ece_native_risk"]
                    res[f"brier_{mn}-native_risk"] = res[f"brier_{mn}"] - res["brier_native_risk"]
                    res[f"ece_{mn}-stab_risk"] = res[f"ece_{mn}"] - res["ece_stab_risk"]
                    res[f"brier_{mn}-stab_risk"] = res[f"brier_{mn}"] - res["brier_stab_risk"]
                return res

            cis = av10.cluster_boot(groups, bfn, nboot=nboot)
            out[f"{t}/{ds_name}"] = {
                "n": int(len(y)),
                "erroneous": float(y.mean()),
                "ci_cluster": "image" if ds_name == "KSDD2" else ("suite_category" if ds_name == "pooled_main" else "category"),
                "models": metrics,
                "ci": cis,
            }
            print(
                f"ProbCalib {t}/{ds_name}: "
                f"ECE native={metrics['native_risk']['ece']:.3f} stab={metrics['stab_risk']['ece']:.3f} "
                f"T1L_gbdt={metrics['T1L_gbdt']['ece']:.3f} T1L_lr={metrics['T1L_lr']['ece']:.3f} | "
                f"Brier native={metrics['native_risk']['brier']:.3f} T1L_gbdt={metrics['T1L_gbdt']['brier']:.3f}",
                flush=True,
            )
    return out


def _fit_predict_family(family: str, Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray) -> np.ndarray:
    xtr, xte = av10.impute(Xtr, Xte)
    if family == "gbdt":
        clf, _ = av10.make_models()
    elif family == "lr":
        _, clf = av10.make_models()
    elif family == "rf":
        clf = RandomForestClassifier(
            n_estimators=200, max_depth=10, min_samples_leaf=20, random_state=0, n_jobs=-1
        )
    elif family == "mlp":
        clf = make_pipeline(
            StandardScaler(),
            MLPClassifier(hidden_layer_sizes=(32, 16), alpha=1e-2, max_iter=300, early_stopping=True, random_state=0),
        )
    else:
        raise ValueError(f"Unknown family: {family}")
    clf.fit(xtr, ytr)
    return np.clip(clf.predict_proba(xte)[:, 1], 0.0, 1.0)


def compute_classifier_ablation(d: pd.DataFrame, dk: pd.DataFrame) -> dict:
    """Evaluate 4 classifier families (GBDT, LR, RF, MLP) on 7-feature T1-L across all 4 benchmarks."""
    families = ["gbdt", "lr", "rf", "mlp"]
    out = {}
    for t in ["sam", "hq"]:
        F = av10.target_frame(d, t)
        FK = av10.target_frame(dk, t)
        for s in av10.SUITES + ["KSDD2"]:
            if s == "KSDD2":
                Xtr = F[av10.T1L].to_numpy(float)
                ytr = (F.iou_full < 0.5).to_numpy()
                Xte = FK[av10.T1L].to_numpy(float)
                yte = (FK.iou_full < 0.5).to_numpy()
                res = {"eval": "All-3 -> KSDD2", "n": int(len(yte)), "erroneous": float(yte.mean()), "families": {}}
                for fam in families:
                    p = _fit_predict_family(fam, Xtr, ytr, Xte)
                    sdict = av10.summary(yte, p)
                    sdict["brier"] = brier_score(yte, p)
                    sdict["ece"] = ece_score(yte, p, n_bins=10)
                    res["families"][fam] = sdict
            else:
                f = F[F.suite == s].reset_index(drop=True)
                X = f[av10.T1L].to_numpy(float)
                y = (f.iou_full < 0.5).to_numpy()
                g = f.category.to_numpy()
                res = {"eval": "LOCO", "n": int(len(y)), "erroneous": float(y.mean()), "families": {}}
                for fam in families:
                    p = np.full(len(y), np.nan)
                    for gg in np.unique(g):
                        te = g == gg
                        if len(np.unique(y[~te])) < 2:
                            continue
                        p[te] = _fit_predict_family(fam, X[~te], y[~te], X[te])
                    sdict = av10.summary(y, p)
                    sdict["brier"] = brier_score(y, p)
                    sdict["ece"] = ece_score(y, p, n_bins=10)
                    res["families"][fam] = sdict
            out[f"{t}/{s}"] = res
            fams = res["families"]
            print(
                f"ClfAbl {t}/{s}: "
                + " ".join(f"{fm}={fams[fm]['auroc']:.3f}" for fm in families),
                flush=True,
            )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiers", nargs="+", default=[str(ROOT / "results_v10" / "tiers" / "tiers_main.csv")])
    ap.add_argument("--ksdd2", default=str(ROOT / "results_v10" / "tiers" / "tiers_ksdd2.csv"))
    ap.add_argument("--audit", default=str(ROOT / "results_v10" / "tiers" / "solidity_recompute_audit.json"))
    ap.add_argument("--litepaper", nargs="*", default=[
        str(ROOT / "results_v6" / "stage1_litepaper" / "s0"),
        str(ROOT / "results_v6" / "stage1_litepaper" / "s1"),
    ])
    ap.add_argument("--stage1", default=str(ROOT / "results_v6" / "stage1_final"))
    ap.add_argument("--out", type=Path, default=ROOT / "results_v11" / "analysis")
    ap.add_argument("--nboot", type=int, default=10000)
    ap.add_argument("--from-v10", action="store_true", help="Reuse verified v10_results.json + V11 prediction CSVs and compute calibration/ablation")
    a = ap.parse_args()

    av10.NBOOT = a.nboot
    out = a.out
    out.mkdir(parents=True, exist_ok=True)

    d, ndup = av10.load_tiers(a.tiers)
    SUITES = [x for x in av10.SUITES if x in set(d.suite)]
    av10.SUITES = SUITES
    dk, _ = av10.load_tiers([a.ksdd2])

    if a.from_v10:
        v10_path = ROOT / "results_v10" / "analysis" / "v10_results.json"
        R = json.loads(v10_path.read_text(encoding="utf-8"))
        assert len(d) == R["verification"]["rows"] == 14948 and ndup == 0
        assert len(dk) == R["verification"]["ksdd2"]["rows"] == 1536
        R["protocol"]["rf"] = "RandomForest n_estimators=200 max_depth=10 min_samples_leaf=20 random_state=0"
        R["protocol"]["mlp"] = "standardised MLP hidden=(32,16) alpha=1e-2 max_iter=300 early_stopping=True random_state=0"
        P = pd.read_csv(out / "loco_predictions_v11.csv")
        PK = {
            "sam": pd.read_csv(out / "ksdd2_predictions_sam_v11.csv"),
            "hq": pd.read_csv(out / "ksdd2_predictions_hq_v11.csv"),
        }
        R["calibration"] = compute_calibration_block(d, P, SUITES)
        R["prob_calibration"] = compute_prob_calibration(d, dk, P, PK, nboot=av10.NBOOT)
        R["classifier_ablation"] = compute_classifier_ablation(d, dk)
        (out / "v11_results.json").write_text(json.dumps(R, indent=1, default=float), encoding="utf-8")
        print("saved (from-v10)", out / "v11_results.json", flush=True)
        return

    R = {
        "protocol": {
            "unit": "GT region x box condition",
            "label": "iou_full < 0.5",
            "solidity": "exact_discrete_raster_convex_hull (zero clipping)",
            "gbdt": "HistGradientBoosting max_iter=200 lr=0.05 max_leaf_nodes=15 min_samples_leaf=20 l2=1.0",
            "reg_gbdt": "HistGradientBoosting max_iter=150 lr=0.05 max_leaf_nodes=7 min_samples_leaf=50 l2=5.0",
            "logistic": "standardised, L2, C=0.5",
            "rf": "RandomForest n_estimators=200 max_depth=10 min_samples_leaf=20 random_state=0",
            "mlp": "standardised MLP hidden=(32,16) alpha=1e-2 max_iter=300 early_stopping=True random_state=0",
            "bootstrap": f"category-cluster percentile, {av10.NBOOT} reps",
            "tiers": {k: v for k, v in av10.FSETS.items()},
        }
    }

    R["verification"] = {
        "rows": len(d),
        "duplicates_dropped": ndup,
        "solidity_bounds": d.attrs.get("solidity_bounds", {}),
        "images": {s: int(d.loc[d.suite == s, "id"].nunique()) for s in SUITES},
        "regions_per_condition": {
            s: {c: int(((d.suite == s) & (d.condition == c)).sum()) for c in av10.CONDS} for s in SUITES
        },
        "categories": {s: int(d.loc[d.suite == s, "category"].nunique()) for s in SUITES},
    }
    R["verification"]["ksdd2"] = {"images": int(dk.id.nunique()), "rows": len(dk)}
    R["verification"]["ksdd2_solidity_bounds"] = dk.attrs.get("solidity_bounds", {})
    if a.audit and Path(a.audit).is_file():
        R["verification"]["solidity_recompute_audit"] = json.loads(Path(a.audit).read_text(encoding="utf-8"))

    preds = []
    # ---------------------------------------------------------------- 1. LOCO within dataset
    R["loco"] = {}
    for t in ["sam", "hq"]:
        F = av10.target_frame(d, t)
        for s in SUITES:
            f = F[F.suite == s].reset_index(drop=True)
            y = (f.iou_full < 0.5).to_numpy()
            g = f.category.to_numpy()
            scores = {}
            for fs, feats in av10.FSETS.items():
                if fs == "T1L":
                    pg, pl, pr = av10.loco(f[feats].to_numpy(float), y, g, also_reg=True)
                    scores["T1L_gbdt"], scores["T1L_lr"], scores["T1L_reg_gbdt"] = pg, pl, pr
                    scores["T1L_ens"] = 0.5 * (pg + pl)
                else:
                    pg, pl = av10.loco(f[feats].to_numpy(float), y, g)
                    scores[f"{fs}_gbdt"], scores[f"{fs}_lr"] = pg, pl
            for b in av10.BASELINES:
                scores[b] = av10.risk_of(f, b)

            res = {
                "n": len(f),
                "erroneous": float(y.mean()),
                "erroneous_iou_box_def": float((f.iou_box < 0.5).mean()),
                "scores": {},
            }
            for k, v in scores.items():
                res["scores"][k] = av10.summary(y, v)
                res["scores"][k]["per_condition_auroc"] = {
                    c: av10.auroc(y[f.condition == c], v[(f.condition == c).to_numpy()]) for c in av10.CONDS
                }

            boot_keys = ["T1L_gbdt", "T1L_lr", "T1L_ens", "T1F_gbdt", "T2L_gbdt", "T2F_gbdt",
                         "T3L_gbdt", "T3F_gbdt", "conf", "stability", "inside_frac", "agree_tta"]

            def bfn(idx, boot_keys=boot_keys, y=y, scores=scores):
                o = {k: av10.auroc(y[idx], scores[k][idx]) for k in boot_keys}
                for m in ["T1L_gbdt", "T1L_lr", "T1L_ens", "T1F_gbdt", "T2L_gbdt"]:
                    for base in ["conf", "stability", "inside_frac", "agree_tta"]:
                        o[f"{m}-{base}"] = o[m] - o[base]
                o["T2L_gbdt-T1L_gbdt"] = o["T2L_gbdt"] - o["T1L_gbdt"]
                o["T3L_gbdt-T2L_gbdt"] = o["T3L_gbdt"] - o["T2L_gbdt"]
                o["T1L_gbdt-T1F_gbdt"] = o["T1L_gbdt"] - o["T1F_gbdt"]
                for bb in av10.BUDGETS:
                    o[f"T1L_gbdt_escape@{int(bb * 100)}"] = av10.escape(y[idx], scores["T1L_gbdt"][idx], bb)
                    o[f"stability_escape@{int(bb * 100)}"] = av10.escape(y[idx], scores["stability"][idx], bb)
                    o[f"conf_escape@{int(bb * 100)}"] = av10.escape(y[idx], scores["conf"][idx], bb)
                return o

            res["ci"] = av10.cluster_boot(g, bfn)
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
    P.to_csv(out / "loco_predictions_v11.csv", index=False)

    # ---------------------------------------------------------------- 1b. Cross-dataset transfer + KSDD2
    R["transfer"] = {}
    plans = [
        ("MVTec_AD+Magnetic_Tile", ["MVTec_AD", "Magnetic_Tile"], "VisA"),
        ("MVTec_AD", ["MVTec_AD"], "VisA"),
        ("MVTec_AD+VisA", ["MVTec_AD", "VisA"], "Magnetic_Tile"),
        ("MVTec_AD+VisA+Magnetic_Tile", SUITES, "KSDD2"),
    ]
    PK: dict[str, pd.DataFrame] = {}
    for t in ["sam", "hq"]:
        F = av10.target_frame(d, t)
        FK = av10.target_frame(dk, t)
        for name, train, test in plans:
            tr = F[F.suite.isin(train)]
            te = (FK if test == "KSDD2" else F[F.suite == test]).reset_index(drop=True)
            ytr, yte = (tr.iou_full < 0.5).to_numpy(), (te.iou_full < 0.5).to_numpy()
            scores = {}
            for fs in ["T1L", "T1F", "T2L", "T2F", "T3L", "T3F"]:
                if fs == "T1L":
                    pg, pl, pr, _, _, _ = av10.fit_predict(
                        tr[av10.FSETS[fs]].to_numpy(float), ytr, te[av10.FSETS[fs]].to_numpy(float), also_reg=True
                    )
                    scores["T1L_gbdt"], scores["T1L_lr"], scores["T1L_reg_gbdt"] = pg, pl, pr
                    scores["T1L_ens"] = 0.5 * (pg + pl)
                else:
                    pg, pl, _, _, _ = av10.fit_predict(
                        tr[av10.FSETS[fs]].to_numpy(float), ytr, te[av10.FSETS[fs]].to_numpy(float)
                    )
                    scores[f"{fs}_gbdt"], scores[f"{fs}_lr"] = pg, pl
            for b in ["conf", "stability", "inside_frac", "agree_tta"]:
                scores[b] = av10.risk_of(te, b)
            res = {"n_test": len(te), "erroneous": float(yte.mean()), "scores": {k: av10.summary(yte, v) for k, v in scores.items()}}
            for k, v in scores.items():
                res["scores"][k]["per_condition_auroc"] = {
                    c: av10.auroc(yte[(te.condition == c).to_numpy()], v[(te.condition == c).to_numpy()]) for c in av10.CONDS
                }
            groups = te.id.to_numpy() if test == "KSDD2" else te.category.to_numpy()
            boot_keys = ["T1L_gbdt", "T1L_lr", "T1L_ens", "T1F_gbdt", "T2L_gbdt", "T2F_gbdt",
                         "T3L_gbdt", "conf", "stability", "inside_frac", "agree_tta"]

            def bfn(idx, boot_keys=boot_keys, y=yte, scores=scores):
                o = {k: av10.auroc(y[idx], scores[k][idx]) for k in boot_keys}
                for m in ["T1L_gbdt", "T1L_lr", "T1L_ens", "T1F_gbdt", "T2L_gbdt"]:
                    for base in ["conf", "stability", "inside_frac", "agree_tta"]:
                        o[f"{m}-{base}"] = o[m] - o[base]
                o["T2L_gbdt-T1L_gbdt"] = o["T2L_gbdt"] - o["T1L_gbdt"]
                o["T1L_gbdt-T1F_gbdt"] = o["T1L_gbdt"] - o["T1F_gbdt"]
                return o

            res["ci"] = av10.cluster_boot(groups, bfn)
            res["ci_cluster"] = "image" if test == "KSDD2" else "category"
            R["transfer"][f"{t}/{name}->{test}"] = res
            if test == "KSDD2":
                pk = te[["id", "suite", "category", "condition", "region", "iou_full", "iou_box", "gt_area_frac"]].copy()
                pk["target"] = t
                for k, v in scores.items():
                    pk[k] = v
                pk.to_csv(out / f"ksdd2_predictions_{t}_v11.csv", index=False)
                PK[t] = pk
            print(f"Transfer {t} {name}->{test}: T1L={res['scores']['T1L_gbdt']['auroc']:.3f} "
                  f"T1L_lr={res['scores']['T1L_lr']['auroc']:.3f} T1L_ens={res['scores']['T1L_ens']['auroc']:.3f} "
                  f"T2L={res['scores']['T2L_gbdt']['auroc']:.3f} stab={res['scores']['stability']['auroc']:.3f}", flush=True)

    # ---------------------------------------------------------------- 2. Ablation across ALL 4 datasets + Permutation Importance
    GROUPS = {"geometry": av10.GEOM, "native": av10.NAT, "appearance": av10.APP}
    R["ablation"] = {}
    for t in ["sam", "hq"]:
        F = av10.target_frame(d, t)
        FK = av10.target_frame(dk, t)
        for s in SUITES + ["KSDD2"]:
            if s == "KSDD2":
                tr = F
                te = FK.reset_index(drop=True)
                ytr, yte = (tr.iou_full < 0.5).to_numpy(), (te.iou_full < 0.5).to_numpy()
                res = {}
                for tag, cols in [("T1F", av10.T1F), ("T1L_without_appearance", av10.T1L)] + [
                    (f"only_{gn}", gf) for gn, gf in GROUPS.items()
                ] + [(f"without_{gn}", [x for x in av10.T1F if x not in gf]) for gn, gf in GROUPS.items()]:
                    pg, pl, _, _, _ = av10.fit_predict(tr[cols].to_numpy(float), ytr, te[cols].to_numpy(float))
                    res[tag] = av10.summary(yte, pg)
                    res[f"{tag}_lr"] = av10.summary(yte, pl)
                R["ablation"][f"{t}/KSDD2"] = res
            else:
                f = F[F.suite == s].reset_index(drop=True)
                y = (f.iou_full < 0.5).to_numpy()
                g = f.category.to_numpy()
                res = {}
                for tag, cols in [("T1F", av10.T1F), ("T1L_without_appearance", av10.T1L)] + [
                    (f"only_{gn}", gf) for gn, gf in GROUPS.items()
                ] + [(f"without_{gn}", [x for x in av10.T1F if x not in gf]) for gn, gf in GROUPS.items()]:
                    pg, pl = av10.loco(f[cols].to_numpy(float), y, g)
                    res[tag] = av10.summary(y, pg)
                    res[f"{tag}_lr"] = av10.summary(y, pl)
                R["ablation"][f"{t}/{s}"] = res

    R["perm_importance"] = {}
    for t in ["sam", "hq"]:
        F = av10.target_frame(d, t)
        FK = av10.target_frame(dk, t)
        xtr, xte = av10.impute(F[av10.T1L].to_numpy(float), FK[av10.T1L].to_numpy(float))
        ytr, yte = (F.iou_full < 0.5).to_numpy(), (FK.iou_full < 0.5).to_numpy()
        gb, lr = av10.make_models()
        gb.fit(xtr, ytr)
        lr.fit(xtr, ytr)
        pi_gb = permutation_importance(gb, xte, yte, n_repeats=10, scoring="roc_auc", random_state=0)
        pi_lr = permutation_importance(lr, xte, yte, n_repeats=10, scoring="roc_auc", random_state=0)
        R["perm_importance"][f"{t}/KSDD2"] = {
            "gbdt": {feat: {"mean": float(pi_gb.importances_mean[i]), "std": float(pi_gb.importances_std[i])} for i, feat in enumerate(av10.T1L)},
            "lr": {feat: {"mean": float(pi_lr.importances_mean[i]), "std": float(pi_lr.importances_std[i])} for i, feat in enumerate(av10.T1L)},
        }
        for s in ["MVTec_AD", "VisA"]:
            f = F[F.suite == s].reset_index(drop=True)
            y = (f.iou_full < 0.5).to_numpy()
            g = f.category.to_numpy()
            X = f[av10.T1L].to_numpy(float)
            fold_imp = []
            for gg in np.unique(g):
                te = g == gg
                x_tr, x_te = av10.impute(X[~te], X[te])
                if len(np.unique(y[te])) < 2:
                    continue
                gb_f, _ = av10.make_models()
                gb_f.fit(x_tr, y[~te])
                pi_f = permutation_importance(gb_f, x_te, y[te], n_repeats=10, scoring="roc_auc", random_state=0)
                fold_imp.append(pi_f.importances_mean)
            arr = np.mean(fold_imp, axis=0)
            arr_sd = np.std(fold_imp, axis=0)
            R["perm_importance"][f"{t}/{s}"] = {
                "gbdt": {feat: {"mean": float(arr[i]), "std": float(arr_sd[i])} for i, feat in enumerate(av10.T1L)}
            }

    R["feature_shift_ksdd2"] = {}
    for t in ["sam", "hq"]:
        F = av10.target_frame(d, t)
        FK = av10.target_frame(dk, t)
        shift = {}
        for feat in av10.T1L + ["agree_tta"]:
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

    # ---------------------------------------------------------------- 3. Calibration across mixed box conditions (+ ECE & Brier)
    R["calibration"] = compute_calibration_block(d, P, SUITES)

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
        for cc in av10.CONDS:
            f = D[(D.suite == s) & (D.condition == cc)]
            R["segmentation_iou_box_definition"][f"{s}/{cc}"] = {
                mname: {
                    "macro_mean_iou": float(f.groupby("category")[col].mean().mean()),
                    "share_below_0.5": float((f[col] < 0.5).mean()),
                }
                for mname, col in meth_box.items() if col in f
            }

    for s in SUITES:
        for cc in av10.CONDS:
            f = D[(D.suite == s) & (D.condition == cc)]
            row = {}
            for mname, col in meth.items():
                if col not in f:
                    continue
                v = f[col].to_numpy(float)
                cm = f.groupby("category")[col].mean()
                cm_vals = cm.to_numpy(float)
                rng_ci = np.random.default_rng(2026)
                draws = cm_vals[rng_ci.integers(0, len(cm_vals), size=(min(av10.NBOOT, 10000), len(cm_vals)))].mean(axis=1)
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

    for cc in av10.CONDS:
        f = dk[dk.condition == cc]
        ids = f.id.to_numpy()
        row = {}
        for mname, col in meth.items():
            if col not in f:
                continue
            v = f[col].to_numpy(float)
            ci = av10.cluster_boot(ids, lambda idx, v=v: {"m": float(np.mean(v[idx]))}, nboot=2000)["m"]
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
                "auroc_T1L": av10.auroc(y[(bins == bl).to_numpy()], sub.T1L_gbdt.to_numpy()[(bins == bl).to_numpy()]),
                "auroc_T1F": av10.auroc(y[(bins == bl).to_numpy()], sub.T1F_gbdt.to_numpy()[(bins == bl).to_numpy()]),
                "auroc_T2L": av10.auroc(y[(bins == bl).to_numpy()], sub.T2L_gbdt.to_numpy()[(bins == bl).to_numpy()]),
                "auroc_stability": av10.auroc(y[(bins == bl).to_numpy()], sub.stability.to_numpy()[(bins == bl).to_numpy()]),
                "auroc_conf": av10.auroc(y[(bins == bl).to_numpy()], sub.conf.to_numpy()[(bins == bl).to_numpy()]),
            }
            for bl in bins.cat.categories
        }

    R["thresholds"] = {}
    for t in ["sam", "hq"]:
        F = av10.target_frame(d, t)
        for thr in [0.3, 0.5, 0.7]:
            for s in SUITES:
                f = F[F.suite == s].reset_index(drop=True)
                y = (f.iou_full < thr).to_numpy()
                pg_l, _ = av10.loco(f[av10.T1L].to_numpy(float), y, f.category.to_numpy())
                pg_f, _ = av10.loco(f[av10.T1F].to_numpy(float), y, f.category.to_numpy())
                R["thresholds"][f"{t}/{s}/{thr}"] = {
                    "erroneous": float(y.mean()),
                    "auroc_T1L": av10.auroc(y, pg_l),
                    "auroc_T1F": av10.auroc(y, pg_f),
                    "auroc_conf": av10.auroc(y, av10.risk_of(f, "conf")),
                    "auroc_stability": av10.auroc(y, av10.risk_of(f, "stability")),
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
                    "auroc_T1L": av10.auroc(y[(sub.category == cat).to_numpy()], sub.T1L_gbdt.to_numpy()[(sub.category == cat).to_numpy()]),
                    "auroc_T1F": av10.auroc(y[(sub.category == cat).to_numpy()], sub.T1F_gbdt.to_numpy()[(sub.category == cat).to_numpy()]),
                    "auroc_conf": av10.auroc(y[(sub.category == cat).to_numpy()], sub.conf.to_numpy()[(sub.category == cat).to_numpy()]),
                    "auroc_stability": av10.auroc(y[(sub.category == cat).to_numpy()], sub.stability.to_numpy()[(sub.category == cat).to_numpy()]),
                }
                for cat in sorted(sub.category.unique())
            }
        }
        F = av10.target_frame(d, t)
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
            cost_regimes[regime_name][t] = av10.compute_cost_block(sub, d, t, mask_filter=filt)
    R["cost_v10"] = cost_regimes

    # ---------------------------------------------------------------- 7. V11 Upgrades: Prob. Calibration & Classifier Ablation
    R["prob_calibration"] = compute_prob_calibration(d, dk, P, PK, nboot=av10.NBOOT)
    R["classifier_ablation"] = compute_classifier_ablation(d, dk)

    (out / "v11_results.json").write_text(json.dumps(R, indent=1, default=float), encoding="utf-8")
    print("saved", out / "v11_results.json", flush=True)


if __name__ == "__main__":
    main()
