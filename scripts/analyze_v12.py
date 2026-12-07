"""PaperV12 Step 2: Comprehensive Statistical, Platt-Calibration, MetaSeg, SAM 1 ViT-B, & Scale-Invariance Analysis.

Builds upon verified V11 base results (results_v11/analysis/v11_results.json) and the new V12
controlled SAM 1 ViT-B + MetaSeg logit-dispersion tables (results_v12/sam1_metaseg/) plus
SAM 2.1-L tiers (results_v10/sam2l/sam2l_tiers.csv).

Computes and verifies:
  1. sam1_control       : Controlled vanilla SAM 1 ViT-B vs HQ-SAM ViT-B (identical ViT-B encoder)
                          across all 4 datasets x 4 conditions, Wilcoxon + Holm, & T1-L transfer.
  2. prob_calibration_v12: Apples-to-apples 10-bin ECE, Brier, reliability bins, and 10,000-rep
                          cluster-bootstrap CIs comparing raw & Platt-calibrated `conf`/`stability`
                          against T1-L GBDT/LR/Ensemble under identical LOCO & KSDD2 folds.
  3. t1l_noArea         : 6-feature truly scale-invariant ablation (dropping `area_img_frac`)
                          across LOCO, cross-dataset transfer, and leak-free SAM 2.1-S -> SAM 2.1-L.
  4. metaseg_comparison : 7-feature MetaSeg logit-dispersion competitor (and +Geom / +T1L fusions)
                          evaluated under strict LOCO & All-3 -> KSDD2 with 10,000-rep CIs.
  5. cost_v12           : Preserves cost_v10 curves and attaches Click-rev random deltas cleanly.

Usage (repo root):
  .venv/Scripts/python.exe -I scripts/analyze_v12.py --out results_v12/analysis
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import analyze_v10 as av10  # noqa: E402
import analyze_v11 as av11  # noqa: E402

T1L_NOAREA = ["fill_box", "inside_frac", "n_cc", "solidity", "conf", "stability"]
METASEG_HQ = [
    "hq_ms_mean_ent", "hq_ms_bdry_ent", "hq_ms_inner_ent", "hq_ms_ent_ratio",
    "hq_ms_margin_mean", "hq_ms_prob_std", "hq_ms_frac_uncertain",
]
METASEG_SAM1 = [
    "sam1_ms_mean_ent", "sam1_ms_bdry_ent", "sam1_ms_inner_ent", "sam1_ms_ent_ratio",
    "sam1_ms_margin_mean", "sam1_ms_prob_std", "sam1_ms_frac_uncertain",
]


def _platt_fit_pred(x_tr: np.ndarray, y_tr: np.ndarray, x_te: np.ndarray) -> np.ndarray:
    """Strict 1-feature L2-regularised logistic (Platt) calibrator on a scalar signal."""
    xtr = np.nan_to_num(np.asarray(x_tr, float).reshape(-1, 1), nan=0.0)
    xte = np.nan_to_num(np.asarray(x_te, float).reshape(-1, 1), nan=0.0)
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.5))
    clf.fit(xtr, y_tr)
    return np.clip(clf.predict_proba(xte)[:, 1], 0.0, 1.0)


def _platt_loco(x: np.ndarray, y: np.ndarray, groups: np.ndarray) -> np.ndarray:
    p = np.full(len(y), np.nan)
    for g in np.unique(groups):
        te = groups == g
        if len(np.unique(y[~te])) < 2:
            continue
        p[te] = _platt_fit_pred(x[~te], y[~te], x[te])
    return p


def _eval_with_calib(y: np.ndarray, p: np.ndarray) -> dict:
    d = av10.summary(y, p)
    p_clip = np.clip(np.asarray(p, float), 0.0, 1.0)
    d["brier"] = av11.brier_score(y, p_clip)
    d["ece"] = av11.ece_score(y, p_clip, n_bins=10)
    return d


def compute_sam1_control(d: pd.DataFrame, dk: pd.DataFrame, sm_main: pd.DataFrame, sm_ks: pd.DataFrame, nboot: int) -> dict:
    """Analyze vanilla SAM 1 ViT-B vs HQ-SAM ViT-B (identical ViT-B weights) + T1-L on SAM 1."""
    m_all = d.merge(sm_main, on=["id", "condition", "region"], how="inner", suffixes=("", "_s1m"), validate="one_to_one")
    k_all = dk.merge(sm_ks, on=["id", "condition", "region"], how="inner", suffixes=("", "_s1m"), validate="one_to_one")
    assert len(m_all) == 14948 and len(k_all) == 1536
    assert np.max(np.abs(m_all["hq_iou_full"] - m_all["hq_iou_full_s1m"])) < 1e-4
    assert np.max(np.abs(k_all["hq_iou_full"] - k_all["hq_iou_full_s1m"])) < 1e-4

    suites_out = {}
    for su in av10.SUITES + ["KSDD2"]:
        sub_s = m_all[m_all.suite == su] if su != "KSDD2" else k_all
        suites_out[su] = {
            "images": int(sub_s.id.nunique()),
            "regions_per_condition": int((sub_s.condition == "pad10").sum()),
            "pooled_erroneous_sam1_box": float((sub_s["sam1_iou_full"] < 0.5).mean()),
            "pooled_erroneous_hq_box": float((sub_s["hq_iou_full"] < 0.5).mean()),
            "conditions": {},
        }
        pv = []
        for cc in av10.CONDS:
            f = sub_s[sub_s.condition == cc]
            cdict = {}
            for mname, col in [("sam1_box", "sam1_iou_full"), ("hq_box", "hq_iou_full")]:
                v = f[col].to_numpy(float)
                if su != "KSDD2":
                    cm = f.groupby("category")[col].mean().to_numpy(float)
                    rng = np.random.default_rng(2026)
                    draws = cm[rng.integers(0, len(cm), size=(nboot, len(cm)))].mean(axis=1)
                    ci = (float(np.nanpercentile(draws, 2.5)), float(np.nanpercentile(draws, 97.5)))
                    cdict[mname] = {
                        "macro_mean_iou": float(cm.mean()),
                        "region_mean_iou": float(np.mean(v)),
                        "ci": ci,
                        "share_below_0.5": float(np.mean(v < 0.5)),
                    }
                else:
                    ids = f.id.to_numpy()
                    ci = av10.cluster_boot(ids, lambda idx, v=v: {"m": float(np.mean(v[idx]))}, nboot=nboot)["m"]
                    cdict[mname] = {
                        "region_mean_iou": float(np.mean(v)),
                        "ci_image_boot": ci,
                        "share_below_0.5": float(np.mean(v < 0.5)),
                    }
            # Paired Wilcoxon hq_box - sam1_box
            if su != "KSDD2":
                cm = f.groupby("category")[["hq_iou_full", "sam1_iou_full"]].mean()
                diff = (cm["hq_iou_full"] - cm["sam1_iou_full"]).to_numpy()
                p = float(wilcoxon(diff).pvalue) if np.any(diff != 0) else 1.0
                cdict["hq_minus_sam1"] = {
                    "macro_diff": float(diff.mean()),
                    "cats_better": int((diff > 0).sum()),
                    "n_cats": int(len(diff)),
                    "p": p,
                }
            else:
                gi = f.groupby("id")[["hq_iou_full", "sam1_iou_full"]].mean()
                diff = (gi["hq_iou_full"] - gi["sam1_iou_full"]).to_numpy()
                p = float(wilcoxon(diff).pvalue) if np.any(diff != 0) else 1.0
                cdict["hq_minus_sam1"] = {
                    "mean_diff": float(diff.mean()),
                    "imgs_better": int((diff > 0).sum()),
                    "n_imgs": int(len(diff)),
                    "p": p,
                }
            pv.append((cc, p))
            suites_out[su]["conditions"][cc] = cdict

        order = sorted(pv, key=lambda x: x[1])
        m_ = len(order)
        running = 0.0
        for i, (cc, p) in enumerate(order):
            running = max(running, min(1.0, (m_ - i) * p))
            suites_out[su]["conditions"][cc]["hq_minus_sam1"]["p_holm"] = running

    # T1-L on SAM 1 ViT-B: LOCO, All-3 -> KSDD2, and cross-decoder HQ-SAM -> SAM 1
    F_s1 = av10.target_frame(m_all, "sam1")
    FK_s1 = av10.target_frame(k_all, "sam1")
    F_hq = av10.target_frame(m_all, "hq")
    FK_hq = av10.target_frame(k_all, "hq")

    qe = {}
    for su in av10.SUITES:
        f = F_s1[F_s1.suite == su].reset_index(drop=True)
        y = (f.iou_full < 0.5).to_numpy()
        g = f.category.to_numpy()
        pg, pl, pr = av10.loco(f[av10.T1L].to_numpy(float), y, g, also_reg=True)
        pn_g, pn_l = av10.loco(f[T1L_NOAREA].to_numpy(float), y, g)
        s_conf = av10.risk_of(f, "conf")
        s_stab = av10.risk_of(f, "stability")
        s_ins = av10.risk_of(f, "inside_frac")
        # Leak-free HQ-SAM -> SAM 1 transfer
        tr_hq = F_hq[F_hq.suite != su].reset_index(drop=True)
        xhq_g, xhq_l, _, _, _ = av10.fit_predict(
            tr_hq[av10.T1L].to_numpy(float), (tr_hq.iou_full < 0.5).to_numpy(), f[av10.T1L].to_numpy(float)
        )
        sm = {
            "T1L_gbdt": pg, "T1L_lr": pl, "T1L_ens": 0.5 * (pg + pl), "T1L_reg_gbdt": pr,
            "T1L_noArea_gbdt": pn_g, "T1L_noArea_lr": pn_l,
            "T1L_gbdt_from_hq": xhq_g, "T1L_lr_from_hq": xhq_l,
            "conf": s_conf, "stability": s_stab, "inside_frac": s_ins,
        }
        cis = av10.cluster_boot(
            g,
            lambda idx, y=y, sm=sm: {
                "T1L_gbdt-conf": av10.auroc(y[idx], sm["T1L_gbdt"][idx]) - av10.auroc(y[idx], sm["conf"][idx]),
                "T1L_gbdt-stability": av10.auroc(y[idx], sm["T1L_gbdt"][idx]) - av10.auroc(y[idx], sm["stability"][idx]),
                "T1L_gbdt_from_hq-conf": av10.auroc(y[idx], sm["T1L_gbdt_from_hq"][idx]) - av10.auroc(y[idx], sm["conf"][idx]),
            },
            nboot=nboot,
        )
        qe[su] = {"n": int(len(f)), "erroneous": float(y.mean()), **{k: _eval_with_calib(y, v) for k, v in sm.items()}, "ci": cis}

    # KSDD2 All-3 -> KSDD2
    ytr_s1 = (F_s1.iou_full < 0.5).to_numpy()
    yte_k = (FK_s1.iou_full < 0.5).to_numpy()
    pg_k, pl_k, pr_k, _, _, _ = av10.fit_predict(F_s1[av10.T1L].to_numpy(float), ytr_s1, FK_s1[av10.T1L].to_numpy(float), also_reg=True)
    pn_gk, pn_lk, _, _, _ = av10.fit_predict(F_s1[T1L_NOAREA].to_numpy(float), ytr_s1, FK_s1[T1L_NOAREA].to_numpy(float))
    xhq_gk, xhq_lk, _, _, _ = av10.fit_predict(F_hq[av10.T1L].to_numpy(float), (F_hq.iou_full < 0.5).to_numpy(), FK_s1[av10.T1L].to_numpy(float))
    sm_k = {
        "T1L_gbdt": pg_k, "T1L_lr": pl_k, "T1L_ens": 0.5 * (pg_k + pl_k), "T1L_reg_gbdt": pr_k,
        "T1L_noArea_gbdt": pn_gk, "T1L_noArea_lr": pn_lk,
        "T1L_gbdt_from_hq": xhq_gk, "T1L_lr_from_hq": xhq_lk,
        "conf": av10.risk_of(FK_s1, "conf"),
        "stability": av10.risk_of(FK_s1, "stability"),
        "inside_frac": av10.risk_of(FK_s1, "inside_frac"),
    }
    cis_k = av10.cluster_boot(
        FK_s1.id.to_numpy(),
        lambda idx, y=yte_k, sm=sm_k: {
            "T1L_gbdt-conf": av10.auroc(y[idx], sm["T1L_gbdt"][idx]) - av10.auroc(y[idx], sm["conf"][idx]),
            "T1L_gbdt-stability": av10.auroc(y[idx], sm["T1L_gbdt"][idx]) - av10.auroc(y[idx], sm["stability"][idx]),
            "T1L_gbdt_from_hq-conf": av10.auroc(y[idx], sm["T1L_gbdt_from_hq"][idx]) - av10.auroc(y[idx], sm["conf"][idx]),
        },
        nboot=nboot,
    )
    qe["KSDD2"] = {"n": int(len(FK_s1)), "erroneous": float(yte_k.mean()), **{k: _eval_with_calib(yte_k, v) for k, v in sm_k.items()}, "ci": cis_k}

    return {
        "pooled_main_erroneous_sam1_box": float((m_all["sam1_iou_full"] < 0.5).mean()),
        "pooled_main_erroneous_hq_box": float((m_all["hq_iou_full"] < 0.5).mean()),
        "pooled_ksdd2_erroneous_sam1_box": float((k_all["sam1_iou_full"] < 0.5).mean()),
        "pooled_ksdd2_erroneous_hq_box": float((k_all["hq_iou_full"] < 0.5).mean()),
        "suites": suites_out,
        "quality_estimation": qe,
    }


def compute_prob_calibration_v12(
    d: pd.DataFrame, dk: pd.DataFrame, P: pd.DataFrame, PK: dict[str, pd.DataFrame], nboot: int
) -> tuple[dict, pd.DataFrame, dict[str, pd.DataFrame]]:
    """Apples-to-apples calibration: raw & Platt-scaled single signals vs T1-L under identical folds."""
    out = {}
    models = ["native_risk", "conf_platt", "stab_risk", "stab_platt", "T1L_gbdt", "T1L_lr", "T1L_ens", "T1L_reg_gbdt"]
    P_new_parts = []
    PK_new = {}

    for t in ["sam", "hq"]:
        F = av10.target_frame(d, t)
        FK = av10.target_frame(dk, t)
        P_t = P[P.target == t].reset_index(drop=True)
        PK_t = PK[t].reset_index(drop=True)

        M = P_t.merge(
            F[["id", "condition", "region", "conf", "stability"]],
            on=["id", "condition", "region"], how="inner", validate="one_to_one", suffixes=("_risk", "_raw"),
        )
        MK = PK_t.merge(
            FK[["id", "condition", "region", "conf", "stability"]],
            on=["id", "condition", "region"], how="inner", validate="one_to_one", suffixes=("_risk", "_raw"),
        )
        assert len(M) == len(P_t) == len(F) and len(MK) == len(PK_t) == len(FK)

        # Strict LOCO Platt scaling inside each main suite (matched fold-for-fold to T1-L!)
        conf_platt_main = np.zeros(len(M))
        stab_platt_main = np.zeros(len(M))
        for s in av10.SUITES:
            ms = (M.suite == s).to_numpy()
            y_s = (M.loc[ms, "iou_full"] < 0.5).to_numpy()
            g_s = M.loc[ms, "category"].to_numpy()
            c_raw = np.nan_to_num(M.loc[ms, "conf_raw"].to_numpy(float), nan=0.0)
            s_raw = np.nan_to_num(M.loc[ms, "stability_raw"].to_numpy(float), nan=0.0)
            conf_platt_main[ms] = _platt_loco(c_raw, y_s, g_s)
            stab_platt_main[ms] = _platt_loco(s_raw, y_s, g_s)

        # Strict All-3 -> KSDD2 Platt scaling
        y_all3 = (M["iou_full"] < 0.5).to_numpy()
        conf_platt_k = _platt_fit_pred(M["conf_raw"].to_numpy(float), y_all3, MK["conf_raw"].to_numpy(float))
        stab_platt_k = _platt_fit_pred(M["stability_raw"].to_numpy(float), y_all3, MK["stability_raw"].to_numpy(float))

        M["conf_platt"] = conf_platt_main
        M["stab_platt"] = stab_platt_main
        MK["conf_platt"] = conf_platt_k
        MK["stab_platt"] = stab_platt_k

        P_t_aug = P_t.copy()
        P_t_aug["conf_platt"] = conf_platt_main
        P_t_aug["stab_platt"] = stab_platt_main
        P_new_parts.append(P_t_aug)

        PK_t_aug = PK_t.copy()
        PK_t_aug["conf_platt"] = conf_platt_k
        PK_t_aug["stab_platt"] = stab_platt_k
        PK_new[t] = PK_t_aug

        datasets = [(s, M[M.suite == s].reset_index(drop=True), M[M.suite == s]["category"].to_numpy()) for s in av10.SUITES]
        datasets.append(("pooled_main", M.reset_index(drop=True), (M["suite"].astype(str) + "/" + M["category"].astype(str)).to_numpy()))
        datasets.append(("KSDD2", MK.reset_index(drop=True), MK["id"].to_numpy()))

        for ds_name, m_sub, groups in datasets:
            y = (m_sub.iou_full < 0.5).to_numpy()
            probs = {
                "native_risk": np.clip(1.0 - np.nan_to_num(m_sub["conf_raw"].to_numpy(float), nan=0.0), 0.0, 1.0),
                "conf_platt": np.clip(m_sub["conf_platt"].to_numpy(float), 0.0, 1.0),
                "stab_risk": np.clip(1.0 - np.nan_to_num(m_sub["stability_raw"].to_numpy(float), nan=0.0), 0.0, 1.0),
                "stab_platt": np.clip(m_sub["stab_platt"].to_numpy(float), 0.0, 1.0),
                "T1L_gbdt": np.clip(m_sub["T1L_gbdt"].to_numpy(float), 0.0, 1.0),
                "T1L_lr": np.clip(m_sub["T1L_lr"].to_numpy(float), 0.0, 1.0),
                "T1L_ens": np.clip(m_sub["T1L_ens"].to_numpy(float), 0.0, 1.0),
                "T1L_reg_gbdt": np.clip(m_sub["T1L_reg_gbdt"].to_numpy(float), 0.0, 1.0),
            }
            metrics = {mn: av11._prob_summary(y, probs[mn], n_bins=10) for mn in models}

            def bfn(idx, y=y, probs=probs):
                res = {}
                for mn in models:
                    res[f"ece_{mn}"] = av11.ece_score(y[idx], probs[mn][idx], n_bins=10)
                    res[f"brier_{mn}"] = av11.brier_score(y[idx], probs[mn][idx])
                for mn in ("T1L_gbdt", "T1L_lr", "T1L_ens", "T1L_reg_gbdt"):
                    for ref in ("native_risk", "conf_platt", "stab_risk", "stab_platt"):
                        res[f"ece_{mn}-{ref}"] = res[f"ece_{mn}"] - res[f"ece_{ref}"]
                        res[f"brier_{mn}-{ref}"] = res[f"brier_{mn}"] - res[f"brier_{ref}"]
                res["ece_stab_platt-stab_risk"] = res["ece_stab_platt"] - res["ece_stab_risk"]
                res["brier_stab_platt-stab_risk"] = res["brier_stab_platt"] - res["brier_stab_risk"]
                res["ece_conf_platt-native_risk"] = res["ece_conf_platt"] - res["ece_native_risk"]
                res["brier_conf_platt-native_risk"] = res["brier_conf_platt"] - res["brier_native_risk"]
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
                f"CalibV12 {t}/{ds_name}: ECE[nat={metrics['native_risk']['ece']:.3f}, cPlatt={metrics['conf_platt']['ece']:.3f}, "
                f"stab={metrics['stab_risk']['ece']:.3f}, sPlatt={metrics['stab_platt']['ece']:.3f}, T1L={metrics['T1L_gbdt']['ece']:.3f}, "
                f"Ens={metrics['T1L_ens']['ece']:.3f}] | Brier[sPlatt={metrics['stab_platt']['brier']:.3f}, T1L={metrics['T1L_gbdt']['brier']:.3f}]",
                flush=True,
            )

    P_out = pd.concat(P_new_parts, ignore_index=True)
    return out, P_out, PK_new


def compute_t1l_noArea(
    d: pd.DataFrame, dk: pd.DataFrame, P: pd.DataFrame, PK: dict[str, pd.DataFrame], nboot: int
) -> tuple[dict, pd.DataFrame, dict[str, pd.DataFrame]]:
    """6-feature truly scale-invariant T1-L-noArea across LOCO, transfer, and SAM 2.1-S -> L."""
    loco_out, trans_out = {}, {}
    noArea_loco_pred = {}
    noArea_k_pred = {}

    for t in ["sam", "hq"]:
        F = av10.target_frame(d, t)
        FK = av10.target_frame(dk, t)
        P_t = P[P.target == t].reset_index(drop=True)
        PK_t = PK[t].reset_index(drop=True)

        # LOCO
        arr_g = np.zeros(len(P_t))
        arr_l = np.zeros(len(P_t))
        for s in av10.SUITES:
            f = F[F.suite == s].reset_index(drop=True)
            pt_sub = P_t[P_t.suite == s].reset_index(drop=True)
            y = (f.iou_full < 0.5).to_numpy()
            g = f.category.to_numpy()
            pg, pl, pr = av10.loco(f[T1L_NOAREA].to_numpy(float), y, g, also_reg=True)
            pens = 0.5 * (pg + pl)
            ms = (P_t.suite == s).to_numpy()
            arr_g[ms] = pg
            arr_l[ms] = pl
            sm = {
                "T1L_noArea_gbdt": pg,
                "T1L_noArea_lr": pl,
                "T1L_noArea_ens": pens,
                "T1L_noArea_reg_gbdt": pr,
                "T1L_gbdt": pt_sub["T1L_gbdt"].to_numpy(float),
                "T1L_lr": pt_sub["T1L_lr"].to_numpy(float),
                "conf": pt_sub["conf"].to_numpy(float),
                "stability": pt_sub["stability"].to_numpy(float),
            }
            cis = av10.cluster_boot(
                g,
                lambda idx, y=y, sm=sm: {
                    "noArea_gbdt-T1L_gbdt": av10.auroc(y[idx], sm["T1L_noArea_gbdt"][idx]) - av10.auroc(y[idx], sm["T1L_gbdt"][idx]),
                    "noArea_lr-T1L_lr": av10.auroc(y[idx], sm["T1L_noArea_lr"][idx]) - av10.auroc(y[idx], sm["T1L_lr"][idx]),
                    "noArea_gbdt-conf": av10.auroc(y[idx], sm["T1L_noArea_gbdt"][idx]) - av10.auroc(y[idx], sm["conf"][idx]),
                    "noArea_gbdt-stability": av10.auroc(y[idx], sm["T1L_noArea_gbdt"][idx]) - av10.auroc(y[idx], sm["stability"][idx]),
                },
                nboot=nboot,
            )
            loco_out[f"{t}/{s}"] = {
                "T1L_noArea_gbdt": _eval_with_calib(y, pg),
                "T1L_noArea_lr": _eval_with_calib(y, pl),
                "T1L_noArea_ens": _eval_with_calib(y, pens),
                "T1L_noArea_reg_gbdt": _eval_with_calib(y, pr),
                "ci": cis,
            }
        noArea_loco_pred[t] = (arr_g, arr_l)

        # Transfer
        plans = [
            ("MVTec_AD+Magnetic_Tile", ["MVTec_AD", "Magnetic_Tile"], "VisA"),
            ("MVTec_AD", ["MVTec_AD"], "VisA"),
            ("MVTec_AD+VisA", ["MVTec_AD", "VisA"], "Magnetic_Tile"),
            ("MVTec_AD+VisA+Magnetic_Tile", av10.SUITES, "KSDD2"),
        ]
        for name, train, test in plans:
            tr = F[F.suite.isin(train)]
            te = (FK if test == "KSDD2" else F[F.suite == test]).reset_index(drop=True)
            ytr, yte = (tr.iou_full < 0.5).to_numpy(), (te.iou_full < 0.5).to_numpy()
            pg, pl, pr, _, _, _ = av10.fit_predict(tr[T1L_NOAREA].to_numpy(float), ytr, te[T1L_NOAREA].to_numpy(float), also_reg=True)
            pg_full, pl_full, _, _, _ = av10.fit_predict(tr[av10.T1L].to_numpy(float), ytr, te[av10.T1L].to_numpy(float))
            pens = 0.5 * (pg + pl)
            groups = te.id.to_numpy() if test == "KSDD2" else te.category.to_numpy()
            sm = {
                "T1L_noArea_gbdt": pg,
                "T1L_noArea_lr": pl,
                "T1L_gbdt": pg_full,
                "T1L_lr": pl_full,
                "conf": av10.risk_of(te, "conf"),
                "stability": av10.risk_of(te, "stability"),
            }
            cis = av10.cluster_boot(
                groups,
                lambda idx, y=yte, sm=sm: {
                    "noArea_gbdt-T1L_gbdt": av10.auroc(y[idx], sm["T1L_noArea_gbdt"][idx]) - av10.auroc(y[idx], sm["T1L_gbdt"][idx]),
                    "noArea_lr-T1L_lr": av10.auroc(y[idx], sm["T1L_noArea_lr"][idx]) - av10.auroc(y[idx], sm["T1L_lr"][idx]),
                    "noArea_gbdt-conf": av10.auroc(y[idx], sm["T1L_noArea_gbdt"][idx]) - av10.auroc(y[idx], sm["conf"][idx]),
                    "noArea_gbdt-stability": av10.auroc(y[idx], sm["T1L_noArea_gbdt"][idx]) - av10.auroc(y[idx], sm["stability"][idx]),
                },
                nboot=nboot,
            )
            trans_out[f"{t}/{name}->{test}"] = {
                "T1L_noArea_gbdt": _eval_with_calib(yte, pg),
                "T1L_noArea_lr": _eval_with_calib(yte, pl),
                "T1L_noArea_ens": _eval_with_calib(yte, pens),
                "T1L_noArea_reg_gbdt": _eval_with_calib(yte, pr),
                "ci": cis,
            }
            if test == "KSDD2":
                noArea_k_pred[t] = (pg, pl)

    # Update P and PK dataframes
    P_out = P.copy()
    for t in ["sam", "hq"]:
        m = (P_out.target == t).to_numpy()
        P_out.loc[m, "T1L_noArea_gbdt"] = noArea_loco_pred[t][0]
        P_out.loc[m, "T1L_noArea_lr"] = noArea_loco_pred[t][1]
    PK_out = {}
    for t in ["sam", "hq"]:
        pk = PK[t].copy()
        pk["T1L_noArea_gbdt"] = noArea_k_pred[t][0]
        pk["T1L_noArea_lr"] = noArea_k_pred[t][1]
        PK_out[t] = pk

    # Cross-backbone SAM 2.1-S -> SAM 2.1-L using T1-L-noArea
    sam2l_csv = ROOT / "results_v10" / "sam2l" / "sam2l_tiers.csv"
    df_l = pd.read_csv(sam2l_csv).drop_duplicates(["id", "condition", "region"], keep="last").reset_index(drop=True)
    Fs = av10.target_frame(d, "sam")
    sam2l_plans = [
        ("MVTec_AD", ["VisA", "Magnetic_Tile"]),
        ("VisA", ["MVTec_AD", "Magnetic_Tile"]),
        ("Magnetic_Tile", ["MVTec_AD", "VisA"]),
        ("KSDD2", ["MVTec_AD", "VisA", "Magnetic_Tile"]),
    ]
    sam2l_xbb = {}
    for suite, train_suites in sam2l_plans:
        f = df_l[df_l.suite == suite].reset_index(drop=True)
        ftr = Fs[Fs.suite.isin(train_suites)].reset_index(drop=True)
        ytr = (ftr.iou_full < 0.5).to_numpy()
        y = (f.samL_iou_full < 0.5).to_numpy()
        Xte_full = f[[f"samL_{k}" for k in av10.T1L]].to_numpy(float)
        Xte_no = f[[f"samL_{k}" for k in T1L_NOAREA]].to_numpy(float)
        pg_full, pl_full, _, _, _ = av10.fit_predict(ftr[av10.T1L].to_numpy(float), ytr, Xte_full)
        pg_no, pl_no, _, _, _ = av10.fit_predict(ftr[T1L_NOAREA].to_numpy(float), ytr, Xte_no)
        groups = f.id.to_numpy() if suite == "KSDD2" else f.category.to_numpy()
        sm = {
            "T1L_noArea_gbdt": pg_no,
            "T1L_noArea_lr": pl_no,
            "T1L_gbdt": pg_full,
            "conf": -f["samL_conf"].to_numpy(float),
            "stability": -f["samL_stability"].to_numpy(float),
        }
        cis = av10.cluster_boot(
            groups,
            lambda idx, y=y, sm=sm: {
                "noArea_gbdt-T1L_gbdt": av10.auroc(y[idx], sm["T1L_noArea_gbdt"][idx]) - av10.auroc(y[idx], sm["T1L_gbdt"][idx]),
                "noArea_gbdt-conf": av10.auroc(y[idx], sm["T1L_noArea_gbdt"][idx]) - av10.auroc(y[idx], sm["conf"][idx]),
                "noArea_gbdt-stability": av10.auroc(y[idx], sm["T1L_noArea_gbdt"][idx]) - av10.auroc(y[idx], sm["stability"][idx]),
            },
            nboot=nboot,
        )
        sam2l_xbb[suite] = {
            "T1L_noArea_gbdt_from_samS": _eval_with_calib(y, pg_no),
            "T1L_noArea_lr_from_samS": _eval_with_calib(y, pl_no),
            "T1L_noArea_ens_from_samS": _eval_with_calib(y, 0.5 * (pg_no + pl_no)),
            "T1L_gbdt_from_samS": _eval_with_calib(y, pg_full),
            "ci": cis,
        }

    return {"loco": loco_out, "transfer": trans_out, "sam2l_cross_backbone": sam2l_xbb}, P_out, PK_out


def compute_metaseg_comparison(
    d: pd.DataFrame, dk: pd.DataFrame, sm_main: pd.DataFrame, sm_ks: pd.DataFrame,
    P: pd.DataFrame, PK: dict[str, pd.DataFrame], nboot: int
) -> tuple[dict, pd.DataFrame, dict[str, pd.DataFrame]]:
    """Evaluate 7-feature MetaSeg logit dispersion alone and with T1-L on HQ-SAM (& SAM 1)."""
    m_all = d.merge(sm_main, on=["id", "condition", "region"], how="inner", suffixes=("", "_s1m"), validate="one_to_one")
    k_all = dk.merge(sm_ks, on=["id", "condition", "region"], how="inner", suffixes=("", "_s1m"), validate="one_to_one")

    out = {"hq": {}, "sam1": {}}
    ms_hq_loco = np.full(len(P), np.nan)
    ms_hq_plus_loco = np.full(len(P), np.nan)

    # HQ-SAM
    F_hq = av10.target_frame(m_all, "hq")
    FK_hq = av10.target_frame(k_all, "hq")
    # Preserve hq_ms_* exact columns on F_hq/FK_hq cleanly
    for col in METASEG_HQ:
        F_hq[col] = m_all[col].to_numpy(float)
        FK_hq[col] = k_all[col].to_numpy(float)
    fsets_hq = {
        "MetaSeg": METASEG_HQ,
        "MetaSeg_geom": METASEG_HQ + av10.GEOM,
        "T1L_plus_MetaSeg": av10.T1L + METASEG_HQ,
    }
    P_hq = P[P.target == "hq"].reset_index(drop=True)
    for su in av10.SUITES:
        f = F_hq[F_hq.suite == su].reset_index(drop=True)
        p_sub = P_hq[P_hq.suite == su].reset_index(drop=True)
        y = (f.iou_full < 0.5).to_numpy()
        g = f.category.to_numpy()
        sc = {"T1L_gbdt": p_sub["T1L_gbdt"].to_numpy(float), "stability": p_sub["stability"].to_numpy(float), "conf": p_sub["conf"].to_numpy(float)}
        for fname, cols in fsets_hq.items():
            pg, pl = av10.loco(f[cols].to_numpy(float), y, g)
            sc[f"{fname}_gbdt"] = pg
            sc[f"{fname}_lr"] = pl
        idx_mask = ((P.target == "hq") & (P.suite == su)).to_numpy()
        ms_hq_loco[idx_mask] = sc["MetaSeg_gbdt"]
        ms_hq_plus_loco[idx_mask] = sc["T1L_plus_MetaSeg_gbdt"]

        cis = av10.cluster_boot(
            g,
            lambda idx, y=y, sm=sc: {
                "T1L_gbdt-MetaSeg_gbdt": av10.auroc(y[idx], sm["T1L_gbdt"][idx]) - av10.auroc(y[idx], sm["MetaSeg_gbdt"][idx]),
                "T1L_plus_MetaSeg_gbdt-T1L_gbdt": av10.auroc(y[idx], sm["T1L_plus_MetaSeg_gbdt"][idx]) - av10.auroc(y[idx], sm["T1L_gbdt"][idx]),
                "MetaSeg_gbdt-stability": av10.auroc(y[idx], sm["MetaSeg_gbdt"][idx]) - av10.auroc(y[idx], sm["stability"][idx]),
                "MetaSeg_gbdt-conf": av10.auroc(y[idx], sm["MetaSeg_gbdt"][idx]) - av10.auroc(y[idx], sm["conf"][idx]),
            },
            nboot=nboot,
        )
        out["hq"][su] = {k: _eval_with_calib(y, v) for k, v in sc.items()}
        out["hq"][su]["ci"] = cis
        print(
            f"MetaSeg hq/{su}: T1L={out['hq'][su]['T1L_gbdt']['auroc']:.3f} | "
            f"MetaSeg={out['hq'][su]['MetaSeg_gbdt']['auroc']:.3f} | "
            f"T1L+MS={out['hq'][su]['T1L_plus_MetaSeg_gbdt']['auroc']:.3f}",
            flush=True,
        )

    # KSDD2 HQ
    ytr = (F_hq.iou_full < 0.5).to_numpy()
    yte = (FK_hq.iou_full < 0.5).to_numpy()
    sc_k = {"T1L_gbdt": PK["hq"]["T1L_gbdt"].to_numpy(float), "stability": PK["hq"]["stability"].to_numpy(float), "conf": PK["hq"]["conf"].to_numpy(float)}
    for fname, cols in fsets_hq.items():
        pg, pl, _, _, _ = av10.fit_predict(F_hq[cols].to_numpy(float), ytr, FK_hq[cols].to_numpy(float))
        sc_k[f"{fname}_gbdt"] = pg
        sc_k[f"{fname}_lr"] = pl
    cis_k = av10.cluster_boot(
        FK_hq.id.to_numpy(),
        lambda idx, y=yte, sm=sc_k: {
            "T1L_gbdt-MetaSeg_gbdt": av10.auroc(y[idx], sm["T1L_gbdt"][idx]) - av10.auroc(y[idx], sm["MetaSeg_gbdt"][idx]),
            "T1L_plus_MetaSeg_gbdt-T1L_gbdt": av10.auroc(y[idx], sm["T1L_plus_MetaSeg_gbdt"][idx]) - av10.auroc(y[idx], sm["T1L_gbdt"][idx]),
            "MetaSeg_gbdt-stability": av10.auroc(y[idx], sm["MetaSeg_gbdt"][idx]) - av10.auroc(y[idx], sm["stability"][idx]),
            "MetaSeg_gbdt-conf": av10.auroc(y[idx], sm["MetaSeg_gbdt"][idx]) - av10.auroc(y[idx], sm["conf"][idx]),
        },
        nboot=nboot,
    )
    out["hq"]["KSDD2"] = {k: _eval_with_calib(yte, v) for k, v in sc_k.items()}
    out["hq"]["KSDD2"]["ci"] = cis_k
    print(
        f"MetaSeg hq/KSDD2: T1L={out['hq']['KSDD2']['T1L_gbdt']['auroc']:.3f} | "
        f"MetaSeg={out['hq']['KSDD2']['MetaSeg_gbdt']['auroc']:.3f} | "
        f"T1L+MS={out['hq']['KSDD2']['T1L_plus_MetaSeg_gbdt']['auroc']:.3f}",
        flush=True,
    )

    # Also record SAM 1 MetaSeg quick comparison
    F_s1 = av10.target_frame(m_all, "sam1")
    FK_s1 = av10.target_frame(k_all, "sam1")
    for col in METASEG_SAM1:
        F_s1[col] = m_all[col].to_numpy(float)
        FK_s1[col] = k_all[col].to_numpy(float)
    fsets_s1 = {"MetaSeg": METASEG_SAM1, "T1L_plus_MetaSeg": av10.T1L + METASEG_SAM1}
    for su in av10.SUITES:
        f = F_s1[F_s1.suite == su].reset_index(drop=True)
        y = (f.iou_full < 0.5).to_numpy()
        g = f.category.to_numpy()
        rec = {}
        for fname, cols in fsets_s1.items():
            pg, pl = av10.loco(f[cols].to_numpy(float), y, g)
            rec[f"{fname}_gbdt"] = _eval_with_calib(y, pg)
            rec[f"{fname}_lr"] = _eval_with_calib(y, pl)
        out["sam1"][su] = rec
    rec_k = {}
    ys1_tr = (F_s1.iou_full < 0.5).to_numpy()
    ys1_te = (FK_s1.iou_full < 0.5).to_numpy()
    for fname, cols in fsets_s1.items():
        pg, pl, _, _, _ = av10.fit_predict(F_s1[cols].to_numpy(float), ys1_tr, FK_s1[cols].to_numpy(float))
        rec_k[f"{fname}_gbdt"] = _eval_with_calib(ys1_te, pg)
        rec_k[f"{fname}_lr"] = _eval_with_calib(ys1_te, pl)
    out["sam1"]["KSDD2"] = rec_k

    P_out = P.copy()
    P_out["MetaSeg_gbdt"] = ms_hq_loco
    P_out["T1L_plus_MetaSeg_gbdt"] = ms_hq_plus_loco
    PK_out = dict(PK)
    pk_hq = PK["hq"].copy()
    pk_hq["MetaSeg_gbdt"] = sc_k["MetaSeg_gbdt"]
    pk_hq["T1L_plus_MetaSeg_gbdt"] = sc_k["T1L_plus_MetaSeg_gbdt"]
    PK_out["hq"] = pk_hq

    return out, P_out, PK_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "results_v12" / "analysis")
    ap.add_argument("--v11-dir", type=Path, default=ROOT / "results_v11" / "analysis")
    ap.add_argument("--sam1-dir", type=Path, default=ROOT / "results_v12" / "sam1_metaseg")
    ap.add_argument("--nboot", type=int, default=10000)
    a = ap.parse_args()

    av10.NBOOT = a.nboot
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    d, ndup = av10.load_tiers([str(ROOT / "results_v10" / "tiers" / "tiers_main.csv")])
    dk, _ = av10.load_tiers([str(ROOT / "results_v10" / "tiers" / "tiers_ksdd2.csv")])
    av10.SUITES = [x for x in av10.SUITES if x in set(d.suite)]

    R = json.loads((a.v11_dir / "v11_results.json").read_text(encoding="utf-8"))
    P = pd.read_csv(a.v11_dir / "loco_predictions_v11.csv")
    PK = {
        "sam": pd.read_csv(a.v11_dir / "ksdd2_predictions_sam_v11.csv"),
        "hq": pd.read_csv(a.v11_dir / "ksdd2_predictions_hq_v11.csv"),
    }
    sm_main = pd.read_csv(a.sam1_dir / "sam1_metaseg_main.csv")
    sm_ks = pd.read_csv(a.sam1_dir / "sam1_metaseg_ksdd2.csv")

    assert len(d) == 14948 and ndup == 0 and len(dk) == 1536
    assert len(sm_main) == 14948 and len(sm_ks) == 1536

    # Attach Click-rev vs random deltas cleanly in cost_v12
    for reg in ("pooled", "tight_pad10", "coarse_pad50_jitter"):
        for t in ("sam", "hq"):
            ic = R["cost_v10"][reg][t]["interactive_cases"]
            for tp_key, case_dict in ic.items():
                av10._attach_random_deltas(case_dict, ["T1L_gbdt", "stability", "conf"])

    R["sam1_control"] = compute_sam1_control(d, dk, sm_main, sm_ks, nboot=a.nboot)
    R["prob_calibration_v12"], P, PK = compute_prob_calibration_v12(d, dk, P, PK, nboot=a.nboot)
    R["t1l_noArea"], P, PK = compute_t1l_noArea(d, dk, P, PK, nboot=a.nboot)
    R["metaseg_comparison"], P, PK = compute_metaseg_comparison(d, dk, sm_main, sm_ks, P, PK, nboot=a.nboot)

    P.to_csv(out / "loco_predictions_v12.csv", index=False)
    PK["sam"].to_csv(out / "ksdd2_predictions_sam_v12.csv", index=False)
    PK["hq"].to_csv(out / "ksdd2_predictions_hq_v12.csv", index=False)
    (out / "v12_results.json").write_text(json.dumps(R, indent=1, default=float), encoding="utf-8")
    print("SAVED V12 analysis ->", out / "v12_results.json", flush=True)


if __name__ == "__main__":
    main()
