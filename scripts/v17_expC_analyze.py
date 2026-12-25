"""V17 Experiment C: detector boxes as the main setting (ANALYSIS_PLAN.md, Experiment C). Uses the outputs of Experiment A.

Per split (101-105) and segmentation model (hq, sam):
 1. Combiner choice from TRAINING data only: detector boxes of the split's own seed_train images, labelled by 3-fold
    cross-fitting (crossfit_<t>_regions_scored.csv, column split = cf0/cf1/cf2). Candidates fixed in advance:
      c1 Eq. (4) with GBDT T1-L: 1 - p_det (1 - P_T1L,GBDT)          (risk_joint_gbdt)
      c2 Eq. (4) with LR T1-L                                         (risk_joint_lr)
      c3 logistic stacking of [P_T1L,GBDT, p_det] (StandardScaler + LogisticRegression C=1.0); for the choice it is
         evaluated out of fold over the three cross-fit folds, for the pool it is refitted on all cross-fit boxes
      c4 two-stage 15 % / 15 %: the 15 % lowest detector confidence, then the 15 % highest T1-L risk among the rest
    Criterion: recall of erroneous masks (IoU < 0.5 with the matched GT region; every false box is erroneous) among the
    30 % highest-risk boxes, all boxes. Candidates within 0.01 of the best are tied; the simplest wins (c1 < c2 < c4 < c3).
 2. The chosen combiner is evaluated once on the pool, next to T1-L, stability, native score, detector confidence and
    the four candidates, for three subsets: all boxes, hit boxes (box_has_gt = 1) and false boxes (box_has_gt = 0),
    at every OK-image regime of Section 4.7 (0 % is primary).
 3. Exploratory ("when to use which signal"): per split x model x dataset cell of the pool (0 % OK), the signal with
    the best recall at 30 % and the T1-L minus best-alternative difference, related to quantities known before review:
    false-box share on the cross-fitted seed boxes of that dataset, model, dataset, mean native score and mean detector
    confidence of the pool boxes. Labelled exploratory; becomes the revised Table 12.
Outputs: results_v17/C/ (combiner_choice.csv, pool_routing.csv, pool_routing_summary.csv, when_to_use_cells.csv,
when_to_use_summary.json, table12_draft.csv). --root / --out are for code tests only.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
A = ROOT / "results_v17" / "A"
OUT = ROOT / "results_v17" / "C"
MODELS = ("hq", "sam")
BUDGET, TIE = 0.30, 0.01
ORDER = ["c1", "c2", "c4", "c3"]
SIGNALS = {"T1L": "risk_t1l_gbdt", "stability": "risk_stab", "native": "risk_conf", "detconf": "risk_det",
           "c1": "risk_joint_gbdt", "c2": "risk_joint_lr", "c3": "risk_c3"}
SET_BASED = ("c4",)
STACK = ["risk_t1l_gbdt", "det_conf"]


def labels(df):
    y_bad = df.iou_region.to_numpy(float) < 0.5
    y_fp = df.box_has_gt.to_numpy(int) == 0
    return y_bad, y_fp


def top_set(df, sig: str) -> np.ndarray:
    k = round(BUDGET * len(df))
    if sig == "c4":
        k1 = round(0.15 * len(df))
        o1 = np.argsort(-df["risk_det"].to_numpy(float), kind="stable")[:k1]
        rest = np.setdiff1d(np.arange(len(df)), o1)
        o2 = rest[np.argsort(-df["risk_t1l_gbdt"].to_numpy(float)[rest], kind="stable")[:k - k1]]
        return np.concatenate([o1, o2])
    return np.argsort(-df[SIGNALS[sig]].to_numpy(float), kind="stable")[:k]


def recall30(df, sig) -> float:
    y_bad, _ = labels(df)
    top = top_set(df, sig)
    return float(y_bad[top].sum() / max(1, y_bad.sum()))


def stacker():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))


def choose(cf: pd.DataFrame) -> dict:
    cf = cf.reset_index(drop=True).copy()
    y_bad, _ = labels(cf)
    oof = np.full(len(cf), np.nan)
    folds = sorted(cf["split"].unique())
    for f in folds:
        te = (cf["split"] == f).to_numpy()
        if len(np.unique(y_bad[~te])) < 2:
            continue
        oof[te] = stacker().fit(cf.loc[~te, STACK].to_numpy(float), y_bad[~te]).predict_proba(cf.loc[te, STACK].to_numpy(float))[:, 1]
    cf["risk_c3"] = np.nan_to_num(oof, nan=0.0)
    rec = {c: recall30(cf, c) for c in ORDER}
    best = max(rec.values())
    chosen = next(c for c in ORDER if rec[c] >= best - TIE)
    return {"recall30": rec, "chosen": chosen, "n_boxes": int(len(cf)), "n_images": int(cf.id.nunique()),
            "false_box_share": float(labels(cf)[1].mean()), "error_rate": float(y_bad.mean()), "c3_folds": folds}


def ok_ids(ok_imgs: pd.DataFrame, n_ok: int) -> set:
    if n_ok >= len(ok_imgs):
        return set(ok_imgs.id)
    r = random.Random(2026)  # same stratified sampler as V16 / v17_expA_analyze.py
    mv = sorted(ok_imgs[ok_imgs.suite == "MVTec_AD"].id)
    mt = sorted(ok_imgs[ok_imgs.suite == "Magnetic_Tile"].id)
    n_mv = round(n_ok * len(mv) / max(1, len(ok_imgs)))
    return set(r.sample(mv, n_mv)) | set(r.sample(mt, n_ok - n_mv)) if n_ok else set()


def eval_signals(comb: pd.DataFrame, base: dict) -> list[dict]:
    y_bad, y_fp = labels(comb)
    hit = ~y_fp
    rows = []
    for s in list(SIGNALS) + list(SET_BASED):
        top = top_set(comb, s)
        r = dict(base, signal=s, recall_err_at30=float(y_bad[top].sum() / max(1, y_bad.sum())), prec_at30=float(y_bad[top].mean()),
                 recall_hit_err_at30=float((y_bad & hit)[top].sum() / max(1, (y_bad & hit).sum())),
                 falsebox_caught_at30=float(y_fp[top].sum() / max(1, y_fp.sum())) if y_fp.any() else np.nan)
        if s not in SET_BASED:
            v = comb[SIGNALS[s]].to_numpy(float)
            ok = lambda y: 0 < y.mean() < 1  # noqa: E731
            r["auroc_all"] = float(roc_auc_score(y_bad, v)) if ok(y_bad) else np.nan
            r["auprc_all"] = float(average_precision_score(y_bad, v)) if ok(y_bad) else np.nan
            r["auroc_hit"] = float(roc_auc_score(y_bad[hit], v[hit])) if hit.any() and ok(y_bad[hit]) else np.nan
            r["auroc_falsebox_vs_hit"] = float(roc_auc_score(y_fp, v)) if ok(y_fp) else np.nan
        rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=A)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    splits = sorted(int(p.name.split("_")[1]) for p in a.root.glob("split_*") if (p / "crossfit_hq_regions_scored.csv").is_file())
    if not splits:
        raise SystemExit("no split has cross-fitted boxes yet (crossfit phase of Experiment A)")
    choice_rows, pool_rows, cells = [], [], []
    for sp in splits:
        d = a.root / f"split_{sp}"
        ok_imgs = pd.read_csv(d / "ok_images.csv") if (d / "ok_images.csv").is_file() else pd.DataFrame(columns=["id", "suite"])
        for t in MODELS:
            cf = pd.read_csv(d / f"crossfit_{t}_regions_scored.csv")
            ch = choose(cf)
            choice_rows.append({"split": sp, "model": t, **{f"recall30_{k}": v for k, v in ch["recall30"].items()},
                                **{k: v for k, v in ch.items() if k not in ("recall30", "c3_folds")}})
            st = stacker().fit(cf[STACK].to_numpy(float), labels(cf)[0])
            pool = pd.read_csv(d / f"pool_{t}_regions_scored.csv")
            ok = pd.read_csv(d / f"ok_{t}_regions_scored.csv") if (d / f"ok_{t}_regions_scored.csv").is_file() else pool.iloc[0:0]
            n_pool = int(pd.read_csv(d / f"pool_{t}_images.csv").shape[0])
            for regime, n_ok in (("0%", 0), ("50%", n_pool), ("66.7%", 2 * n_pool), ("77.4%", len(ok_imgs))):
                if n_ok > len(ok_imgs):
                    continue
                comb = pd.concat([pool, ok[ok.id.isin(ok_ids(ok_imgs, n_ok))]], ignore_index=True)
                comb["risk_c3"] = st.predict_proba(comb[STACK].to_numpy(float))[:, 1]
                base = {"split": sp, "model": t, "ok_share": regime, "chosen": ch["chosen"], "n_boxes": len(comb),
                        "false_box_share": float(labels(comb)[1].mean()), "error_rate": float(labels(comb)[0].mean())}
                rows = eval_signals(comb, base)
                for r in rows:
                    r["is_chosen"] = r["signal"] == ch["chosen"]
                pool_rows += rows
                if regime == "0%":
                    for ds, g in comb.groupby("suite"):
                        g = g.reset_index(drop=True)
                        rc = {s: recall30(g, s) for s in list(SIGNALS) + list(SET_BASED)}
                        alt = {k: v for k, v in rc.items() if k != "T1L"}
                        best_alt = max(alt, key=lambda k: (alt[k], -list(alt).index(k)))
                        cfg = cf[cf.suite == ds]
                        cells.append({"split": sp, "model": t, "dataset": ds, "n_boxes": len(g),
                                      "best_signal": max(rc, key=lambda k: (rc[k], -list(rc).index(k))),
                                      "t1l_recall30": rc["T1L"], "best_alt": best_alt, "best_alt_recall30": alt[best_alt],
                                      "t1l_minus_best_alt": rc["T1L"] - alt[best_alt],
                                      **{f"recall30_{k}": v for k, v in rc.items()},
                                      "pre_false_box_share_seed": float(labels(cfg)[1].mean()) if len(cfg) else np.nan,
                                      "pre_mean_native": float(g.conf.mean()), "pre_mean_det_conf": float(g.det_conf.mean()),
                                      "post_false_box_share_pool": float(labels(g)[1].mean()), "post_error_rate_pool": float(labels(g)[0].mean())})
    C = pd.DataFrame(choice_rows)
    P = pd.DataFrame(pool_rows)
    W = pd.DataFrame(cells)
    C.to_csv(a.out / "combiner_choice.csv", index=False)
    P.to_csv(a.out / "pool_routing.csv", index=False)
    W.to_csv(a.out / "when_to_use_cells.csv", index=False)
    # summary over splits: mean, SD, t-interval (split = unit), and difference to T1-L per split
    summ = []
    metrics = ["recall_err_at30", "recall_hit_err_at30", "falsebox_caught_at30", "prec_at30", "auroc_all", "auroc_hit", "auroc_falsebox_vs_hit"]
    for (t, reg, s), g in P.groupby(["model", "ok_share", "signal"]):
        t1 = P[(P.model == t) & (P.ok_share == reg) & (P.signal == "T1L")].set_index("split")
        rec = {"model": t, "ok_share": reg, "signal": s, "k_splits": int(g.split.nunique())}
        for m in metrics:
            v = g.set_index("split")[m].dropna()
            if not len(v):
                continue
            rec[f"{m}_mean"], rec[f"{m}_sd"] = float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else np.nan
            dlt = (v - t1[m].reindex(v.index)).dropna()
            if len(dlt) > 1 and s != "T1L":
                h = stats.t.ppf(0.975, len(dlt) - 1) * dlt.std(ddof=1) / np.sqrt(len(dlt))
                rec[f"{m}_minus_T1L_mean"], rec[f"{m}_minus_T1L_ci95"] = float(dlt.mean()), [float(dlt.mean() - h), float(dlt.mean() + h)]
                rec[f"{m}_n_splits_above_T1L"] = int((dlt > 0).sum())
        summ.append(rec)
    S = pd.DataFrame(summ)
    S.to_csv(a.out / "pool_routing_summary.csv", index=False)
    # chosen combiner vs T1-L, split level (primary C comparison)
    ch_vs = []
    for t in MODELS:
        for reg in P.ok_share.unique():
            q = P[(P.model == t) & (P.ok_share == reg)]
            dd = (q[q.is_chosen].set_index("split").recall_err_at30 - q[q.signal == "T1L"].set_index("split").recall_err_at30).dropna()
            ch_vs.append({"model": t, "ok_share": reg, "chosen_per_split": q[q.is_chosen].set_index("split").signal.to_dict(),
                          "chosen_minus_T1L_recall30": dd.round(4).to_dict(), "mean": float(dd.mean()) if len(dd) else None,
                          "n_splits_chosen_better": int((dd > 0).sum())})
    # exploratory relations
    expl = {"label": "exploratory", "n_cells": int(len(W)), "best_signal_counts": W.best_signal.value_counts().to_dict(),
            "best_signal_by_model_dataset": {f"{m}/{ds}": g.best_signal.value_counts().to_dict() for (m, ds), g in W.groupby(["model", "dataset"])},
            "spearman_t1l_minus_best_alt": {}}
    for c in ("pre_false_box_share_seed", "pre_mean_native", "pre_mean_det_conf"):
        x = W[[c, "t1l_minus_best_alt"]].dropna()
        if len(x) > 3:
            r, p = stats.spearmanr(x[c], x["t1l_minus_best_alt"])
            expl["spearman_t1l_minus_best_alt"][c] = {"rho": float(r), "p_uncorrected": float(p), "n": int(len(x))}
    expl["mean_t1l_minus_best_alt_by_model_dataset"] = {f"{k[0]}/{k[1]}": float(v) for k, v in W.groupby(["model", "dataset"]).t1l_minus_best_alt.mean().items()}
    (a.out / "when_to_use_summary.json").write_text(json.dumps({"chosen_vs_t1l": ch_vs, "exploratory": expl}, indent=1, default=str), encoding="utf-8")
    # draft Table 12: which signal is best, grouped by quantities known before review
    if len(W):
        W["false_box_level"] = np.where(W.pre_false_box_share_seed > W.pre_false_box_share_seed.median(), "above median", "at or below median")
        T = (W.groupby(["model", "dataset", "false_box_level"])
             .agg(n_cells=("split", "size"), best=("best_signal", lambda s: ", ".join(f"{k} {v}" for k, v in s.value_counts().items())),
                  t1l_minus_best_alt_mean=("t1l_minus_best_alt", "mean"), seed_false_box_share=("pre_false_box_share_seed", "mean"))
             .reset_index())
        T.to_csv(a.out / "table12_draft.csv", index=False)
    print(C[["split", "model", "chosen"] + [f"recall30_{c}" for c in ORDER]].to_string(index=False))
    print(json.dumps(ch_vs, indent=1, default=str)[:1500])


if __name__ == "__main__":
    main()
