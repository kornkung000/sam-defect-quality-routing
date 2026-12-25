"""V17 Experiment A analysis (statistics fixed in results_v17/ANALYSIS_PLAN.md before any result was seen).

Inputs : results_v17/A/split_*/hitl_downstream.csv, pool_*_regions_scored.csv, ok_*_regions_scored.csv, ok_images.csv
Outputs: results_v17/A/analysis/
  downstream_contrasts.csv / .json : T1-L minus each other arm, per model x metric
      - per-split effect (mean over training seeds), mean over splits, two-level bootstrap 95% CI
        (resample splits, then seeds within split; 10,000 reps; percentile), split-level paired t-test (df = K-1),
        Holm over the 5 confirmatory contrasts (rand, conf, stab, detconf, joint), sign count, MDE at 80% power
      - MixedLM (REML): value ~ arm, random intercept for split and variance component for seed within split
  arm_means.csv            : mean +- SD of every arm per split and pooled
  routing_by_split.csv     : Section 4.7 routing metrics per split, model, defect-free share and box subset
Primary metric: seg_map50_all. Everything else is secondary.
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
A = ROOT / "results_v17" / "A"
OUT = A / "analysis"
METRICS = [f"seg_map50_{t}" for t in ("all", "MVTec_AD", "Magnetic_Tile")] + [f"seg_map50_95_{t}" for t in ("all", "MVTec_AD", "Magnetic_Tile")]
PRIMARY = "seg_map50_all"
CONFIRM = ["rand_b30", "conf_b30", "stab_b30", "detconf_b30", "joint_b30"]
OTHER = ["nonempty_b0", "gt100"]
NBOOT = 10000


def holm(p: dict) -> dict:
    order = sorted(p.items(), key=lambda kv: kv[1])
    m, run, out = len(order), 0.0, {}
    for i, (k, v) in enumerate(order):
        run = max(run, min(1.0, (m - i) * v))
        out[k] = run
    return out


def two_level_boot(diff: dict[int, np.ndarray], rng) -> tuple[float, float]:
    """diff: split -> array of per-seed paired differences."""
    keys = list(diff)
    reps = np.empty(NBOOT)
    for b in range(NBOOT):
        ks = rng.choice(keys, len(keys), replace=True)
        reps[b] = np.mean([rng.choice(diff[k], len(diff[k]), replace=True).mean() for k in ks])
    return float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))


def mixed_model(sub: pd.DataFrame, metric: str, ref: str = "t1l_b30") -> dict:
    import statsmodels.formula.api as smf
    d = sub.copy()
    d["arm"] = pd.Categorical(d["arm"], categories=[ref] + sorted(a for a in d.arm.unique() if a != ref))
    d["y"] = d[metric].astype(float)
    try:
        m = smf.mixedlm("y ~ arm", d, groups=d["split"], re_formula="1", vc_formula={"seed": "0 + C(seed)", "arm_in_split": "0 + C(arm)"}).fit(reml=True)
        ci = m.conf_int()
        out = {}
        for name in m.params.index:
            if name.startswith("arm[T."):
                a = name[6:-1]
                # coefficient = arm minus T1-L; report T1-L minus arm
                out[a] = {"t1l_minus_arm": float(-m.params[name]), "ci95": [float(-ci.loc[name, 1]), float(-ci.loc[name, 0])], "p": float(m.pvalues[name])}
        out["_var_split"] = float(m.cov_re.iloc[0, 0])
        out["_vcomp"] = {n: float(v) for n, v in zip(m.model.exog_vc.names, m.vcomp)}
        out["_var_resid"] = float(m.scale)
        out["_converged"] = bool(m.converged)
        return out
    except Exception as e:  # report, never hide
        return {"_error": repr(e)}


def downstream(rows: pd.DataFrame) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    rng = np.random.default_rng(2026)
    K = rows.split.nunique()
    out, J = [], {}
    means = (rows.groupby(["model", "split", "arm"])[METRICS].mean().reset_index())
    pooled = rows.groupby(["model", "arm"])[METRICS].agg(["mean", "std"]).reset_index()
    pooled.columns = ["_".join(c).strip("_") for c in pooled.columns]
    for t in sorted(rows.model.unique()):
        R = rows[rows.model == t]
        for met in METRICS:
            raw_p, recs = {}, {}
            mm = mixed_model(R, met)
            for other in CONFIRM + OTHER:
                diff, per_split = {}, {}
                for sp, g in R.groupby("split"):
                    a = g[g.arm == "t1l_b30"].set_index("seed")[met]
                    b = g[g.arm == other].set_index("seed")[met]
                    common = sorted(set(a.index) & set(b.index))
                    if not common:
                        continue
                    diff[sp] = (a.loc[common] - b.loc[common]).to_numpy(float)
                    per_split[sp] = float(diff[sp].mean())
                if len(per_split) < 2:
                    continue
                v = np.array(list(per_split.values()))
                tt = stats.ttest_1samp(v, 0.0)
                sd = float(v.std(ddof=1))
                k = len(v)
                mde = float((stats.t.ppf(0.975, k - 1) + stats.t.ppf(0.80, k - 1)) * sd / np.sqrt(k))
                lo, hi = two_level_boot(diff, rng)
                rec = {"model": t, "metric": met, "contrast": f"t1l_b30 - {other}", "n_splits": k,
                       "n_seeds_per_split": int(np.median([len(x) for x in diff.values()])),
                       "effect_mean": float(v.mean()), "boot_ci_lo": lo, "boot_ci_hi": hi,
                       "per_split": json.dumps({str(s): round(x, 4) for s, x in per_split.items()}),
                       "splits_t1l_better": int((v > 0).sum()), "splits_tied": int((v == 0).sum()),
                       "t_split": float(tt.statistic), "p_split": float(tt.pvalue), "sd_split": sd, "mde80": mde,
                       "mixed_effect": mm.get(other, {}).get("t1l_minus_arm"), "mixed_ci": json.dumps(mm.get(other, {}).get("ci95")),
                       "mixed_p": mm.get(other, {}).get("p"), "confirmatory": other in CONFIRM}
                recs[other] = rec
                if other in CONFIRM:
                    raw_p[other] = rec["p_split"]
            for k_, ph in holm(raw_p).items():
                recs[k_]["p_split_holm"] = ph
            out += list(recs.values())
            J[f"{t}/{met}"] = {"contrasts": recs, "mixed_model_variance": {k: v for k, v in mm.items() if k.startswith("_")}}
    return pd.DataFrame(out), J, (means, pooled)


def routing(split: int, t: str) -> list[dict]:
    d = A / f"split_{split}"
    pool = pd.read_csv(d / f"pool_{t}_regions_scored.csv")
    pool["is_ok_image"] = 0
    okp = d / f"ok_{t}_regions_scored.csv"
    ok = pd.read_csv(okp) if okp.is_file() else pool.iloc[0:0]
    ok["is_ok_image"] = 1
    ok_imgs = pd.read_csv(d / "ok_images.csv") if (d / "ok_images.csv").is_file() else pd.DataFrame(columns=["id", "suite"])
    n_pool = int(pd.read_csv(d / f"pool_{t}_images.csv").shape[0])
    rows = []
    sig = {"T1L": "risk_t1l_gbdt", "native": "risk_conf", "stability": "risk_stab", "detconf": "risk_det", "joint_gbdt": "risk_joint_gbdt", "joint_lr": "risk_joint_lr"}
    for name, n_ok in [("0%", 0), ("50%", n_pool), ("66.7%", 2 * n_pool), ("77.4%", len(ok_imgs))]:
        if n_ok > len(ok_imgs):
            continue
        if n_ok == len(ok_imgs):
            ids = set(ok_imgs.id)
        else:  # same stratified sampler as V16 (seed 2026)
            import random
            r = random.Random(2026)
            mv = sorted(ok_imgs[ok_imgs.suite == "MVTec_AD"].id)
            mt = sorted(ok_imgs[ok_imgs.suite == "Magnetic_Tile"].id)
            n_mv = round(n_ok * len(mv) / max(1, len(ok_imgs)))
            ids = set(r.sample(mv, n_mv)) | set(r.sample(mt, n_ok - n_mv)) if n_ok else set()
        comb = pd.concat([pool, ok[ok.id.isin(ids)]], ignore_index=True)
        y_bad = (comb.iou_region.to_numpy(float) < 0.5)
        y_fp = (comb.box_has_gt.to_numpy(int) == 0)
        hit = ~y_fp
        k30 = round(0.30 * len(comb))
        base = {"split": split, "model": t, "ok_share": name, "n_ok_images": len(ids), "n_regions": len(comb),
                "false_box_share": float(y_fp.mean()), "err_rate_all": float(y_bad.mean()),
                "err_rate_hit": float(y_bad[hit].mean()) if hit.any() else np.nan}
        for s, c in sig.items():
            r_ = comb[c].to_numpy(float)
            rec = dict(base, signal=s)
            rec["auroc_all"] = float(roc_auc_score(y_bad, r_)) if 0 < y_bad.mean() < 1 else np.nan
            rec["auprc_all"] = float(average_precision_score(y_bad, r_)) if 0 < y_bad.mean() < 1 else np.nan
            yh = y_bad[hit]
            rec["auroc_hit"] = float(roc_auc_score(yh, r_[hit])) if 0 < yh.mean() < 1 else np.nan
            rec["auroc_falsebox_vs_hit"] = float(roc_auc_score(y_fp, r_)) if 0 < y_fp.mean() < 1 else np.nan
            top = np.argsort(-r_, kind="stable")[:k30]
            ye_def = y_bad & hit
            rec["prec_at30"] = float(y_bad[top].mean())
            rec["recall_def_err_at30"] = float(ye_def[top].sum() / max(1, ye_def.sum()))
            rec["falsebox_caught_at30"] = float(y_fp[top].sum() / max(1, y_fp.sum()))
            rows.append(rec)
        # two-stage 15%/15% (V16 definition): lowest det_conf first, remaining budget by T1-L among the rest
        k1 = round(0.15 * len(comb))
        o1 = np.argsort(-comb["risk_det"].to_numpy(float), kind="stable")[:k1]
        rest = np.setdiff1d(np.arange(len(comb)), o1)
        o2 = rest[np.argsort(-comb["risk_t1l_gbdt"].to_numpy(float)[rest], kind="stable")[:k30 - k1]]
        top = np.concatenate([o1, o2])
        ye_def = y_bad & hit
        rows.append(dict(base, signal="two_stage_15_15", prec_at30=float(y_bad[top].mean()),
                         recall_def_err_at30=float(ye_def[top].sum() / max(1, ye_def.sum())),
                         falsebox_caught_at30=float(y_fp[top].sum() / max(1, y_fp.sum()))))
    return rows


def main():
    global A, OUT
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=A, help="results_v17/A (default); another folder only for code tests")
    a = ap.parse_args()
    A, OUT = a.root, a.root / "analysis"
    OUT.mkdir(parents=True, exist_ok=True)
    splits = sorted(int(p.name.split("_")[1]) for p in A.glob("split_*") if (p / "hitl_downstream.csv").is_file())
    rows = pd.concat([pd.read_csv(A / f"split_{s}" / "hitl_downstream.csv") for s in splits], ignore_index=True)
    complete = rows.groupby(["split", "model"]).size()
    C, J, (means, pooled) = downstream(rows)
    C.to_csv(OUT / "downstream_contrasts.csv", index=False)
    means.to_csv(OUT / "arm_means_by_split.csv", index=False)
    pooled.to_csv(OUT / "arm_means_pooled.csv", index=False)
    R = []
    for s in splits:
        for t in ("hq", "sam"):
            if (A / f"split_{s}" / f"pool_{t}_regions_scored.csv").is_file():
                R += routing(s, t)
    pd.DataFrame(R).to_csv(OUT / "routing_by_split.csv", index=False)
    import statsmodels
    meta = {"splits": splits, "runs_per_split_model": {f"{a}/{b}": int(v) for (a, b), v in complete.items()},
            "primary_metric": PRIMARY, "confirmatory_contrasts": CONFIRM, "nboot": NBOOT, "bootstrap_seed": 2026,
            "statsmodels": statsmodels.__version__, "python": sys.version, "contrasts": J}
    (OUT / "downstream_contrasts.json").write_text(json.dumps(meta, indent=1, default=str), encoding="utf-8")
    if C.empty:
        print("fewer than two splits with results: no contrasts yet")
        return
    prim = C[C.metric == PRIMARY][["model", "contrast", "effect_mean", "boot_ci_lo", "boot_ci_hi", "splits_t1l_better", "n_splits", "p_split", "p_split_holm", "mde80", "mixed_effect", "mixed_p"]]
    print(prim.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
