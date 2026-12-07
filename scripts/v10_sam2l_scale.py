"""PaperV10 Step 3: Backbone Scale-Control Summary for SAM 2.1-Large (224M params).

Copies the V9 4-dataset SAM 2.1-L per-region log to results_v10/sam2l/ (asserting 0 <= solidity <= 1
with zero clipping) and recomputes leak-free cross-backbone transfer (SAM 2.1-S -> SAM 2.1-L)
using the exact discrete raster solidity SAM 2.1-S tier table in results_v10/tiers/tiers_main.csv.

Usage (repo root):
  .venv/Scripts/python.exe scripts/v10_sam2l_scale.py --out results_v10/sam2l
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import analyze_v10 as av10  # noqa: E402


def summarize(csv_path: Path, out_dir: Path, sam_s_tiers: Path) -> None:
    df = pd.read_csv(csv_path)
    df = df.drop_duplicates(["id", "condition", "region"], keep="last").reset_index(drop=True)
    raw_sol = df["samL_solidity"].to_numpy(float)
    assert int(np.sum(raw_sol > 1.0)) == 0 and int(np.sum(raw_sol < 0.0)) == 0, "samL_solidity out of [0, 1]"

    main_df = df[df.suite != "KSDD2"]
    res = {
        "n_rows": int(len(df)),
        "n_main_rows": int(len(main_df)),
        "samL_solidity_gt_1": 0,
        "pooled_main_erroneous_box": float((main_df.samL_iou_full < 0.5).mean()) if len(main_df) else None,
        "pooled_main_erroneous_centre_click": float((main_df.samL_click_iou_full < 0.5).mean()) if len(main_df) else None,
        "pooled_main_erroneous_oracle3": float((main_df.samL_oracle3_iou_full < 0.5).mean()) if len(main_df) else None,
        "suites": {},
        "quality_estimation": {},
    }
    CONDS = ["pad10", "pad30", "pad50", "jitter"]
    meths = {
        "samL_box": "samL_iou_full",
        "samL_centre_click": "samL_click_iou_full",
        "samL_oracle3": "samL_oracle3_iou_full",
    }
    for suite in ["MVTec_AD", "VisA", "Magnetic_Tile", "KSDD2"]:
        sub = df[df.suite == suite]
        if len(sub) == 0:
            continue
        res["suites"][suite] = {
            "images": int(sub.id.nunique()),
            "regions_per_condition": int((sub.condition == "pad10").sum()),
            "pooled_erroneous_box": float((sub.samL_iou_full < 0.5).mean()),
            "pooled_erroneous_oracle3": float((sub.samL_oracle3_iou_full < 0.5).mean()),
            "conditions": {},
        }
        for cc in CONDS:
            f = sub[sub.condition == cc]
            cdict = {}
            for mk, col in meths.items():
                v = f[col].to_numpy(float)
                if suite != "KSDD2":
                    cm = f.groupby("category")[col].mean().to_numpy(float)
                    rng = np.random.default_rng(2026)
                    draws = cm[rng.integers(0, len(cm), size=(10000, len(cm)))].mean(axis=1)
                    ci = (float(np.nanpercentile(draws, 2.5)), float(np.nanpercentile(draws, 97.5)))
                    cdict[mk] = {
                        "macro_mean_iou": float(cm.mean()),
                        "region_mean_iou": float(np.mean(v)),
                        "ci": ci,
                        "share_below_0.5": float(np.mean(v < 0.5)),
                    }
                else:
                    ids = f.id.to_numpy()
                    ci = av10.cluster_boot(ids, lambda idx, v=v: {"m": float(np.mean(v[idx]))}, nboot=10000)["m"]
                    cdict[mk] = {
                        "region_mean_iou": float(np.mean(v)),
                        "ci_image_boot": ci,
                        "share_below_0.5": float(np.mean(v < 0.5)),
                    }
            res["suites"][suite]["conditions"][cc] = cdict

    # Leak-free cross-backbone transfer: train on V10 SAM 2.1-S strictly excluding target suite
    d_s, _ = av10.load_tiers([str(sam_s_tiers)])
    Fs = av10.target_frame(d_s, "sam")

    transfer_plans = [
        ("MVTec_AD", ["VisA", "Magnetic_Tile"], "VisA+MT (S) -> MVTec_AD (L)"),
        ("VisA", ["MVTec_AD", "Magnetic_Tile"], "MVTec+MT (S) -> VisA (L)"),
        ("Magnetic_Tile", ["MVTec_AD", "VisA"], "MVTec+VisA (S) -> MT (L)"),
        ("KSDD2", ["MVTec_AD", "VisA", "Magnetic_Tile"], "All-3 (S) -> KSDD2 (L)"),
    ]
    for suite, train_suites, desc in transfer_plans:
        f = df[df.suite == suite].reset_index(drop=True)
        if len(f) == 0:
            continue
        ftr = Fs[Fs.suite.isin(train_suites)].reset_index(drop=True)
        ytr = (ftr.iou_full < 0.5).to_numpy()
        Xtr = ftr[av10.T1L].to_numpy(float)

        y = (f.samL_iou_full < 0.5).to_numpy()
        X = f[[f"samL_{k}" for k in av10.T1L]].to_numpy(float)
        pg, pl, _, _, _ = av10.fit_predict(Xtr, ytr, X)
        pens = 0.5 * (pg + pl)
        s_conf = -f["samL_conf"].to_numpy(float)
        s_stab = -f["samL_stability"].to_numpy(float)
        s_ins = -f["samL_inside_frac"].to_numpy(float)

        sc = {
            "train_desc": desc,
            "T1L_gbdt_from_samS": av10.summary(y, pg),
            "T1L_lr_from_samS": av10.summary(y, pl),
            "T1L_ens_from_samS": av10.summary(y, pens),
            "conf": av10.summary(y, s_conf),
            "stability": av10.summary(y, s_stab),
            "inside_frac": av10.summary(y, s_ins),
        }
        groups = f.id.to_numpy() if suite == "KSDD2" else f.category.to_numpy()
        score_map = {
            "T1L_gbdt_from_samS": pg,
            "T1L_lr_from_samS": pl,
            "T1L_ens_from_samS": pens,
            "conf": s_conf,
            "stability": s_stab,
        }

        def bfn(idx, y=y, sm=score_map):
            o = {k: av10.auroc(y[idx], v[idx]) for k, v in sm.items()}
            for m in ("T1L_gbdt_from_samS", "T1L_lr_from_samS", "T1L_ens_from_samS"):
                o[f"{m}-conf"] = o[m] - o["conf"]
                o[f"{m}-stability"] = o[m] - o["stability"]
            return o

        sc["ci"] = av10.cluster_boot(groups, bfn, nboot=10000)
        sc["ci_cluster"] = "image" if suite == "KSDD2" else "category"

        if suite == "KSDD2":
            fmt = df[df.suite == "Magnetic_Tile"].reset_index(drop=True)
            if len(fmt):
                pg2, pl2, _, _, _ = av10.fit_predict(
                    fmt[[f"samL_{k}" for k in av10.T1L]].to_numpy(float),
                    (fmt.samL_iou_full < 0.5).to_numpy(),
                    X,
                )
                sc["T1L_gbdt_from_samL_MT"] = av10.summary(y, pg2)
                sc["T1L_lr_from_samL_MT"] = av10.summary(y, pl2)
            fall = df[df.suite.isin(["MVTec_AD", "VisA", "Magnetic_Tile"])].reset_index(drop=True)
            if len(fall):
                pg3, pl3, _, _, _ = av10.fit_predict(
                    fall[[f"samL_{k}" for k in av10.T1L]].to_numpy(float),
                    (fall.samL_iou_full < 0.5).to_numpy(),
                    X,
                )
                sc["T1L_gbdt_from_samL_all3"] = av10.summary(y, pg3)
                sc["T1L_lr_from_samL_all3"] = av10.summary(y, pl3)

        res["quality_estimation"][suite] = sc

    (out_dir / "sam2l_summary.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("Saved", out_dir / "sam2l_summary.json", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "results_v10" / "sam2l")
    ap.add_argument("--sam-s-tiers", type=Path, default=ROOT / "results_v10" / "tiers" / "tiers_main.csv")
    a = ap.parse_args()

    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    v9_sam2l = ROOT / "results_v9" / "sam2l"
    for fn in ("sam2l_tiers.csv", "run_metadata.json"):
        src = v9_sam2l / fn
        dst = out / fn
        if src.is_file() and not dst.is_file():
            shutil.copy2(src, dst)
    summarize(out / "sam2l_tiers.csv", out, a.sam_s_tiers)


if __name__ == "__main__":
    main()
