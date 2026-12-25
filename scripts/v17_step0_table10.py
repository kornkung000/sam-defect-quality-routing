"""V17 Step 0b: re-run of PaperV16 Table 10 (detector trained with routed labels).

Part A (CPU): recompute mean, SD, gain, gap closed and Holm-corrected paired t-tests from the stored
per-seed file results_v14/setting_b_v14/hitl_downstream_v14.csv with code written here (scipy.ttest_rel +
own Holm step-down), and compare with the numbers printed in the paper.

Part B (GPU, --train): re-train four HQ-SAM arms with seed 0 (no review, random multi-draw 30%, T1-L 30%,
GT for all detected images) through the same training function as the paper, writing only to
results_v17/step0/yolo, and compare with the stored seed-0 values.

Usage (from bananafinisforjernal/):
  .venv/Scripts/python.exe scripts/v17_step0_table10.py            # part A only
  .venv/Scripts/python.exe scripts/v17_step0_table10.py --train    # part A + B
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import sys
import time
from pathlib import Path

os.environ["YOLO_AUTOINSTALL"] = "false"
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
OUT = ROOT / "results_v17" / "step0"
STORED = ROOT / "results_v14" / "setting_b_v14" / "hitl_downstream_v14.csv"

# PaperV16 Table 10 (mean mAP50, mean mAP50-95) and Section 4.8 Holm p-values
PAPER_MEANS = {
    "hq_nonempty_b0": (0.352, 0.149), "hq_rand_multi_b30": (0.424, 0.191), "hq_stab_b30": (0.446, 0.207),
    "hq_detconf_b30": (0.442, 0.191), "hq_joint_b30": (0.451, 0.203), "hq_t1l_b30": (0.462, 0.211),
    "hq_detected_100gt": (0.566, 0.269),
    "sam_nonempty_b0": (0.245, 0.127), "sam_rand_multi_b30": (0.366, 0.177), "sam_conf_b30": (0.407, 0.199),
    "sam_stab_b30": (0.359, 0.185), "sam_detconf_b30": (0.368, 0.182), "sam_joint_b30": (0.402, 0.209),
    "sam_t1l_b30": (0.399, 0.208), "sam_detected_100gt": (0.579, 0.275),
}
PAPER_P = {  # (pair, metric) -> printed Holm p
    ("hq_t1l_b30_vs_hq_rand_multi_b30", "map50"): 0.0036,
    ("hq_t1l_b30_vs_hq_rand_multi_b30", "map50_95"): 0.033,
    ("sam_t1l_b30_vs_sam_rand_multi_b30", "map50_95"): 0.0094,
    ("sam_t1l_b30_vs_sam_rand_multi_b30", "map50"): 0.138,
}
FAMILIES = {
    "hq": ["hq_t1l_b30_vs_hq_rand_multi_b30", "hq_t1l_b30_vs_hq_stab_b30", "hq_t1l_b30_vs_hq_detconf_b30", "hq_t1l_b30_vs_hq_joint_b30"],
    "sam": ["sam_t1l_b30_vs_sam_rand_multi_b30", "sam_t1l_b30_vs_sam_conf_b30", "sam_t1l_b30_vs_sam_stab_b30",
            "sam_t1l_b30_vs_sam_detconf_b30", "sam_t1l_b30_vs_sam_joint_b30"],
}


def holm(pvals: dict) -> dict:
    order = sorted(pvals.items(), key=lambda kv: kv[1])
    m, run, out = len(order), 0.0, {}
    for i, (k, p) in enumerate(order):
        run = max(run, min(1.0, (m - i) * p))
        out[k] = run
    return out


def part_a():
    d = pd.read_csv(STORED)
    d = d[d.seed.isin(range(10))]
    rows, R = [], {}
    for arm, (p50, p95) in PAPER_MEANS.items():
        s = d[d.arm == arm].sort_values("seed")
        m50, m95 = s.seg_map50.mean(), s.seg_map50_95.mean()
        rows.append(dict(arm=arm, n_seeds=len(s), map50=round(m50, 4), sd50=round(s.seg_map50.std(ddof=1), 4), paper50=p50,
                         map5095=round(m95, 4), sd5095=round(s.seg_map50_95.std(ddof=1), 4), paper5095=p95,
                         match=bool(round(m50, 3) == p50 and round(m95, 3) == p95)))
    for fam, pairs in FAMILIES.items():
        for metric in ["seg_map50", "seg_map50_95"]:
            raw = {}
            for pr in pairs:
                a, b = pr.split("_vs_")
                va = d[d.arm == a].sort_values("seed")[metric].to_numpy()
                vb = d[d.arm == b].sort_values("seed")[metric].to_numpy()
                raw[pr] = float(stats.ttest_rel(va, vb).pvalue)
                R.setdefault(pr, {})[metric + "_diff"] = float((va - vb).mean())
                R[pr][metric + "_p_raw"] = raw[pr]
            for pr, ph in holm(raw).items():
                R[pr][metric + "_p_holm"] = ph
    checks = []
    for (pr, met), pp in PAPER_P.items():
        key = "seg_map50_p_holm" if met == "map50" else "seg_map50_95_p_holm"
        v = R[pr][key]
        nd = len(str(pp).split(".")[1])
        checks.append(dict(pair=pr, metric=met, p_holm_rerun=round(v, 5), paper=pp, match=bool(round(v, nd) == pp)))
    return pd.DataFrame(rows), R, pd.DataFrame(checks)


def part_b():
    import cv2  # noqa: F401
    import torch
    import ultralytics
    from v11_setting_b_dual import _build_all_arms_and_meta
    from v12_setting_b_upgrade import _load_pool_context, _run_fixed_arm, _run_multi_draw_random

    V11 = ROOT / "results_v11" / "setting_b_v11"
    wd = OUT / "yolo"
    wd.mkdir(parents=True, exist_ok=True)
    csv_path = wd / "hitl_rerun.csv"
    hq_arms = _build_all_arms_and_meta(V11)[3]
    ctx = _load_pool_context(V11)
    gts, seed_train, seed_val, hq_img_map, nonempty_hq = ctx[2], ctx[3], ctx[4], ctx[6], ctx[7]
    res, done = [], set()
    for arm in ("hq_nonempty_b0", "hq_t1l_b30", "hq_detected_100gt"):
        _run_fixed_arm(arm, hq_arms[arm], V11 / "pool_masks_hq", "hq", (0,), seed_train, seed_val, gts, wd, csv_path, res, done)
    n30 = round(0.30 * len(nonempty_hq))
    _run_multi_draw_random("hq_rand_multi_b30", nonempty_hq, hq_img_map, V11 / "pool_masks_hq", "hq", n30, 3000, (0,),
                           seed_train, seed_val, gts, wd, csv_path, res, done)
    stored = {(r["arm"], r["seed"]): r for r in csv.DictReader(open(STORED, encoding="utf-8"))}
    cmp_rows = []
    for r in res:
        o = stored[(r["arm"], str(r["seed"]))]
        cmp_rows.append(dict(arm=r["arm"], seed=r["seed"], map50_stored=float(o["seg_map50"]), map50_rerun=float(r["seg_map50"]),
                             map5095_stored=float(o["seg_map50_95"]), map5095_rerun=float(r["seg_map50_95"]),
                             n_train_stored=int(o["n_train"]), n_train_rerun=int(r["n_train"]), train_sec=float(r["train_sec"])))
    C = pd.DataFrame(cmp_rows)
    C["identical"] = (C.map50_stored == C.map50_rerun) & (C.map5095_stored == C.map5095_rerun) & (C.n_train_stored == C.n_train_rerun)
    env = {"torch": torch.__version__, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0), "ultralytics": ultralytics.__version__}
    return C, env


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    M, R, P = part_a()
    print(M.to_string(index=False))
    print(P.to_string(index=False))
    meta = {"script": "scripts/v17_step0_table10.py", "stored_input": str(STORED.relative_to(ROOT)),
            "python": sys.version, "platform": platform.platform(),
            "part_a": {"means": M.to_dict("records"), "paired_tests": R, "holm_checks": P.to_dict("records"),
                       "all_means_match": bool(M.match.all()), "all_p_match": bool(P.match.all())}}
    M.to_csv(OUT / "table10_means_rerun.csv", index=False)
    if a.train:
        C, env = part_b()
        print(C.to_string(index=False))
        meta["part_b"] = {"rows": C.to_dict("records"), "all_identical": bool(C.identical.all()), "env": env,
                          "note": "epochs=30, imgsz=512, seed=0, same training function as v12_setting_b_upgrade.py"}
        C.to_csv(OUT / "table10_retrain_seed0.csv", index=False)
    meta["runtime_s"] = round(time.time() - t0, 1)
    (OUT / "table10_rerun.json").write_text(json.dumps(meta, indent=1, default=str), encoding="utf-8")
    print("means match:", meta["part_a"]["all_means_match"], "| p match:", meta["part_a"]["all_p_match"],
          "| retrain identical:", meta.get("part_b", {}).get("all_identical"), "| runtime", meta["runtime_s"], "s")


if __name__ == "__main__":
    main()
