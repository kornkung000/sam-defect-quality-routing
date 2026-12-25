"""Collects the numbers of V17 experiments A and C that the manuscript quotes into one JSON file (no new computation
except means/ranges of stored values). Every value is copied from the files listed in "sources" (with SHA-256).
Output: results_v17/paper_numbers_AC.json
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
V = ROOT / "results_v17"
SRC = {
    "a_contrasts": V / "A/analysis/downstream_contrasts.json",
    "a_arms": V / "A/analysis/arm_means_pooled.csv",
    "a_arms_split": V / "A/analysis/arm_means_by_split.csv",
    "c_summary": V / "C/pool_routing_summary.csv",
    "c_choice": V / "C/combiner_choice.csv",
    "c_when": V / "C/when_to_use_summary.json",
    "c_t12": V / "C/table12_draft.csv",
}


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def ci(s):
    if not isinstance(s, str):
        return None
    return json.loads(s)


def main():
    out = {"sources": {k: {"path": str(p.relative_to(ROOT)).replace("\\", "/"), "sha256": sha(p)} for k, p in SRC.items()}}
    # ---- A: arm means over 5 splits x 3 seeds
    arms = pd.read_csv(SRC["a_arms"])
    out["A_arms"] = {m: {r.arm: {"m50": r.seg_map50_all_mean, "sd50": r.seg_map50_all_std,
                                 "m5095": r.seg_map50_95_all_mean, "sd5095": r.seg_map50_95_all_std,
                                 "m50_mvtec": r.seg_map50_MVTec_AD_mean, "m50_mt": r.seg_map50_Magnetic_Tile_mean}
                         for r in arms[arms.model == m].itertuples()} for m in ("hq", "sam")}
    for m, a in out["A_arms"].items():
        b0, gt, t = a["nonempty_b0"]["m50"], a["gt100"]["m50"], a["t1l_b30"]["m50"]
        a["_closure_t1l"] = (t - b0) / (gt - b0)
        a["_closure_rand"] = (a["rand_b30"]["m50"] - b0) / (gt - b0)
    # ---- A: contrasts
    con = json.loads(SRC["a_contrasts"].read_text(encoding="utf-8"))
    out["A_meta"] = {k: con[k] for k in ("splits", "primary_metric", "confirmatory_contrasts", "nboot", "bootstrap_seed")}
    out["A_contrasts"] = {}
    for key, v in con["contrasts"].items():
        m, metric = key.split("/")
        for arm, c in v["contrasts"].items():
            out["A_contrasts"].setdefault(m, {}).setdefault(metric, {})[arm] = {
                "eff": c["effect_mean"], "lo": c["boot_ci_lo"], "hi": c["boot_ci_hi"], "better": c["splits_t1l_better"],
                "n": c["n_splits"], "p": c["p_split"], "holm": c.get("p_split_holm"), "mde80": c["mde80"],
                "mixed_p": c["mixed_p"], "per_split": json.loads(c["per_split"])}
    # ---- A: pool facts per split (from the per-split files written by v17_expA_multisplit.py)
    facts = {}
    for s in con["splits"]:
        d = pd.read_csv(V / f"A/split_{s}/pool_hq_images.csv")
        h = pd.read_csv(V / f"A/split_{s}/hitl_downstream.csv")
        facts[s] = {"mvtec_missed": int(((d.suite == "MVTec_AD") & (d.n_boxes == 0)).sum()),
                    "mvtec_pool": int((d.suite == "MVTec_AD").sum()),
                    "mt_share_of_images_with_box": float((d[d.n_boxes > 0].suite == "Magnetic_Tile").mean()),
                    "n_pool": {m: int(h[h.model == m].n_pool.iloc[0]) for m in ("hq", "sam")},
                    "n_human_gt_t1l": {m: int(h[(h.model == m) & (h.arm == "t1l_b30")].n_human_gt.iloc[0]) for m in ("hq", "sam")}}
    out["A_pool"] = facts
    rb = pd.read_csv(V / "A/analysis/routing_by_split.csv").drop_duplicates(["split", "model", "ok_share"])
    out["A_false_box_share"] = {m: {ok: [float(g.false_box_share.min()), float(g.false_box_share.mean()), float(g.false_box_share.max())]
                                    for ok, g in rb[rb.model == m].groupby("ok_share")} for m in ("hq", "sam")}
    out["sources"]["a_routing"] = {"path": "results_v17/A/analysis/routing_by_split.csv", "sha256": sha(V / "A/analysis/routing_by_split.csv")}
    # ---- C
    s = pd.read_csv(SRC["c_summary"])
    out["C"] = {}
    for r in s.to_dict("records"):
        e = {k: (ci(v) if k.endswith("_ci95") else v) for k, v in r.items() if k not in ("model", "ok_share", "signal")}
        e = {k: (None if isinstance(v, float) and v != v else v) for k, v in e.items()}
        out["C"].setdefault(r["model"], {}).setdefault(r["ok_share"], {})[r["signal"]] = e
    ch = pd.read_csv(SRC["c_choice"])
    out["C_choice"] = {m: ch[ch.model == m].chosen.value_counts().to_dict() for m in ("hq", "sam")}
    out["C_seed_false_box_share"] = {m: [float(ch[ch.model == m].false_box_share.min()), float(ch[ch.model == m].false_box_share.max())] for m in ("hq",)}
    out["C_when"] = json.loads(SRC["c_when"].read_text(encoding="utf-8"))
    out["C_table12_draft"] = pd.read_csv(SRC["c_t12"]).to_dict("records")
    p = V / "paper_numbers_AC.json"
    p.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("wrote", p)


if __name__ == "__main__":
    main()
