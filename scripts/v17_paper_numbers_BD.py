"""Collect the B1 / B2 / D numbers used in the V17 manuscript into results_v17/paper_numbers_BD.json.

Every value is copied or counted from a result file written by the experiment scripts; nothing is estimated.
The output records each source path with its SHA-256. Parts whose result file does not exist yet are left out
(key absent), so the manuscript build fails on them instead of using a placeholder.
Usage (from bananafinisforjernal/):  python -X utf8 scripts/v17_paper_numbers_BD.py
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results_v17"
OUT = R / "paper_numbers_BD.json"
src: dict[str, str] = {}


def load(p: Path):
    src[str(p.relative_to(ROOT)).replace("\\", "/")] = hashlib.sha256(p.read_bytes()).hexdigest()
    return json.loads(p.read_text(encoding="utf-8"))


def clean(x):
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, list):
        return [clean(v) for v in x]
    return x


def group_of(name: str) -> str:
    return name.split("_")[0]  # loco / transfer / xbb


def b1():
    s = load(R / "B" / "b1_qnet" / "summary.json")
    cost = load(R / "B" / "b1_qnet" / "cost.json")
    rows = {}
    for k, v in s.items():
        g = v["signals"]
        d = v["t1l_minus_qn_auroc"]
        rows[k] = {"n": v["n"], "error_rate": v["error_rate"],
                   "t1l": g["t1l_gbdt"], "t1l_lr": g["t1l_lr"], "qn": g["qn"], "conf": g["conf"], "stability": g["stability"],
                   "diff": d["point"], "lo": d["ci95"][0], "hi": d["ci95"][1], "cluster": d.get("cluster"), "n_clusters": d.get("n_clusters"),
                   "qn_minus_conf": v.get("qn_minus_conf_auroc")}
    cnt = {}
    for grp in ["all", "loco", "transfer", "xbb"]:
        ks = [k for k in rows if grp == "all" or group_of(k) == grp]
        r = [rows[k] for k in ks]
        cnt[grp] = {"n_settings": len(r),
                    "t1l_better_ci": sum(x["lo"] > 0 for x in r),
                    "qn_better_ci": sum(x["hi"] < 0 for x in r),
                    "ci_includes_0": sum(x["lo"] <= 0 <= x["hi"] for x in r),
                    "qn_point_higher": sum(x["diff"] < 0 for x in r),
                    "qn_escape_lower": sum(x["qn"]["escape@30"] < x["t1l"]["escape@30"] for x in r),
                    "qn_ece_lower": sum(x["qn"]["ece10"] < x["t1l"]["ece10"] for x in r),
                    "qn_brier_lower": sum(x["qn"]["brier"] < x["t1l"]["brier"] for x in r),
                    "qn_auroc_above_stab": sum(x["qn"]["auroc"] > x["stability"]["auroc"] for x in r),
                    "qn_auroc_above_conf": sum(x["qn"]["auroc"] > x["conf"]["auroc"] for x in r),
                    "diff_min": min(x["diff"] for x in r), "diff_max": max(x["diff"] for x in r),
                    "qn_better_settings": [k for k in ks if rows[k]["hi"] < 0],
                    "qn_point_higher_settings": [k for k in ks if rows[k]["diff"] < 0]}
    return {"settings": rows, "counts": cnt, "cost": cost["cost"], "hp": cost["hp"]}


def main():
    out = {}
    if (R / "B" / "b1_qnet" / "summary.json").is_file():
        out["B1"] = b1()
    p = R / "B" / "b2_evanyseg" / "summary.json"
    if p.is_file():
        out["B2"] = load(p)
        for f in sorted((R / "B" / "b2_evanyseg").glob("runtime_*.json")):
            out.setdefault("B2_runtime", {})[f.stem.replace("runtime_", "")] = load(f)
    p = R / "D" / "results.json"
    if p.is_file():
        out["D"] = load(p)
        lk = load(R / "D_lock" / "LOCK.json")
        out["D_lock"] = {"sha256_lock_file": src["results_v17/D_lock/LOCK.json"], "n_train": lk["training_data"]["rows"],
                         "train_error_rate": {m: lk["prediction_fingerprints"][f"{m}_T1L.pkl"]["train_error_rate"] for m in ("sam", "hq")},
                         "created_utc": lk["created_utc"], "new_data_seen_before_lock": lk["new_data_seen_before_lock"]}
    out["sources_sha256"] = src
    OUT.write_text(json.dumps(clean(out), indent=1), encoding="utf-8")
    print("wrote", OUT, "parts:", [k for k in out if k != "sources_sha256"])
    if "B1" in out:
        print(json.dumps({k: {kk: vv for kk, vv in v.items() if not kk.endswith("settings")} for k, v in out["B1"]["counts"].items()}, indent=1))
        print("QN better (CI):", out["B1"]["counts"]["all"]["qn_better_settings"])
        print("QN point higher:", out["B1"]["counts"]["all"]["qn_point_higher_settings"])


if __name__ == "__main__":
    main()
