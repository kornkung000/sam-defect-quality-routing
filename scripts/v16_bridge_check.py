"""Repeats two already published SAM 2.1-S trainings (seed 0) in the environment of the ten-seed extension.
If they reproduce the stored values, seeds 0-4 (V12) and 5-9 (V16) can be pooled. Output: results_v16/bridge/hitl_bridge.csv"""
import csv, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from v11_setting_b_dual import _build_all_arms_and_meta
from v12_setting_b_upgrade import _load_pool_context, _run_fixed_arm
V11, OUT = ROOT / "results_v11/setting_b_v11", ROOT / "results_v16/bridge"
if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    sam_arms = _build_all_arms_and_meta(V11)[5]
    ctx = _load_pool_context(V11); gts, seed_train, seed_val = ctx[2], ctx[3], ctx[4]
    res, done = [], set()
    for arm in ("sam_nonempty_b0", "sam_t1l_b30"):
        _run_fixed_arm(arm, sam_arms[arm], V11 / "pool_masks_sam", "sam", (0,), seed_train, seed_val, gts, OUT, OUT / "hitl_bridge.csv", res, done)
    old = {(r["arm"], r["seed"]): r for r in csv.DictReader(open(ROOT / "results_v12/setting_b_v12/hitl_downstream_v12.csv", encoding="utf-8"))}
    for r in res:
        o = old[(r["arm"], str(r["seed"]))]
        print("BRIDGE", r["arm"], "stored", o["seg_map50"], o["seg_map50_95"], "repeated", r["seg_map50"], r["seg_map50_95"], flush=True)
