"""Optional PaperV14 Follow-up: Extend SAM 2.1-S downstream YOLO11n-seg arms from 5 to 10 seeds (5..9).

Supports --dry-run (verifies pending runs and environment with zero GPU training) and full execution
extending all 8 primary SAM 2.1-S arms (`sam_nonempty_b0`, `sam_rand_multi_b30`, `sam_conf_b30`,
`sam_stab_b30`, `sam_detconf_b30`, `sam_joint_b30`, `sam_t1l_b30`, `sam_detected_100gt`) across seeds 5..9
to match the 10-seed HQ-SAM evaluation (~2 hours GPU time).

Usage (from bananafinisforjernal/):
  .venv/Scripts/python.exe scripts/v14_sam_10seed.py --dry-run
  .venv/Scripts/python.exe scripts/v14_sam_10seed.py
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
from pathlib import Path

os.environ["YOLO_AUTOINSTALL"] = "false"
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from v11_setting_b_dual import _build_all_arms_and_meta, _summarize_block  # noqa: E402
from v12_setting_b_upgrade import _load_pool_context, _run_fixed_arm, _run_multi_draw_random  # noqa: E402

SAM_PRIMARY_8 = [
    "sam_nonempty_b0",
    "sam_rand_multi_b30",
    "sam_conf_b30",
    "sam_stab_b30",
    "sam_detconf_b30",
    "sam_joint_b30",
    "sam_t1l_b30",
    "sam_detected_100gt",
]
TARGET_SEEDS = tuple(range(10))


def _ensure_v14_csv(v12_dir: Path, out: Path) -> tuple[Path, list[dict], set[tuple[str, int]]]:
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / "hitl_downstream_v14.csv"
    if not csv_path.is_file():
        shutil.copy2(v12_dir / "hitl_downstream_v12.csv", csv_path)
    results = list(csv.DictReader(open(csv_path, encoding="utf-8")))
    done = {(r["arm"], int(r["seed"])) for r in results}
    return csv_path, results, done


def summarize_sam_10seed(v11_dir: Path, v12_dir: Path, out: Path):
    _, _, _, _, _, sam_arms, arm_meta = _build_all_arms_and_meta(v11_dir)
    _, _, _, _, _, _, _, _, sam_img_map, nonempty_sam, sam_risk = _load_pool_context(v11_dir)
    multi_meta = json.loads((v12_dir / "multi_draw_meta.json").read_text(encoding="utf-8"))

    # Extend multi-draw metadata summary if seeds 5..9 ran
    sam_draws_10 = [
        multi_meta["sam_rand_multi_b30"][str(sd)]["mean_pool_iou"]
        for sd in TARGET_SEEDS
        if str(sd) in multi_meta.get("sam_rand_multi_b30", {})
    ]
    if sam_draws_10:
        arm_meta["sam_rand_multi_b30"] = {
            "n_pool": len(nonempty_sam),
            "n_human_gt": round(0.30 * len(nonempty_sam)),
            "review_frac_of_nonempty": round(round(0.30 * len(nonempty_sam)) / len(nonempty_sam), 4),
            "mean_pool_iou": float(np.mean(sam_draws_10)),
        }

    n30_sam = round(0.30 * len(nonempty_sam))
    by_conf_sam = sorted(nonempty_sam, key=lambda s: (-sam_risk[s["id"]]["conf"], s["id"]))
    conf_sel = {x["id"] for x in by_conf_sam[:n30_sam]}
    sam_conf_items = [(s, "gt" if s["id"] in conf_sel else "sam") for s in nonempty_sam]
    sam_conf_ious = [1.0 if src == "gt" else float(sam_img_map[s["id"]]["iou"]) for s, src in sam_conf_items]
    arm_meta["sam_conf_b30"] = {
        "n_pool": len(sam_conf_items),
        "n_human_gt": len(conf_sel),
        "review_frac_of_nonempty": round(len(conf_sel) / len(nonempty_sam), 4),
        "mean_pool_iou": float(np.mean(sam_conf_ious)),
    }

    rows = list(csv.DictReader(open(out / "hitl_downstream_v14.csv", encoding="utf-8")))
    by_arm = {}
    for r in rows:
        by_arm.setdefault(r["arm"], []).append(r)

    sam_pairs_10 = [
        ("sam_rand_multi_b30", "sam_nonempty_b0"), ("sam_conf_b30", "sam_nonempty_b0"),
        ("sam_stab_b30", "sam_nonempty_b0"), ("sam_detconf_b30", "sam_nonempty_b0"),
        ("sam_joint_b30", "sam_nonempty_b0"), ("sam_t1l_b30", "sam_nonempty_b0"),
        ("sam_detected_100gt", "sam_nonempty_b0"),
        ("sam_t1l_b30", "sam_rand_multi_b30"), ("sam_t1l_b30", "sam_conf_b30"),
        ("sam_t1l_b30", "sam_stab_b30"), ("sam_t1l_b30", "sam_detconf_b30"),
        ("sam_t1l_b30", "sam_joint_b30"), ("sam_t1l_b30", "sam_detected_100gt"),
    ]
    sam_holm_10 = [
        "sam_t1l_b30_vs_sam_rand_multi_b30",
        "sam_t1l_b30_vs_sam_conf_b30",
        "sam_t1l_b30_vs_sam_stab_b30",
        "sam_t1l_b30_vs_sam_detconf_b30",
        "sam_t1l_b30_vs_sam_joint_b30",
    ]
    arms_sam_10, pt_sam_10 = _summarize_block(
        by_arm, arm_meta, SAM_PRIMARY_8, "sam_nonempty_b0", "sam_detected_100gt",
        set(TARGET_SEEDS), sam_pairs_10, sam_holm_10,
    )
    summary = {"arms_sam_10seed": arms_sam_10, "paired_tests_sam_10seed": pt_sam_10}
    (out / "sam_10seed_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Saved ->", out / "sam_10seed_summary.json", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v11-dir", type=Path, default=ROOT / "results_v11" / "setting_b_v11")
    ap.add_argument("--v12-dir", type=Path, default=ROOT / "results_v12" / "setting_b_v12")
    ap.add_argument("--out", type=Path, default=ROOT / "results_v14" / "setting_b_v14")
    ap.add_argument("--dry-run", action="store_true", help="Print pending runs and exit without training.")
    a = ap.parse_args()

    v11_dir = a.v11_dir.resolve()
    v12_dir = a.v12_dir.resolve()
    out = a.out.resolve()

    _, _, _, _, _, sam_arms, _ = _build_all_arms_and_meta(v11_dir)
    _, _, gts, seed_train, seed_val, _, _, _, sam_img_map, nonempty_sam, sam_risk = _load_pool_context(v11_dir)
    n30_sam = round(0.30 * len(nonempty_sam))
    by_conf_sam = sorted(nonempty_sam, key=lambda s: (-sam_risk[s["id"]]["conf"], s["id"]))
    conf_sel = {x["id"] for x in by_conf_sam[:n30_sam]}
    sam_arms["sam_conf_b30"] = [(s, "gt" if s["id"] in conf_sel else "sam") for s in nonempty_sam]

    v12_csv = v12_dir / "hitl_downstream_v12.csv"
    existing_rows = list(csv.DictReader(open(v12_csv, encoding="utf-8")))
    existing_done = {(r["arm"], int(r["seed"])) for r in existing_rows}

    pending = []
    for arm in SAM_PRIMARY_8:
        for sd in TARGET_SEEDS:
            if (arm, sd) not in existing_done:
                pending.append((arm, sd))

    print(f"[v14_sam_10seed] Primary SAM 2.1-S arms: {len(SAM_PRIMARY_8)} ({', '.join(SAM_PRIMARY_8)})")
    print(f"[v14_sam_10seed] Target seeds: {list(TARGET_SEEDS)}")
    print(f"[v14_sam_10seed] Already completed in v12: {len(SAM_PRIMARY_8)*len(TARGET_SEEDS) - len(pending)}")
    print(f"[v14_sam_10seed] Pending runs: {len(pending)}")
    for arm, sd in pending[:10]:
        print(f"   pending: {arm} seed={sd}")
    if len(pending) > 10:
        print(f"   ... and {len(pending) - 10} more pending runs.")

    if a.dry_run:
        print("[v14_sam_10seed] --dry-run complete. No training executed.")
        return

    csv_path, results, done = _ensure_v14_csv(v12_dir, out)
    # 1. Multi-draw random seeds 5..9
    _run_multi_draw_random(
        "sam_rand_multi_b30", nonempty_sam, sam_img_map, v11_dir / "pool_masks_sam", "sam",
        n30_sam, 4000, TARGET_SEEDS, seed_train, seed_val, gts, out, csv_path, results, done,
    )
    # 2. Fixed SAM 2.1-S arms seeds 5..9
    for arm in SAM_PRIMARY_8:
        if arm == "sam_rand_multi_b30":
            continue
        _run_fixed_arm(
            arm, sam_arms[arm], v11_dir / "pool_masks_sam", "sam",
            TARGET_SEEDS, seed_train, seed_val, gts, out, csv_path, results, done,
        )
    summarize_sam_10seed(v11_dir, v12_dir, out)


if __name__ == "__main__":
    main()
