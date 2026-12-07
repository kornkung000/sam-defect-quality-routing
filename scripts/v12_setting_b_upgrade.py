"""PaperV12 Step 4: Downstream YOLO11n-seg Rigor Upgrades (Multi-Draw Random + SAM 2.1-S Native Conf).

Eliminates two statistical/experimental vulnerabilities identified in Paper V11 Sec. 5.7:
  1. Single-draw random pseudoreplication: `hq_rand_b30` (10 seeds) and `sam_rand_b30` (5 seeds)
     in V11 reused one fixed 30% subset (`random.Random(2027)`) across all seeds.
     -> V12 trains `hq_rand_multi_b30` (10 seeds 0..9, distinct draw `3000+sd` per seed) and
        `sam_rand_multi_b30` (5 seeds 0..4, distinct draw `4000+sd` per seed).
  2. Omitted SAM 2.1-S native `conf` arm: SAM 2.1-S native `conf` leads OK-stress region AUROC,
     so V12 trains `sam_conf_b30` (5 seeds 0..4, top 30% lowest native `conf`) directly head-to-head.

Reuses all verified V11 runs (results_v11/setting_b_v11/hitl_downstream.csv, pool_* files) read-only,
appends the 20 new V12 runs to results_v12/setting_b_v12/hitl_downstream_v12.csv, and writes a
consistent summary (setting_b_v12_summary.json) including pool suite-composition & missed-defect audits.

Usage (repo root):
  .venv/Scripts/python.exe scripts/v12_setting_b_upgrade.py --phase all
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import shutil
import sys
import time
from pathlib import Path

os.environ["YOLO_AUTOINSTALL"] = "false"
import cv2
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from benchmark_2labelai_research import load_industrial_dataset  # noqa: E402
from benchmark_v2_q1 import gt_regions, write_csv, write_yolo_split  # noqa: E402
from upgrade_v3 import V2, V2_WORK, read_gt  # noqa: E402
from v10_setting_b_hitl import _run_seed_with_retry  # noqa: E402
from v11_setting_b_dual import _build_all_arms_and_meta, _summarize_block  # noqa: E402


def _ensure_base_csv(v11_dir: Path, out: Path) -> tuple[Path, list[dict], set[tuple[str, int]]]:
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / "hitl_downstream_v12.csv"
    if not csv_path.is_file():
        shutil.copy2(v11_dir / "hitl_downstream.csv", csv_path)
    results = list(csv.DictReader(open(csv_path, encoding="utf-8")))
    done = {(r["arm"], int(r["seed"])) for r in results}
    return csv_path, results, done


def _run_multi_draw_random(
    arm_name: str,
    nonempty: list[dict],
    img_map: dict,
    mask_dir: Path,
    mask_suffix: str,
    n_select: int,
    seed_offset: int,
    seeds: tuple[int, ...],
    seed_train: list[dict],
    seed_val: list[dict],
    gts: dict,
    v12_dir: Path,
    csv_path: Path,
    results: list[dict],
    done: set[tuple[str, int]],
    epochs: int = 30,
    imgsz: int = 512,
):
    work = v12_dir / "yolo_work"
    work.mkdir(exist_ok=True)
    meta_file = v12_dir / "multi_draw_meta.json"
    multi_meta = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.is_file() else {}
    arm_draws = multi_meta.setdefault(arm_name, {})

    for sd in seeds:
        rng = random.Random(seed_offset + sd)
        sel_ids = {s["id"] for s in rng.sample(nonempty, n_select)}
        items = [(s, "gt" if s["id"] in sel_ids else mask_suffix) for s in nonempty]
        ious = [1.0 if src == "gt" else float(img_map[s["id"]]["iou"]) for s, src in items]
        arm_draws[str(sd)] = {
            "draw_seed": seed_offset + sd,
            "n_pool": len(items),
            "n_human_gt": len(sel_ids),
            "mean_pool_iou": float(np.mean(ious)),
            "selected_ids": sorted(sel_ids),
        }
        multi_meta[arm_name] = arm_draws
        meta_file.write_text(json.dumps(multi_meta, indent=2), encoding="utf-8")

        if (arm_name, sd) in done:
            print(f"[skip] {arm_name} s{sd} already in hitl_downstream_v12.csv", flush=True)
            continue

        root = work / f"arm_{arm_name}_s{sd}"
        mb = dict(gts)
        for s, src in items:
            if src != "gt":
                mb[s["id"]] = cv2.imread(str(mask_dir / f"{s['id']}__{mask_suffix}.png"), cv2.IMREAD_GRAYSCALE)
        train_items = list(seed_train) + [s for s, _ in items]
        if root.exists():
            shutil.rmtree(root)
        write_yolo_split(root, "train", train_items, mb)
        write_yolo_split(root, "val", seed_val, gts)

        met = _run_seed_with_retry(root, arm_name, sd, epochs, imgsz, work, len(train_items), len(items))
        results.append(met)
        done.add((arm_name, sd))
        write_csv(csv_path, results)
        print(f"[hitl-v12] {arm_name} s{sd}: {met} | pool_iou={arm_draws[str(sd)]['mean_pool_iou']:.4f}", flush=True)
        # Clean up duplicated image/label data folder once trained (weights & results stay in work/runs)
        shutil.rmtree(root, ignore_errors=True)


def _run_fixed_arm(
    arm_name: str,
    items: list[tuple[dict, str]],
    mask_dir: Path,
    mask_suffix: str,
    seeds: tuple[int, ...],
    seed_train: list[dict],
    seed_val: list[dict],
    gts: dict,
    v12_dir: Path,
    csv_path: Path,
    results: list[dict],
    done: set[tuple[str, int]],
    epochs: int = 30,
    imgsz: int = 512,
):
    if all((arm_name, sd) in done for sd in seeds):
        print(f"[skip] {arm_name} seeds {seeds} already complete", flush=True)
        return
    work = v12_dir / "yolo_work"
    work.mkdir(exist_ok=True)
    root = work / f"arm_{arm_name}"
    mb = dict(gts)
    for s, src in items:
        if src != "gt":
            mb[s["id"]] = cv2.imread(str(mask_dir / f"{s['id']}__{mask_suffix}.png"), cv2.IMREAD_GRAYSCALE)
    train_items = list(seed_train) + [s for s, _ in items]
    if root.exists():
        shutil.rmtree(root)
    write_yolo_split(root, "train", train_items, mb)
    write_yolo_split(root, "val", seed_val, gts)
    for sd in seeds:
        if (arm_name, sd) in done:
            continue
        met = _run_seed_with_retry(root, arm_name, sd, epochs, imgsz, work, len(train_items), len(items))
        results.append(met)
        done.add((arm_name, sd))
        write_csv(csv_path, results)
        print(f"[hitl-v12] {arm_name} s{sd}: {met}", flush=True)
    shutil.rmtree(root, ignore_errors=True)


def _load_pool_context(v11_dir: Path):
    splits = json.loads((V2 / "settingB_splits.json").read_text(encoding="utf-8"))
    samples = {s["id"]: s for s in load_industrial_dataset()}
    gts = {sid: read_gt(samples[sid]["mask_path"]) for sid in samples}
    seed_train = [samples[i] for i in splits["seed_train"]]
    seed_val = [samples[i] for i in splits["seed_val"]]
    pool = [samples[i] for i in splits["pool"]]

    hq_img_df = pd.read_csv(v11_dir / "pool_hq_images.csv")
    hq_img_map = {r["id"]: r for _, r in hq_img_df[hq_img_df.split == "pool"].iterrows()}
    nonempty_hq = [s for s in pool if int(hq_img_map[s["id"]]["pred_empty"]) == 0]

    sam_img_df = pd.read_csv(v11_dir / "pool_sam_images.csv")
    sam_img_map = {r["id"]: r for _, r in sam_img_df[sam_img_df.split == "pool"].iterrows()}
    nonempty_sam = [s for s in pool if int(sam_img_map[s["id"]]["pred_empty"]) == 0]
    sam_risk = json.loads((v11_dir / "pool_sam_risk.json").read_text(encoding="utf-8"))

    return splits, samples, gts, seed_train, seed_val, pool, hq_img_map, nonempty_hq, sam_img_map, nonempty_sam, sam_risk


def summarize_v12(v11_dir: Path, out: Path):
    _, _, _, hq_arms, hq_primary_7, sam_arms, arm_meta = _build_all_arms_and_meta(v11_dir)
    splits, samples, gts, seed_train, seed_val, pool, hq_img_map, nonempty_hq, sam_img_map, nonempty_sam, sam_risk = _load_pool_context(v11_dir)
    multi_meta = json.loads((out / "multi_draw_meta.json").read_text(encoding="utf-8"))

    # Add new arm metadata
    hq_draws_10 = [multi_meta["hq_rand_multi_b30"][str(sd)]["mean_pool_iou"] for sd in range(10)]
    hq_draws_5 = [multi_meta["hq_rand_multi_b30"][str(sd)]["mean_pool_iou"] for sd in range(5)]
    sam_draws_5 = [multi_meta["sam_rand_multi_b30"][str(sd)]["mean_pool_iou"] for sd in range(5)]

    arm_meta["hq_rand_multi_b30"] = {
        "n_pool": len(nonempty_hq),
        "n_human_gt": round(0.30 * len(nonempty_hq)),
        "review_frac_of_nonempty": round(round(0.30 * len(nonempty_hq)) / len(nonempty_hq), 4),
        "mean_pool_iou": float(np.mean(hq_draws_10)),
        "mean_pool_iou_5seed": float(np.mean(hq_draws_5)),
    }
    arm_meta["sam_rand_multi_b30"] = {
        "n_pool": len(nonempty_sam),
        "n_human_gt": round(0.30 * len(nonempty_sam)),
        "review_frac_of_nonempty": round(round(0.30 * len(nonempty_sam)) / len(nonempty_sam), 4),
        "mean_pool_iou": float(np.mean(sam_draws_5)),
    }

    n30_sam = round(0.30 * len(nonempty_sam))
    assert all("conf" in sam_risk[s["id"]] for s in nonempty_sam), "Missing 'conf' in pool_sam_risk.json"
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

    rows = list(csv.DictReader(open(out / "hitl_downstream_v12.csv", encoding="utf-8")))
    by_arm = {}
    for r in rows:
        by_arm.setdefault(r["arm"], []).append(r)

    scoring_hq = json.loads((v11_dir / "pool_hq_scoring_summary.json").read_text(encoding="utf-8"))
    scoring_sam = json.loads((v11_dir / "pool_sam_scoring_summary.json").read_text(encoding="utf-8"))

    # 1. HQ-SAM 5-seed (18 arms: includes hq_rand_multi_b30)
    hq_all_18 = list(hq_arms.keys()) + ["hq_rand_multi_b30", "ref_seed_only", "ref_lite_top30", "ref_yolo_self", "ref_all_pool_gt"]
    arm_meta_5s = dict(arm_meta)
    arm_meta_5s["hq_rand_multi_b30"] = {**arm_meta["hq_rand_multi_b30"], "mean_pool_iou": float(np.mean(hq_draws_5))}
    hq_pairs_18 = [
        ("hq_rand_b20", "hq_nonempty_b0"), ("hq_t1l_b20", "hq_nonempty_b0"), ("hq_joint_b20", "hq_nonempty_b0"),
        ("hq_rand_multi_b30", "hq_nonempty_b0"), ("hq_rand_b30", "hq_nonempty_b0"),
        ("hq_stab_b30", "hq_nonempty_b0"), ("hq_detconf_b30", "hq_nonempty_b0"),
        ("hq_joint_b30", "hq_nonempty_b0"), ("hq_t1l_b30", "hq_nonempty_b0"), ("hq_detected_100gt", "hq_nonempty_b0"),
        ("hq_t1l_b20", "hq_rand_b20"), ("hq_joint_b20", "hq_rand_b20"), ("hq_joint_b20", "hq_t1l_b20"),
        ("hq_t1l_b30", "hq_rand_multi_b30"), ("hq_t1l_b30", "hq_rand_b30"),
        ("hq_t1l_b30", "hq_stab_b30"), ("hq_t1l_b30", "hq_detconf_b30"), ("hq_t1l_b30", "hq_joint_b30"),
        ("hq_t1l_filter50", "hq_nonempty_b0"), ("hq_joint_filter50", "hq_nonempty_b0"), ("hq_stab_filter50", "hq_nonempty_b0"),
    ]
    hq_holm_multi = [
        "hq_t1l_b30_vs_hq_rand_multi_b30", "hq_t1l_b30_vs_hq_stab_b30",
        "hq_t1l_b30_vs_hq_detconf_b30", "hq_t1l_b30_vs_hq_joint_b30",
    ]
    arms_hq_5, pt_hq_5 = _summarize_block(by_arm, arm_meta_5s, hq_all_18, "hq_nonempty_b0", "hq_detected_100gt", set(range(5)), hq_pairs_18, hq_holm_multi)

    # 2. HQ-SAM 10-seed (8 arms: includes hq_rand_multi_b30 & fixed hq_rand_b30 ref)
    hq_primary_8 = [
        "hq_nonempty_b0", "hq_rand_multi_b30", "hq_rand_b30", "hq_stab_b30", "hq_detconf_b30",
        "hq_joint_b30", "hq_t1l_b30", "hq_detected_100gt",
    ]
    hq_pairs_10 = [
        ("hq_rand_multi_b30", "hq_nonempty_b0"), ("hq_rand_b30", "hq_nonempty_b0"),
        ("hq_stab_b30", "hq_nonempty_b0"), ("hq_detconf_b30", "hq_nonempty_b0"),
        ("hq_joint_b30", "hq_nonempty_b0"), ("hq_t1l_b30", "hq_nonempty_b0"), ("hq_detected_100gt", "hq_nonempty_b0"),
        ("hq_t1l_b30", "hq_rand_multi_b30"), ("hq_t1l_b30", "hq_rand_b30"),
        ("hq_t1l_b30", "hq_stab_b30"), ("hq_t1l_b30", "hq_detconf_b30"), ("hq_t1l_b30", "hq_joint_b30"),
        ("hq_joint_b30", "hq_rand_multi_b30"), ("hq_stab_b30", "hq_rand_multi_b30"), ("hq_detconf_b30", "hq_rand_multi_b30"),
        ("hq_t1l_b30", "hq_detected_100gt"),
    ]
    arms_hq_10, pt_hq_10 = _summarize_block(by_arm, arm_meta, hq_primary_8, "hq_nonempty_b0", "hq_detected_100gt", set(range(10)), hq_pairs_10, hq_holm_multi)

    # 3. SAM 2.1-S 5-seed (9 arms: includes sam_rand_multi_b30 & sam_conf_b30)
    sam_names_9 = [
        "sam_nonempty_b0", "sam_rand_multi_b30", "sam_rand_b30", "sam_conf_b30",
        "sam_stab_b30", "sam_detconf_b30", "sam_joint_b30", "sam_t1l_b30", "sam_detected_100gt",
    ]
    sam_pairs_5 = [
        ("sam_rand_multi_b30", "sam_nonempty_b0"), ("sam_rand_b30", "sam_nonempty_b0"),
        ("sam_conf_b30", "sam_nonempty_b0"), ("sam_stab_b30", "sam_nonempty_b0"),
        ("sam_detconf_b30", "sam_nonempty_b0"), ("sam_joint_b30", "sam_nonempty_b0"),
        ("sam_t1l_b30", "sam_nonempty_b0"), ("sam_detected_100gt", "sam_nonempty_b0"),
        ("sam_t1l_b30", "sam_rand_multi_b30"), ("sam_t1l_b30", "sam_rand_b30"),
        ("sam_t1l_b30", "sam_conf_b30"), ("sam_t1l_b30", "sam_stab_b30"),
        ("sam_t1l_b30", "sam_detconf_b30"), ("sam_t1l_b30", "sam_joint_b30"),
        ("sam_conf_b30", "sam_rand_multi_b30"), ("sam_joint_b30", "sam_rand_multi_b30"),
        ("sam_joint_b30", "sam_conf_b30"), ("sam_t1l_b30", "sam_detected_100gt"),
    ]
    sam_holm_5 = [
        "sam_t1l_b30_vs_sam_rand_multi_b30", "sam_t1l_b30_vs_sam_conf_b30",
        "sam_t1l_b30_vs_sam_stab_b30", "sam_t1l_b30_vs_sam_detconf_b30", "sam_t1l_b30_vs_sam_joint_b30",
    ]
    arms_sam_5, pt_sam_5 = _summarize_block(by_arm, arm_meta, sam_names_9, "sam_nonempty_b0", "sam_detected_100gt", set(range(5)), sam_pairs_5, sam_holm_5)

    # 4. Pool Composition & Missed-Defect Rescue Audit
    hq_reg_df = pd.read_csv(v11_dir / "pool_hq_regions.csv")
    hq_pool_reg = hq_reg_df[hq_reg_df.split == "pool"]
    sam_reg_df = pd.read_csv(v11_dir / "pool_sam_regions.csv")
    sam_pool_reg = sam_reg_df[sam_reg_df.split == "pool"]

    def count_missed_defect_rescue(selected_items, pool_reg_df):
        by_id_nboxes = pool_reg_df.groupby("id").size().to_dict()
        rescue_imgs = 0
        for s, src in selected_items:
            if src != "gt":
                continue
            sid = s["id"]
            n_gt_r = len(gt_regions(gts[sid]))
            n_det_r = int(by_id_nboxes.get(sid, 0))
            if n_gt_r > n_det_r:
                rescue_imgs += 1
        return rescue_imgs

    pool_audit = {
        "seed_train": {"total": len(seed_train), "MVTec_AD": sum(s["suite"] == "MVTec_AD" for s in seed_train), "Magnetic_Tile": sum(s["suite"] == "Magnetic_Tile" for s in seed_train)},
        "seed_val": {"total": len(seed_val), "MVTec_AD": sum(s["suite"] == "MVTec_AD" for s in seed_val), "Magnetic_Tile": sum(s["suite"] == "Magnetic_Tile" for s in seed_val)},
        "pool_all": {"total": len(pool), "MVTec_AD": sum(s["suite"] == "MVTec_AD" for s in pool), "Magnetic_Tile": sum(s["suite"] == "Magnetic_Tile" for s in pool)},
        "nonempty_hq": {"total": len(nonempty_hq), "MVTec_AD": sum(s["suite"] == "MVTec_AD" for s in nonempty_hq), "Magnetic_Tile": sum(s["suite"] == "Magnetic_Tile" for s in nonempty_hq)},
        "nonempty_sam": {"total": len(nonempty_sam), "MVTec_AD": sum(s["suite"] == "MVTec_AD" for s in nonempty_sam), "Magnetic_Tile": sum(s["suite"] == "Magnetic_Tile" for s in nonempty_sam)},
        "hq_t1l_b30_routed_rescue_missed_defects": count_missed_defect_rescue(hq_arms["hq_t1l_b30"], hq_pool_reg),
        "sam_t1l_b30_routed_rescue_missed_defects": count_missed_defect_rescue(sam_arms["sam_t1l_b30"], sam_pool_reg),
        "sam_conf_b30_routed_rescue_missed_defects": count_missed_defect_rescue(sam_conf_items, sam_pool_reg),
        "ok_images_in_yolo_training": 0,
    }

    summary = {
        "n_pool_total": 414,
        "pool_audit": pool_audit,
        "multi_draw_pool_ious": {
            "hq_rand_multi_b30_10s": hq_draws_10,
            "hq_rand_multi_b30_5s": hq_draws_5,
            "sam_rand_multi_b30_5s": sam_draws_5,
        },
        "scoring_hq": scoring_hq,
        "scoring_sam": scoring_sam,
        "arms_hq_5seed": arms_hq_5,
        "paired_tests_hq_5seed": pt_hq_5,
        "arms_hq_10seed": arms_hq_10,
        "paired_tests_hq_10seed": pt_hq_10,
        "arms_sam_5seed": arms_sam_5,
        "paired_tests_sam_5seed": pt_sam_5,
    }
    (out / "setting_b_v12_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Saved ->", out / "setting_b_v12_summary.json", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v11-dir", type=Path, default=ROOT / "results_v11" / "setting_b_v11")
    ap.add_argument("--out", type=Path, default=ROOT / "results_v12" / "setting_b_v12")
    ap.add_argument("--phase", choices=["hq-rand10", "sam-new10", "summarize", "all"], default="all")
    a = ap.parse_args()

    v11_dir = a.v11_dir.resolve()
    out = a.out.resolve()
    csv_path, results, done = _ensure_base_csv(v11_dir, out)
    splits, samples, gts, seed_train, seed_val, pool, hq_img_map, nonempty_hq, sam_img_map, nonempty_sam, sam_risk = _load_pool_context(v11_dir)

    if a.phase in ("hq-rand10", "all"):
        n30_hq = round(0.30 * len(nonempty_hq))
        _run_multi_draw_random(
            "hq_rand_multi_b30", nonempty_hq, hq_img_map, v11_dir / "pool_masks_hq", "hq",
            n30_hq, 3000, tuple(range(10)), seed_train, seed_val, gts, out, csv_path, results, done,
        )

    if a.phase in ("sam-new10", "all"):
        n30_sam = round(0.30 * len(nonempty_sam))
        _run_multi_draw_random(
            "sam_rand_multi_b30", nonempty_sam, sam_img_map, v11_dir / "pool_masks_sam", "sam",
            n30_sam, 4000, tuple(range(5)), seed_train, seed_val, gts, out, csv_path, results, done,
        )
        by_conf_sam = sorted(nonempty_sam, key=lambda s: (-sam_risk[s["id"]]["conf"], s["id"]))
        conf_sel = {x["id"] for x in by_conf_sam[:n30_sam]}
        sam_conf_items = [(s, "gt" if s["id"] in conf_sel else "sam") for s in nonempty_sam]
        _run_fixed_arm(
            "sam_conf_b30", sam_conf_items, v11_dir / "pool_masks_sam", "sam",
            tuple(range(5)), seed_train, seed_val, gts, out, csv_path, results, done,
        )

    if a.phase in ("summarize", "all"):
        summarize_v12(v11_dir, out)


if __name__ == "__main__":
    main()
