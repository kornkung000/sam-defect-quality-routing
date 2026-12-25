"""V17 Experiment A: Sections 4.7-4.8 of PaperV16 repeated on 5 new image splits (ANALYSIS_PLAN.md, approved 2026-12-22).

Per split (split seeds 101..105, stratified by category with the V16 function `split_seed_pool_test`):
  split     : seed_train / seed_val / pool / test manifest + test yamls (all, MVTec AD only, Magnetic Tile only)
  detector  : new seed detector, YOLO11n-seg, 60 epochs, imgsz 512, seed 0 (as V2/V16)
  pool      : detector boxes on the pool -> HQ-SAM and SAM 2.1-S masks, T1-L features (V16 code), labels
  score     : VisA-only T1-L (V16 hyperparameters, fixed) -> region and image risks
  ok        : the same 1,419 defect-free images through the split's detector + both models (Section 4.7)
  arms      : 8 arms x 2 models x 3 training seeds (0,1,2), b = 30% of images with a non-empty mask;
              each detector evaluated on the three test sets
  crossfit  : (Experiment C) 3-fold cross-fitted detectors on seed_train -> labelled detector boxes from training data only
Phase selftest checks, before any new run, that the code reproduces the V16 split and V16 pool rows.

Nothing outside results_v17/A is written. Resumable: finished (arm, seed) rows are skipped.

Usage (from bananafinisforjernal/):
  .venv/Scripts/python.exe scripts/v17_expA_multisplit.py --phase selftest
  .venv/Scripts/python.exe scripts/v17_expA_multisplit.py --phase all --splits 101 102 103 104 105
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import random
import shutil
import sys
import time
from pathlib import Path

os.environ["YOLO_AUTOINSTALL"] = "false"
import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import analyze_v10 as av10  # noqa: E402
import stage1_benchmark_v6 as s1  # noqa: E402
import v7_quality_tiers as vt  # noqa: E402
from benchmark_2labelai_research import compute_mask_metrics, load_industrial_dataset  # noqa: E402
from benchmark_v2_q1 import YOLO_SEG_CKPT, gt_regions, split_seed_pool_test, union_masks, write_yolo_split  # noqa: E402
from label_ai import LabelAI  # noqa: E402
from upgrade_v3 import DET as DET_V16, V2, read_gt  # noqa: E402
from v10_setting_b_hitl import det_boxes_with_conf, t1light_features  # noqa: E402
from v11_ok_stress_test import collect_ok_images  # noqa: E402

OUTA = ROOT / "results_v17" / "A"
MODELS = ("hq", "sam")
ARMS = ("nonempty_b0", "rand_b30", "conf_b30", "stab_b30", "detconf_b30", "joint_b30", "t1l_b30", "gt100")
TRAIN_SEEDS = (0, 1, 2)
EPOCHS, IMGSZ, DET_EPOCHS, BUDGET = 30, 512, 60, 0.30
TEST_SETS = ("all", "MVTec_AD", "Magnetic_Tile")


# ----------------------------------------------------------------------------- helpers
def wcsv(path: Path, rows: list[dict]):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def env_meta() -> dict:
    import sklearn
    import torch
    import ultralytics
    return {"python": platform.python_version(), "platform": platform.platform(), "torch": torch.__version__,
            "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "ultralytics": ultralytics.__version__, "sklearn": sklearn.__version__, "numpy": np.__version__}


def sdir(seed: int) -> Path:
    return OUTA / f"split_{seed}"


def samples_by_id() -> dict:
    return {s["id"]: s for s in load_industrial_dataset()}


def load_split(seed: int, S: dict):
    sp = json.loads((sdir(seed) / "splits.json").read_text(encoding="utf-8"))
    return {k: [S[i] for i in sp[k]] for k in ("seed_train", "seed_val", "pool", "test")}


# ----------------------------------------------------------------------------- phases
def phase_split(seed: int):
    d = sdir(seed)
    d.mkdir(parents=True, exist_ok=True)
    samples = load_industrial_dataset()
    st, sv, pool, test = split_seed_pool_test(samples, seed=seed)
    man = {"split_seed": seed, "seed_train": [s["id"] for s in st], "seed_val": [s["id"] for s in sv],
           "pool": [s["id"] for s in pool], "test": [s["id"] for s in test]}
    ids = [i for k in ("seed_train", "seed_val", "pool", "test") for i in man[k]]
    assert len(ids) == len(set(ids)) == len(samples), "split is not a partition"
    (d / "splits.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    gts = {s["id"]: read_gt(s["mask_path"]) for s in test}
    for ts in TEST_SETS:
        items = test if ts == "all" else [s for s in test if s["suite"] == ts]
        root = d / f"test_{ts}"
        write_yolo_split(root, "test", items, gts)
        (d / f"test_{ts}.yaml").write_text(f"path: {root.as_posix()}\ntrain: images/test\nval: images/test\ntest: images/test\nnames:\n  0: defect\n", encoding="utf-8")
    counts = {k: {"total": len(v), "MVTec_AD": sum(s["suite"] == "MVTec_AD" for s in v), "Magnetic_Tile": sum(s["suite"] == "Magnetic_Tile" for s in v)}
              for k, v in zip(("seed_train", "seed_val", "pool", "test"), (st, sv, pool, test))}
    (d / "split_counts.json").write_text(json.dumps(counts, indent=1), encoding="utf-8")
    print(f"[split {seed}]", counts, flush=True)


def train_detector(root: Path, train_items, val_items, gts, work: Path, name: str) -> Path:
    from ultralytics import YOLO
    write_yolo_split(root, "train", train_items, gts)
    write_yolo_split(root, "val", val_items, gts)
    yaml = root / "data.yaml"
    yaml.write_text(f"path: {root.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: defect\n", encoding="utf-8")
    YOLO(str(YOLO_SEG_CKPT)).train(data=str(yaml), epochs=DET_EPOCHS, imgsz=IMGSZ, batch=16, seed=0, deterministic=True,
                                   project=str(work.resolve()), name=name, exist_ok=True, verbose=False, workers=0, plots=False)
    wdir = work / name / "weights"
    best = wdir / "best.pt" if (wdir / "best.pt").exists() else wdir / "last.pt"
    shutil.rmtree(root, ignore_errors=True)
    return best


def phase_detector(seed: int):
    d = sdir(seed)
    if (d / "detector.json").is_file():
        print(f"[skip] detector {seed}", flush=True)
        return
    S = samples_by_id()
    sp = load_split(seed, S)
    gts = {s["id"]: read_gt(s["mask_path"]) for s in sp["seed_train"] + sp["seed_val"]}
    t0 = time.perf_counter()
    best = train_detector(d / "_det_data", sp["seed_train"], sp["seed_val"], gts, d / "runs", "seed_detector")
    (d / "detector.json").write_text(json.dumps({"weights": str(best.relative_to(ROOT)), "epochs": DET_EPOCHS, "seed": 0,
                                                 "train_sec": round(time.perf_counter() - t0, 1), "env": env_meta()}, indent=1), encoding="utf-8")


class Segmenters:
    def __init__(self):
        self.hq = s1.load_hq_model()
        self.ai = LabelAI(model_path=s1.SAM_CKPT, default_domain_mode="agnostic", color_distance="opencv8")
        self.sam = vt.patch_sam2(self.ai._ensure_predictor())

    def run(self, img, shape, boxes):
        """Same calls and colour order as V16 (HQ-SAM: RGB; Ultralytics SAM 2.1: BGR)."""
        out = {"hq": [], "sam": []}
        if not boxes:
            return out
        self.hq.reset_image()
        self.hq.set_image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        for b in boxes:
            out["hq"].append(vt.hq_one(self.hq, shape, b))
        with self.ai.lock:
            self.sam.reset_image()
            self.sam.set_image(img)
            for b in boxes:
                out["sam"].append(vt.sam2_one(self.sam, shape, b))
        return out


def region_row(sid, split, s, ri, gt, r_gt_masks, b, dconf, m, conf, stab, n_gt):
    f = t1light_features(b, m, conf, stab)
    x1, y1, x2, y2 = b
    box_has_gt = int((gt[y1:y2, x1:x2] > 0).any()) if gt is not None else 0
    if box_has_gt == 0 or not r_gt_masks:
        iou_region = 0.0
    else:
        best_gt = max(r_gt_masks, key=lambda g_m: (int((g_m[y1:y2, x1:x2] > 0).sum()), int(((g_m > 0) & (m > 0)).sum())))
        iou_region = vt.iou(m, best_gt)
    return {"id": sid, "split": split, "suite": s["suite"], "category": s["category"], "region": ri, "n_gt_regions": n_gt,
            "det_conf": round(float(dconf), 6), "iou_region": round(iou_region, 5),
            "iou_union": round(vt.iou(m, gt), 5) if gt is not None else 0.0, "box_has_gt": box_has_gt,
            "box": json.dumps([int(v) for v in b]), **{kf: round(float(vf), 6) for kf, vf in f.items()}}


def infer_images(items, split_name, det, seg: Segmenters, mask_dir: Path | None, with_gt=True):
    reg = {"hq": [], "sam": []}
    imgs = {"hq": [], "sam": []}
    t0 = time.perf_counter()
    for k, s in enumerate(items, 1):
        img = cv2.imread(s["image_path"])
        h, w = img.shape[:2]
        gt = read_gt(s["mask_path"]) if with_gt else None
        gt_regs = gt_regions(gt) if with_gt else []
        r_gt = []
        for gx1, gy1, gx2, gy2 in gt_regs:
            rm = np.zeros_like(gt)
            rm[gy1:gy2, gx1:gx2] = gt[gy1:gy2, gx1:gx2]
            r_gt.append(rm)
        boxes, confs, _ = det_boxes_with_conf(det, img, h, w)
        res = seg.run(img, (h, w), boxes)
        for t in MODELS:
            ms = []
            for ri, ((m, conf, stab), b, dc) in enumerate(zip(res[t], boxes, confs)):
                ms.append(m)
                reg[t].append(region_row(s["id"], split_name, s, ri, gt, r_gt, b, dc, m, conf, stab, len(gt_regs)))
            u = union_masks((h, w), ms)
            row = {"id": s["id"], "split": split_name, "suite": s["suite"], "category": s["category"], "n_boxes": len(boxes),
                   "max_det_conf": round(float(max(confs)), 6) if confs else 0.0, "pred_empty": int(cv2.countNonZero(u) == 0)}
            if with_gt:
                met = compute_mask_metrics(u, gt)
                row.update({"n_gt_regions": len(gt_regs), "iou": round(met["iou"], 5), "dice": round(met["dice"], 5)})
            if mask_dir is not None:
                cv2.imwrite(str(mask_dir / f"{s['id']}__{t}.png"), u)
            imgs[t].append(row)
        if k % 100 == 0 or k == len(items):
            print(f"  [{split_name}] {k}/{len(items)} ({(time.perf_counter() - t0) / 60:.1f} min)", flush=True)
    return reg, imgs


def phase_pool(seed: int, seg: Segmenters):
    from ultralytics import YOLO
    d = sdir(seed)
    if (d / "pool_sam_images.csv").is_file():
        print(f"[skip] pool {seed}", flush=True)
        return
    S = samples_by_id()
    sp = load_split(seed, S)
    det = YOLO(str(ROOT / json.loads((d / "detector.json").read_text())["weights"]))
    md = d / "pool_masks"
    md.mkdir(exist_ok=True)
    reg, imgs = infer_images(sp["pool"], "pool", det, seg, md)
    for t in MODELS:
        wcsv(d / f"pool_{t}_regions.csv", reg[t])
        wcsv(d / f"pool_{t}_images.csv", imgs[t])


def phase_ok(seed: int, seg: Segmenters):
    from ultralytics import YOLO
    d = sdir(seed)
    if (d / "ok_images.csv").is_file():
        print(f"[skip] ok {seed}", flush=True)
        return
    det = YOLO(str(ROOT / json.loads((d / "detector.json").read_text())["weights"]))
    items = collect_ok_images()
    reg, imgs = infer_images(items, "ok", det, seg, None, with_gt=False)
    for t in MODELS:
        wcsv(d / f"ok_{t}_regions.csv", reg[t])
    wcsv(d / "ok_images.csv", imgs["hq"])


_ROUTER = {}


def visa_router(t: str):
    """V16 router: GBDT + LR on VisA tiers only, V16 hyperparameters (analyze_v10.fit_predict)."""
    if t not in _ROUTER:
        dv, _ = av10.load_tiers([str(ROOT / "results_v10" / "tiers" / "tiers_main.csv")])
        F = av10.target_frame(dv, t)
        tr = F[F.suite == "VisA"].reset_index(drop=True)
        _ROUTER[t] = (tr[av10.T1L].to_numpy(float), (tr.iou_full < 0.5).to_numpy())
    return _ROUTER[t]


def score_regions(df: pd.DataFrame, t: str) -> pd.DataFrame:
    df = df.copy()
    df["stability"] = np.nan_to_num(df["stability"].to_numpy(float), nan=0.0)
    df["conf"] = np.nan_to_num(df["conf"].to_numpy(float), nan=0.0)
    Xtr, ytr = visa_router(t)
    if len(df) == 0:
        return df
    pg, pl, _, _, _ = av10.fit_predict(Xtr, ytr, df[av10.T1L].to_numpy(float))
    dc = df["det_conf"].to_numpy(float)
    df["risk_t1l_gbdt"], df["risk_t1l_lr"] = pg, pl
    df["risk_det"] = 1.0 - dc
    df["risk_joint_gbdt"] = 1.0 - dc * (1.0 - pg)
    df["risk_joint_lr"] = 1.0 - dc * (1.0 - pl)
    df["risk_stab"] = -df["stability"].to_numpy(float)
    df["risk_conf"] = -df["conf"].to_numpy(float)
    return df


def phase_score(seed: int):
    d = sdir(seed)
    for t in MODELS:
        score_regions(pd.read_csv(d / f"pool_{t}_regions.csv"), t).to_csv(d / f"pool_{t}_regions_scored.csv", index=False)
        okp = d / f"ok_{t}_regions.csv"
        if okp.is_file():
            score_regions(pd.read_csv(okp), t).to_csv(d / f"ok_{t}_regions_scored.csv", index=False)


def image_risks(reg: pd.DataFrame) -> dict:
    """Image risk = max region risk (V16 rule)."""
    cols = {"t1l": "risk_t1l_gbdt", "joint": "risk_joint_gbdt", "det": "risk_det", "stab": "risk_stab", "conf": "risk_conf"}
    g = reg.groupby("id")
    return {k: g[c].max().to_dict() for k, c in cols.items()}


def build_arms(seed: int, t: str, S: dict):
    d = sdir(seed)
    sp = load_split(seed, S)
    img = pd.read_csv(d / f"pool_{t}_images.csv")
    imap = {r["id"]: r for _, r in img.iterrows()}
    nonempty = [s for s in sp["pool"] if int(imap[s["id"]]["pred_empty"]) == 0]
    n30 = round(BUDGET * len(nonempty))
    R = image_risks(pd.read_csv(d / f"pool_{t}_regions_scored.csv"))

    def top(key):
        return {s["id"] for s in sorted(nonempty, key=lambda s: (-R[key][s["id"]], s["id"]))[:n30]}

    sel = {"conf_b30": top("conf"), "stab_b30": top("stab"), "detconf_b30": top("det"), "joint_b30": top("joint"), "t1l_b30": top("t1l")}
    arms = {"nonempty_b0": lambda sd: set(), "gt100": lambda sd: {s["id"] for s in nonempty},
            "rand_b30": lambda sd: {s["id"] for s in random.Random(seed * 100 + sd).sample(nonempty, n30)}}
    for k, v in sel.items():
        arms[k] = (lambda v_: (lambda sd: v_))(v)
    return nonempty, imap, arms, n30


def train_eval_multi(root: Path, run_name: str, sd: int, work: Path, test_yamls: dict) -> dict:
    from ultralytics import YOLO
    yaml = root / "data.yaml"
    yaml.write_text(f"path: {root.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: defect\n", encoding="utf-8")
    t0 = time.perf_counter()
    model = YOLO(str(YOLO_SEG_CKPT))
    model.train(data=str(yaml), epochs=EPOCHS, imgsz=IMGSZ, batch=16, seed=sd, deterministic=True,
                project=str(work.resolve()), name=run_name, exist_ok=True, verbose=False, workers=0, plots=False)
    met = {"train_sec": round(time.perf_counter() - t0, 1)}
    wdir = Path(model.trainer.save_dir) / "weights"
    best = wdir / "best.pt" if (wdir / "best.pt").exists() else wdir / "last.pt"
    for ts, ty in test_yamls.items():
        ev = YOLO(str(best)).val(data=str(ty), split="test", imgsz=IMGSZ, batch=16, verbose=False, workers=0, plots=False)
        met[f"seg_map50_{ts}"] = round(float(ev.seg.map50), 4)
        met[f"seg_map50_95_{ts}"] = round(float(ev.seg.map), 4)
        met[f"box_map50_{ts}"] = round(float(ev.box.map50), 4)
    (wdir / "last.pt").unlink(missing_ok=True)  # keep best.pt only, to save disk
    return met


def phase_arms(seed: int, seeds=TRAIN_SEEDS):
    d = sdir(seed)
    S = samples_by_id()
    sp = load_split(seed, S)
    csv_path = d / "hitl_downstream.csv"
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8"))) if csv_path.is_file() else []
    done = {(r["model"], r["arm"], int(r["seed"])) for r in rows}
    test_yamls = {ts: d / f"test_{ts}.yaml" for ts in TEST_SETS}
    gts_seed = {s["id"]: read_gt(s["mask_path"]) for s in sp["seed_train"] + sp["seed_val"] + sp["pool"]}
    meta = {}
    for t in MODELS:
        nonempty, imap, arms, n30 = build_arms(seed, t, S)
        for sd in seeds:
            for arm in ARMS:
                gt_ids = arms[arm](sd)
                meta[f"{t}_{arm}_s{sd}"] = {"n_pool": len(nonempty), "n_human_gt": len(gt_ids), "budget_n": n30,
                                             "selected_ids": sorted(gt_ids) if arm not in ("nonempty_b0", "gt100") else None,
                                             "mean_pool_iou": float(np.mean([1.0 if s["id"] in gt_ids else float(imap[s["id"]]["iou"]) for s in nonempty]))}
                if (t, arm, sd) in done:
                    continue
                root = d / "_yolo_data" / f"{t}_{arm}_s{sd}"
                if root.exists():
                    shutil.rmtree(root)
                mb = dict(gts_seed)
                for s in nonempty:
                    if s["id"] not in gt_ids:
                        mb[s["id"]] = cv2.imread(str(d / "pool_masks" / f"{s['id']}__{t}.png"), cv2.IMREAD_GRAYSCALE)
                write_yolo_split(root, "train", list(sp["seed_train"]) + nonempty, mb)
                write_yolo_split(root, "val", sp["seed_val"], gts_seed)
                for attempt in range(3):
                    try:
                        met = train_eval_multi(root, f"{t}_{arm}_s{sd}", sd, d / "yolo_runs", test_yamls)
                        break
                    except Exception as e:  # transient CUDA / file-lock errors on Windows
                        print(f"[retry] {t}_{arm}_s{sd} attempt {attempt}: {e}", flush=True)
                        time.sleep(15)
                else:
                    raise RuntimeError(f"{t}_{arm}_s{sd} failed 3 times")
                met.update({"split": seed, "model": t, "arm": arm, "seed": sd, "n_train": len(sp["seed_train"]) + len(nonempty),
                            "n_pool": len(nonempty), "n_human_gt": len(gt_ids)})
                rows.append(met)
                done.add((t, arm, sd))
                wcsv(csv_path, rows)
                shutil.rmtree(root, ignore_errors=True)
                print(f"[A split {seed}] {t}_{arm}_s{sd}: mAP50 {met['seg_map50_all']} mAP50-95 {met['seg_map50_95_all']} ({met['train_sec']} s)", flush=True)
            (d / "arms_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    (d / "arms_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")


def phase_crossfit(seed: int, seg: Segmenters):
    """Experiment C: labelled detector boxes from training images only (3-fold cross-fitting on seed_train)."""
    from ultralytics import YOLO
    d = sdir(seed)
    if (d / "crossfit_sam_regions.csv").is_file():
        print(f"[skip] crossfit {seed}", flush=True)
        return
    S = samples_by_id()
    sp = load_split(seed, S)
    tr = sorted(sp["seed_train"], key=lambda s: s["id"])
    random.Random(seed).shuffle(tr)
    folds = [tr[i::3] for i in range(3)]
    gts = {s["id"]: read_gt(s["mask_path"]) for s in sp["seed_train"] + sp["seed_val"]}
    allreg = {"hq": [], "sam": []}
    for fi, held in enumerate(folds):
        held_ids = {s["id"] for s in held}
        best = train_detector(d / f"_cf_data_{fi}", [s for s in tr if s["id"] not in held_ids], sp["seed_val"], gts,
                              d / "crossfit_runs", f"cf_detector_{fi}")
        reg, _ = infer_images(held, f"cf{fi}", YOLO(str(best)), seg, None)
        for t in MODELS:
            allreg[t] += reg[t]
    for t in MODELS:
        wcsv(d / f"crossfit_{t}_regions.csv", allreg[t])
        score_regions(pd.DataFrame(allreg[t]), t).to_csv(d / f"crossfit_{t}_regions_scored.csv", index=False)


def phase_selftest(seg: Segmenters):
    """(1) split function with seed 42 reproduces the V16 manifest; (2) V16 detector + this inference code
    reproduce 20 stored V16 pool images (regions, features, IoU) for both models."""
    from ultralytics import YOLO
    out = OUTA / "selftest"
    out.mkdir(parents=True, exist_ok=True)
    samples = load_industrial_dataset()
    st, sv, pool, test = split_seed_pool_test(samples, seed=42)
    v16 = json.loads((V2 / "settingB_splits.json").read_text(encoding="utf-8"))
    split_ok = all([s["id"] for s in a] == v16[k] for a, k in zip((st, sv, pool, test), ("seed_train", "seed_val", "pool", "test")))
    S = {s["id"]: s for s in samples}
    ids = sorted(v16["pool"])[::21][:20]
    reg, _ = infer_images([S[i] for i in ids], "pool", YOLO(str(DET_V16)), seg, None)
    V11 = ROOT / "results_v11" / "setting_b_v11"
    res = {"split_seed42_identical_to_v16": bool(split_ok), "images": ids, "models": {}}
    cols = ["det_conf", "iou_region", "iou_union", "box_has_gt", "fill_box", "inside_frac", "area_img_frac", "n_cc", "solidity", "conf", "stability"]
    for t in MODELS:
        old = pd.read_csv(V11 / f"pool_{t}_regions.csv")
        old = old[old.id.isin(ids)].sort_values(["id", "region"]).reset_index(drop=True)
        new = pd.DataFrame(reg[t]).sort_values(["id", "region"]).reset_index(drop=True)
        same_n = len(old) == len(new)
        maxdiff = {c: float(np.nanmax(np.abs(old[c].to_numpy(float) - new[c].to_numpy(float)))) if same_n and len(old) else None for c in cols}
        res["models"][t] = {"n_regions_old": len(old), "n_regions_new": len(new), "max_abs_diff": maxdiff,
                            "pass": bool(same_n and all(v is not None and v <= 1e-3 for v in maxdiff.values()))}
    res["pass"] = bool(split_ok and all(v["pass"] for v in res["models"].values()))
    res["env"] = env_meta()
    (out / "selftest.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1), flush=True)
    return res["pass"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["selftest", "split", "detector", "pool", "ok", "score", "arms", "crossfit", "all"])
    ap.add_argument("--splits", type=int, nargs="+", default=[101, 102, 103, 104, 105])
    a = ap.parse_args()
    if sys.platform == "win32":  # keep the PC awake while this process runs (released automatically when it exits)
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    OUTA.mkdir(parents=True, exist_ok=True)
    cfg = {"splits": a.splits, "train_seeds": TRAIN_SEEDS, "arms": ARMS, "models": MODELS, "epochs": EPOCHS, "det_epochs": DET_EPOCHS,
           "imgsz": IMGSZ, "budget": BUDGET, "random_draw_seed": "split_seed*100 + training_seed", "router": "VisA-only T1-L GBDT (V16)",
           "image_risk": "max over regions", "tie_break": "image id", "plan": "results_v17/ANALYSIS_PLAN.md (approved 2026-12-22)"}
    (OUTA / "config.json").write_text(json.dumps({**cfg, "env": env_meta()}, indent=1, default=list), encoding="utf-8")
    seg = Segmenters() if a.phase in ("selftest", "pool", "ok", "crossfit", "all") else None
    if a.phase == "selftest":
        sys.exit(0 if phase_selftest(seg) else 1)
    for sp in a.splits:
        t0 = time.perf_counter()
        print(f"===== split {sp}: phase {a.phase}", flush=True)
        if a.phase in ("split", "all") and not (sdir(sp) / "splits.json").is_file():
            phase_split(sp)
        if a.phase in ("detector", "all"):
            phase_detector(sp)
        if a.phase in ("pool", "all"):
            phase_pool(sp, seg)
        if a.phase in ("ok", "all"):
            phase_ok(sp, seg)
        if a.phase in ("score", "all"):
            phase_score(sp)
        if a.phase in ("arms", "all"):
            phase_arms(sp)
        print(f"===== split {sp} done in {(time.perf_counter() - t0) / 60:.1f} min", flush=True)
    if a.phase in ("crossfit", "all"):
        for sp in a.splits:
            phase_crossfit(sp, seg)


if __name__ == "__main__":
    main()
