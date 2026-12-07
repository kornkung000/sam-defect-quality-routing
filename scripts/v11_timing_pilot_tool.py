"""Standalone Human-Timing Pilot Helper for PaperV11 (Step 6).

Deterministically selects 30 stratified defective industrial images
(10 MVTec AD + 10 VisA + 5 Magnetic Tile + 5 KolektorSDD2) and provides an
interactive stopwatch CLI/OpenCV viewer to record empirical operator unit times
(t_box, t_edit, t_click, t_poly) without modifying V11 results.

Outputs a per-image CSV plus an empirical summary JSON plugged directly into
Eq. (5) and Eq. (6) using results_v11/analysis/v11_results.json.

Usage (repo root):
  .venv/Scripts/python.exe scripts/v11_timing_pilot_tool.py --manifest-only
  .venv/Scripts/python.exe scripts/v11_timing_pilot_tool.py --operator op1
  .venv/Scripts/python.exe scripts/v11_timing_pilot_tool.py --summarize
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import stage1_benchmark_v6 as s1  # noqa: E402

DEFAULT_OUT = ROOT / "results_v11" / "timing_pilot"
COUNTS = {"MVTec_AD": 10, "VisA": 10, "Magnetic_Tile": 5, "KSDD2": 5}


def build_stratified_manifest(seed: int = 2026) -> list[dict]:
    main_samples, _ = s1.load_samples({"MVTec_AD", "VisA", "Magnetic_Tile"})
    ksdd2_p = ROOT / "results_v7" / "ksdd2_samples.json"
    ksdd2_samples = json.loads(ksdd2_p.read_text(encoding="utf-8")) if ksdd2_p.is_file() else []
    all_samples = main_samples + ksdd2_samples

    rng = random.Random(seed)
    manifest = []
    for suite, target_n in COUNTS.items():
        pool = [s for s in all_samples if s["suite"] == suite]
        cats = sorted({s["category"] for s in pool})
        by_cat = {c: sorted([s for s in pool if s["category"] == c], key=lambda x: x["id"]) for c in cats}
        for c in cats:
            rng.shuffle(by_cat[c])
        picked = []
        idx = 0
        while len(picked) < target_n and any(idx < len(by_cat[c]) for c in cats):
            cat_order = list(cats)
            rng.shuffle(cat_order)
            for c in cat_order:
                if idx < len(by_cat[c]) and len(picked) < target_n:
                    picked.append(by_cat[c][idx])
            idx += 1
        for s in picked:
            manifest.append({
                "id": s["id"],
                "suite": s["suite"],
                "category": s["category"],
                "image_path": s["image_path"],
                "mask_path": s["mask_path"],
            })
    return manifest


def record_pilot(manifest: list[dict], out_csv: Path, operator: str, no_gui: bool = False):
    done = set()
    rows = []
    if out_csv.is_file():
        with out_csv.open(encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        done = {(r["operator"], r["id"]) for r in rows}

    print(f"Starting timing pilot for operator='{operator}' ({len(manifest)} images, {len(done)} already recorded).")
    print("For each image, press ENTER when starting and ENTER when finishing each task (box, edit, click, poly).")
    for idx, item in enumerate(manifest, 1):
        if (operator, item["id"]) in done:
            continue
        print(f"\n[{idx}/{len(manifest)}] {item['suite']} / {item['category']} / {item['id']}")
        print(f"  Image: {item['image_path']}")
        if not no_gui:
            img = cv2.imread(item["image_path"])
            if img is not None:
                h, w = img.shape[:2]
                scale = min(1.0, 900.0 / max(h, w))
                disp = cv2.resize(img, (int(w * scale), int(h * scale))) if scale < 1.0 else img
                cv2.imshow("Timing Pilot Sample (press any key in image window or use terminal)", disp)
                cv2.waitKey(1)

        rec = {
            "operator": operator,
            "id": item["id"],
            "suite": item["suite"],
            "category": item["category"],
        }
        for phase, desc in [
            ("t_box_s", "draw coarse bounding box"),
            ("t_edit_s", "inspect proposed mask (QC pass/fail decision)"),
            ("t_click_s", "place one corrective click"),
            ("t_poly_s", "manually trace full defect polygon"),
        ]:
            input(f"  -> Press ENTER to START [{phase}: {desc}]...")
            t0 = time.perf_counter()
            input(f"  -> Press ENTER when FINISHED [{phase}]...")
            dt = time.perf_counter() - t0
            rec[phase] = round(dt, 3)
            print(f"     Recorded {phase} = {dt:.2f} s")

        rows.append(rec)
        with out_csv.open("w", newline="", encoding="utf-8") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(rec.keys()))
            wr.writeheader()
            wr.writerows(rows)

    if not no_gui:
        cv2.destroyAllWindows()
    print(f"\nSaved pilot timings to {out_csv}")


def summarize_pilot(out_dir: Path):
    csvs = sorted(out_dir.glob("pilot_timings*.csv"))
    if not csvs:
        raise SystemExit(f"No pilot_timings*.csv found in {out_dir}")
    all_rows = []
    for p in csvs:
        with p.open(encoding="utf-8") as fh:
            all_rows.extend(list(csv.DictReader(fh)))
    if not all_rows:
        raise SystemExit("Timing CSVs are empty.")

    res_p = ROOT / "results_v11" / "analysis" / "v11_results.json"
    if not res_p.is_file():
        res_p = ROOT / "results_v10" / "analysis" / "v10_results.json"
    R = json.loads(res_p.read_text(encoding="utf-8"))

    t_box = float(np.mean([float(r["t_box_s"]) for r in all_rows]))
    t_edit = float(np.mean([float(r["t_edit_s"]) for r in all_rows]))
    t_click = float(np.mean([float(r["t_click_s"]) for r in all_rows]))
    t_poly = float(np.mean([float(r["t_poly_s"]) for r in all_rows]))

    hq = R["cost_v10"]["pooled"]["hq"]
    Rr = float(hq["regions_per_image"])
    e0 = float(hq["e0"])
    g = np.asarray(hq["grid"], float)
    t_man = Rr * t_poly

    out = {
        "n_observations": len(all_rows),
        "n_operators": len({r["operator"] for r in all_rows}),
        "mean_times_s": {"t_box": t_box, "t_edit": t_edit, "t_click": t_click, "t_poly": t_poly},
        "median_times_s": {
            "t_box": float(np.median([float(r["t_box_s"]) for r in all_rows])),
            "t_edit": float(np.median([float(r["t_edit_s"]) for r in all_rows])),
            "t_click": float(np.median([float(r["t_click_s"]) for r in all_rows])),
            "t_poly": float(np.median([float(r["t_poly_s"]) for r in all_rows])),
        },
        "manual_time_per_image_s": t_man,
        "eq5_redraw_at_20pct_err": {},
    }
    for key in ("T1L_gbdt", "stability", "random"):
        eps = np.asarray(hq["escape_curves"][key], float)
        E = (1.0 - g) * eps
        ok = np.where(E <= 0.20 + 1e-12)[0]
        if len(ok):
            i = int(ok[0])
            b = float(g[i])
            cb = e0 - float(E[i])
            Ts = float(Rr * (t_box + b * t_edit + cb * t_poly))
            out["eq5_redraw_at_20pct_err"][key] = {"b": b, "T_s": Ts, "saving": float(1.0 - Ts / t_man)}

    (out_dir / "timing_pilot_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--operator", default="op1")
    ap.add_argument("--manifest-only", action="store_true")
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--no-gui", action="store_true")
    a = ap.parse_args()
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    manifest_p = out / "pilot_manifest_30.json"
    if manifest_p.is_file():
        manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    else:
        manifest = build_stratified_manifest(seed=2026)
        manifest_p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if a.manifest_only:
        print(f"Wrote {len(manifest)}-image manifest to {manifest_p}")
        return
    if a.summarize:
        summarize_pilot(out)
        return
    record_pilot(manifest, out / "pilot_timings.csv", operator=a.operator, no_gui=a.no_gui)


if __name__ == "__main__":
    main()
