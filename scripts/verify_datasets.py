"""Verify downloaded third-party benchmark datasets before running full GPU inference.

Checks directory structure and expected defective + defect-free (OK) image counts
matching PaperV13 Section 4.1 (MVTec AD, VisA, Magnetic Tile, KolektorSDD2).
"""
from __future__ import annotations

import argparse
from pathlib import Path

EXPECTED = {
    "MVTec_AD_defective_test": 1258,
    "MVTec_AD_good_test": 467,
    "VisA_defective_test": 1200,
    "Magnetic_Tile_defective": 388,
    "Magnetic_Tile_free": 952,
    "KSDD2_defective": 356,
}


def inspect_datasets(root: Path) -> dict[str, tuple[int, bool]]:
    out: dict[str, tuple[int, bool]] = {}

    # MVTec AD
    mv_dir = root / "mvtec_ad_full"
    mv_def = len([p for p in mv_dir.glob("*/test/*/*.png") if p.parent.name != "good"]) if mv_dir.is_dir() else 0
    mv_ok = len(list(mv_dir.glob("*/test/good/*.png"))) if mv_dir.is_dir() else 0
    out["MVTec_AD_defective_test"] = (mv_def, mv_def == EXPECTED["MVTec_AD_defective_test"])
    out["MVTec_AD_good_test"] = (mv_ok, mv_ok == EXPECTED["MVTec_AD_good_test"])

    # VisA
    vs_dir = root / "visa_raw" / "VisA"
    vs_def = len(list(vs_dir.glob("*/Data/Images/Anomaly/*.JPG"))) + len(list(vs_dir.glob("*/Data/Images/Anomaly/*.png"))) if vs_dir.is_dir() else 0
    out["VisA_defective_test"] = (vs_def, vs_def == EXPECTED["VisA_defective_test"])

    # Magnetic Tile
    mt_dir = root / "magnetic_tile_raw"
    mt_def = sum(len(list((mt_dir / sub).rglob("*.jpg"))) for sub in ["MT_Blowhole", "MT_Break", "MT_Crack", "MT_Fray", "MT_Uneven"] if (mt_dir / sub).is_dir()) if mt_dir.is_dir() else 0
    mt_ok = len(list((mt_dir / "MT_Free").rglob("*.jpg"))) if (mt_dir / "MT_Free").is_dir() else 0
    out["Magnetic_Tile_defective"] = (mt_def, mt_def == EXPECTED["Magnetic_Tile_defective"])
    out["Magnetic_Tile_free"] = (mt_ok, mt_ok == EXPECTED["Magnetic_Tile_free"])

    # KolektorSDD2
    ks_dir = root / "ksdd2_raw"
    ks_gt = len(list(ks_dir.rglob("*_GT.png"))) if ks_dir.is_dir() else 0
    out["KSDD2_defective"] = (ks_gt, ks_gt >= EXPECTED["KSDD2_defective"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Validate third-party industrial defect benchmark directories")
    ap.add_argument("--root", type=Path, default=Path("../industrial_benchmark"), help="Path to industrial_benchmark/")
    a = ap.parse_args()
    root = a.root.resolve()
    print(f"Checking raw benchmarks at: {root}")
    if not root.is_dir():
        print("Directory not found. See DATA_SETUP.md for official dataset download links.")
        raise SystemExit(1)
    res = inspect_datasets(root)
    all_ok = True
    for key, (cnt, ok) in res.items():
        status = "OK" if ok else f"MISMATCH (expected {EXPECTED[key]})"
        all_ok &= ok
        print(f"  {key:28s}: {cnt:5d} [{status}]")
    raise SystemExit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
