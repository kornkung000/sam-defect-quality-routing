"""Automated verification suite for the PaperV13 reproducibility package.

Compatible with both built-in `unittest` and `pytest`:
  python -m unittest tests/test_reproducibility.py -v
  python -m pytest tests/test_reproducibility.py -v
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import reproduce_all  # noqa: E402
import demo_t1l_scorer  # noqa: E402


class TestReproducibility(unittest.TestCase):
    def test_all_paper_claims_recompute(self):
        checks = reproduce_all.verify_all()
        failed = [(name, detail) for name, ok, detail in checks if not ok]
        self.assertFalse(failed, f"Failed reproducibility checks: {failed}")

    def test_live_t1l_demo_examples(self):
        ex_dir = ROOT / "examples"
        cases = {c["file"]: c for c in json.loads((ex_dir / "boxes.json").read_text(encoding="utf-8"))}
        fitted = demo_t1l_scorer.fit_router(backbone="hq", mode="noArea", classifier="gbdt")

        res_clean = demo_t1l_scorer.score_mask(
            ex_dir / "clean_defect_mask.png",
            tuple(cases["clean_defect_mask.png"]["box"]),
            conf=cases["clean_defect_mask.png"]["conf"],
            stability=cases["clean_defect_mask.png"]["stability"],
            fitted=fitted,
        )
        res_flood = demo_t1l_scorer.score_mask(
            ex_dir / "bg_flood_mask.png",
            tuple(cases["bg_flood_mask.png"]["box"]),
            conf=cases["bg_flood_mask.png"]["conf"],
            stability=cases["bg_flood_mask.png"]["stability"],
            fitted=fitted,
        )
        res_frag = demo_t1l_scorer.score_mask(
            ex_dir / "fragmented_mask.png",
            tuple(cases["fragmented_mask.png"]["box"]),
            conf=cases["fragmented_mask.png"]["conf"],
            stability=cases["fragmented_mask.png"]["stability"],
            fitted=fitted,
        )

        self.assertGreaterEqual(res_clean["features"]["solidity"], 0.0)
        self.assertLessEqual(res_clean["features"]["solidity"], 1.0)
        self.assertEqual(res_clean["features"]["inside_frac"], 1.0)
        self.assertLess(res_flood["features"]["inside_frac"], 0.15)
        self.assertGreaterEqual(res_frag["features"]["n_cc"], 10)
        self.assertLess(res_clean["risk_iou_lt_0_5"], 0.30)
        self.assertGreater(res_frag["risk_iou_lt_0_5"], res_clean["risk_iou_lt_0_5"])
        self.assertGreater(res_flood["risk_iou_lt_0_5"], res_clean["risk_iou_lt_0_5"])

    def test_no_local_absolute_path_leaks(self):
        pilot = json.loads((ROOT / "results_v11" / "timing_pilot" / "pilot_manifest_30.json").read_text(encoding="utf-8"))
        meta = json.loads((ROOT / "results_v10" / "sam2l" / "run_metadata.json").read_text(encoding="utf-8"))
        for row in pilot:
            for key in ("image_path", "mask_path"):
                val = row[key]
                self.assertTrue(val.startswith("industrial_benchmark/"), f"Expected relative path, got {val}")
                self.assertNotIn(":\\", val)
                self.assertNotIn(":/", val)
                self.assertFalse(val.startswith("/Users/"))
        self.assertEqual(meta["model"], "models/sam2.1_l.pt")


if __name__ == "__main__":
    unittest.main()
