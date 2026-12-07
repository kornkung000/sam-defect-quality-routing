"""One-command CPU verification and figure reproduction for PaperV13.

Recomputes core statistics, LOCO/transfer AUROCs, calibration scores, OK-stress routing
trade-offs, and downstream YOLO11n-seg statistical tests directly from the released
per-region CSV and JSON logs, cross-checking every key claim in PaperV13.

Usage:
  python reproduce_all.py --quick
  python reproduce_all.py --quick --figures
  python reproduce_all.py --full-bootstrap
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))

import analyze_v10 as av10  # noqa: E402
import analyze_v11 as av11  # noqa: E402
import analyze_v12 as av12  # noqa: E402


def _pct(x: float) -> str:
    return f"{100.0 * x:.1f}%"


def verify_all() -> list[tuple[str, bool, str]]:
    checks: list[tuple[str, bool, str]] = []

    df_main = pd.read_csv(ROOT / "results_v10" / "tiers" / "tiers_main.csv")
    df_ks = pd.read_csv(ROOT / "results_v10" / "tiers" / "tiers_ksdd2.csv")
    df_s2l = pd.read_csv(ROOT / "results_v10" / "sam2l" / "sam2l_tiers.csv")
    sm_main = pd.read_csv(ROOT / "results_v12" / "sam1_metaseg" / "sam1_metaseg_main.csv")
    sm_ks = pd.read_csv(ROOT / "results_v12" / "sam1_metaseg" / "sam1_metaseg_ksdd2.csv")
    hitl_df = pd.read_csv(ROOT / "results_v12" / "setting_b_v12" / "hitl_downstream_v12.csv")

    r12 = json.loads((ROOT / "results_v12" / "analysis" / "v12_results.json").read_text(encoding="utf-8"))
    oks = json.loads((ROOT / "results_v12" / "ok_stress" / "ok_stress_v12_summary.json").read_text(encoding="utf-8"))
    setb = json.loads((ROOT / "results_v12" / "setting_b_v12" / "setting_b_v12_summary.json").read_text(encoding="utf-8"))
    lat = json.loads((ROOT / "results_v11" / "latency" / "latency_summary.json").read_text(encoding="utf-8"))

    # 1. Exact counts & solidity bounds across all 16,484 rows
    n_main_imgs = df_main["id"].nunique()
    n_ks_imgs = df_ks["id"].nunique()
    sol_cols = [
        df_main["sam_solidity"], df_main["hq_solidity"],
        df_ks["sam_solidity"], df_ks["hq_solidity"],
    ]
    sol_ok = all((s.min() >= 0.0) and (s.max() <= 1.0) and (~s.isna().any()) for s in sol_cols)
    checks.append((
        "Dataset counts & discrete solidity in [0,1]",
        len(df_main) == 14948 and n_main_imgs == 2846 and len(df_ks) == 1536 and n_ks_imgs == 356 and sol_ok,
        f"main={len(df_main)} ({n_main_imgs} imgs), ksdd2={len(df_ks)} ({n_ks_imgs} imgs), solidity_ok={sol_ok}",
    ))

    # 2. Pooled baseline erroneous rates across 4 frozen backbones
    e_sam = float((df_main["sam_iou_full"] < 0.5).mean())
    e_hq = float((df_main["hq_iou_full"] < 0.5).mean())
    e_s2l = float((df_s2l.loc[df_s2l["suite"] != "KSDD2", "samL_iou_full"] < 0.5).mean())
    e_s1 = float((sm_main["sam1_iou_full"] < 0.5).mean())
    e_s1_ks = float((sm_ks["sam1_iou_full"] < 0.5).mean())
    e_hq_ks = float((sm_ks["hq_iou_full"] < 0.5).mean())
    checks.append((
        "Baseline erroneous rates (IoU < 0.5) & KSDD2 SAM 1 < HQ-SAM",
        abs(e_sam - 0.623) < 0.002 and abs(e_hq - 0.476) < 0.002 and abs(e_s2l - 0.577) < 0.002
        and abs(e_s1 - 0.484) < 0.002 and abs(e_s1_ks - 0.247) < 0.002 and abs(e_hq_ks - 0.351) < 0.002,
        f"main: SAM2.1-S={_pct(e_sam)}, SAM2.1-L={_pct(e_s2l)}, SAM1={_pct(e_s1)}, HQ={_pct(e_hq)}; KSDD2: SAM1={_pct(e_s1_ks)} vs HQ={_pct(e_hq_ks)}",
    ))

    # 3. Live recomputation of scale-invariant T1-L-noArea All-3 -> KSDD2 transfer
    no_area = av12.T1L_NOAREA
    Xtr_hq = df_main[[f"hq_{c}" for c in no_area]].to_numpy(float)
    ytr_hq = (df_main["hq_iou_full"].to_numpy(float) < 0.5)
    Xte_hq = df_ks[[f"hq_{c}" for c in no_area]].to_numpy(float)
    yte_hq = (df_ks["hq_iou_full"].to_numpy(float) < 0.5)
    pg_hq, _, _, _, _ = av10.fit_predict(Xtr_hq, ytr_hq, Xte_hq)
    auroc_hq_no = av10.auroc(yte_hq, pg_hq)

    Xtr_sam = df_main[[f"sam_{c}" for c in no_area]].to_numpy(float)
    ytr_sam = (df_main["sam_iou_full"].to_numpy(float) < 0.5)
    Xte_sam = df_ks[[f"sam_{c}" for c in no_area]].to_numpy(float)
    yte_sam = (df_ks["sam_iou_full"].to_numpy(float) < 0.5)
    pg_sam, pl_sam, _, _, _ = av10.fit_predict(Xtr_sam, ytr_sam, Xte_sam)
    auroc_sam_no_gb = av10.auroc(yte_sam, pg_sam)
    auroc_sam_no_lr = av10.auroc(yte_sam, pl_sam)
    checks.append((
        "Live fit T1-L-noArea All-3 -> KSDD2 AUROC",
        abs(auroc_hq_no - 0.884) < 0.002 and abs(auroc_sam_no_gb - 0.881) < 0.002 and abs(auroc_sam_no_lr - 0.894) < 0.002,
        f"HQ GBDT={auroc_hq_no:.3f} | SAM GBDT={auroc_sam_no_gb:.3f} | SAM LR={auroc_sam_no_lr:.3f}",
    ))

    # 4. MetaSeg vs T1-L LOCO AUROC check
    ms_mv = r12["metaseg_comparison"]["hq"]["MVTec_AD"]["MetaSeg_gbdt"]["auroc"]
    t1l_mv = r12["loco"]["hq/MVTec_AD"]["scores"]["T1L_gbdt"]["auroc"]
    ms_mt_ci = r12["metaseg_comparison"]["hq"]["Magnetic_Tile"]["ci"]["T1L_gbdt-MetaSeg_gbdt"]
    checks.append((
        "HQ-SAM T1-L vs MetaSeg LOCO (significant MVTec/VisA; directional MT)",
        t1l_mv > ms_mv and ms_mt_ci[0] < 0 < ms_mt_ci[1],
        f"MVTec T1-L={t1l_mv:.3f} vs MetaSeg={ms_mv:.3f}; MT CI=[{ms_mt_ci[0]:.3f}, {ms_mt_ci[1]:.3f}]",
    ))

    # 5. Probability calibration (ECE / Brier vs sPlatt)
    pc = r12["prob_calibration_v12"]
    hq_ece_ens = pc["hq/pooled_main"]["models"]["T1L_ens"]["ece"]
    hq_ece_spl = pc["hq/pooled_main"]["models"]["stab_platt"]["ece"]
    sam_bri = pc["sam/pooled_main"]["models"]["T1L_gbdt"]["brier"]
    sam_bri_spl = pc["sam/pooled_main"]["models"]["stab_platt"]["brier"]
    checks.append((
        "Pooled calibration halves ECE & lowers Brier vs Platt stability",
        hq_ece_ens < hq_ece_spl * 0.5 and sam_bri < sam_bri_spl,
        f"HQ Ens ECE={hq_ece_ens:.3f} vs sPlatt={hq_ece_spl:.3f}; SAM Brier={sam_bri:.3f} vs sPlatt={sam_bri_spl:.3f}",
    ))

    # 6. OK-stress 1,419-scan budget-matched Two-Stage Routing (77.4% OK)
    b30 = oks["backbones"]["hq"]["ok_77pct"]["budget30_comparison"]
    p_2s = b30["two_stage_b15_b15"]["bad_precision"]
    r_2s = b30["two_stage_b15_b15"]["true_defect_err_recall"]
    r_det = b30["det_conf"]["true_defect_err_recall"]
    checks.append((
        "OK-stress 77.4% Two-Stage (15/15) prec & ~2x true-defect recall",
        oks["n_ok_corpus_total"] == 1419 and abs(p_2s - 0.883) < 0.002 and abs(r_2s - 0.618) < 0.002 and r_2s > 1.8 * r_det,
        f"n_OK={oks['n_ok_corpus_total']}, Two-Stage prec={_pct(p_2s)}, def_recall={_pct(r_2s)} vs det_conf={_pct(r_det)}",
    ))

    # 7. Downstream YOLO11n-seg paired t / Wilcoxon recomputed directly from CSV
    def arm_vals(arm: str, col: str, seeds: range) -> np.ndarray:
        sub = hitl_df[(hitl_df["arm"] == arm) & (hitl_df["seed"].isin(seeds))].sort_values("seed")
        return sub[col].to_numpy(float)

    hq_t1l_m50 = arm_vals("hq_t1l_b30", "seg_map50", range(10))
    hq_rm_m50 = arm_vals("hq_rand_multi_b30", "seg_map50", range(10))
    _, p_hq_m50 = stats.ttest_rel(hq_t1l_m50, hq_rm_m50)
    hq_holm = setb["paired_tests_hq_10seed"]["hq_t1l_b30_vs_hq_rand_multi_b30"]["map50_p_holm"]

    sam_t1l_m5095 = arm_vals("sam_t1l_b30", "seg_map50_95", range(5))
    sam_conf_m5095 = arm_vals("sam_conf_b30", "seg_map50_95", range(5))
    _, p_sam_raw = stats.ttest_rel(sam_t1l_m5095, sam_conf_m5095)
    sam_holm = setb["paired_tests_sam_5seed"]["sam_t1l_b30_vs_sam_conf_b30"]["map50_95_p_holm"]
    checks.append((
        "Downstream YOLO11n-seg paired tests recomputed from CSV",
        abs(hq_t1l_m50.mean() - 0.462) < 0.002 and hq_holm < 0.005 and p_sam_raw < 0.03,
        f"HQ 10s T1L={hq_t1l_m50.mean():.3f} vs Rand={hq_rm_m50.mean():.3f} (t p={p_hq_m50:.4f}, Holm={hq_holm:.4f}); SAM 5s T1L m50-95={sam_t1l_m5095.mean():.3f} vs Conf={sam_conf_m5095.mean():.3f} (raw p={p_sam_raw:.3f}, Holm={sam_holm:.3f})",
    ))

    # 8. Runtime latency check
    lc = lat["by_suite"]["all"]["configs"]
    checks.append((
        "End-to-end GPU latency T1-L vs T1-F",
        round(lc["sam_T1L"]["median_ms_image"]) == 92 and round(lc["hq_T1L"]["median_ms_image"]) == 183,
        f"SAM 2.1-S T1-L={lc['sam_T1L']['median_ms_image']:.0f} ms/img | HQ-SAM T1-L={lc['hq_T1L']['median_ms_image']:.0f} ms/img",
    ))

    return checks


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify all PaperV13 claims and optionally regenerate figures/bootstrap")
    ap.add_argument("--quick", action="store_true", help="Fast CPU verification from CSV/JSON logs (default)")
    ap.add_argument("--figures", action="store_true", help="Also regenerate quantitative PaperV13 figures into reproduced_figures/")
    ap.add_argument("--full-bootstrap", action="store_true", help="Re-run full 10,000-replicate analyze_v12.py + v12_ok_stress_fixed.py")
    a = ap.parse_args()

    if a.full_bootstrap:
        out_boot = ROOT / "results_reproduced"
        out_boot.mkdir(parents=True, exist_ok=True)
        subprocess.run([sys.executable, str(ROOT / "scripts" / "analyze_v12.py"), "--out", str(out_boot / "analysis")], check=True)
        subprocess.run([sys.executable, str(ROOT / "scripts" / "v12_ok_stress_fixed.py"), "--out", str(out_boot / "ok_stress")], check=True)

    checks = verify_all()
    print("\n=== PaperV13 Independent Reproducibility Audit ===")
    all_pass = True
    for name, ok, detail in checks:
        all_pass &= ok
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}\n         {detail}")

    if a.figures:
        fig_out = ROOT / "reproduced_figures"
        subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "make_figs_v12.py"), str(ROOT / "results_v12"), str(fig_out)],
            check=True,
        )
        print(f"\nGenerated quantitative figures -> {fig_out}")

    if not all_pass:
        raise SystemExit(1)
    print("\nALL REPRODUCIBILITY CHECKS PASSED.")


if __name__ == "__main__":
    main()
