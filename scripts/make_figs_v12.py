"""PaperV12 publication figures (600 DPI PNG + vector PDF) from results_v12/ & results_v11/.

Generates 10 figures (+ Supplementary Fig. S1 & Graphical Abstract):
  0. fig_v12_graphical_abstract : Clean 3-panel Graphical Abstract (Zero error-bar clutter!)
  1. fig_v12_workflow           : Workflow diagram with embedded real industrial defect thumbnails (Fig. 1)
  2. fig_v12_segmentation       : 4-panel clean 5-curve segmentation IoU incl. SAM 1 ViT-B ablation (Fig. 2)
  S1. fig_v12_supp_seg_full     : Supplementary full segmentation curves (+centre, SalRepair-ZS, 3-click)
  3. fig_v12_escape             : 2-panel escape-rate curves & overconfident upturn (Fig. 4)
  4. fig_v12_ablation           : 3-panel ablation (HQ w/ MetaSeg & T1L-noArea, SAM, KSDD2 importance) (Fig. 5)
  5. fig_v12_calibration        : 2-panel 10-bin reliability diagrams incl. Platt-calibrated Stability (Fig. 6)
  6. fig_v12_cost               : 3-panel equal-quality cost curves incl. Click-rev Stability/T1-L (Fig. 7)
  7. fig_v12_ok_stress          : 3-panel OK-stress test (SAM Native conf + b=30% budget trade-off) (Fig. 8)
  8. fig_v12_hitl_downstream    : 2-panel Dual-Backbone HITL (multi-draw Random + sam_conf_b30 + 5s anchor) (Fig. 9)

Usage: .venv/Scripts/python.exe scripts/make_figs_v12.py results_v12 results_v12/figures
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.offsetbox import AnnotationBbox, OffsetImage  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
import numpy as np  # noqa: E402

RES = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results_v12")
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else RES / "figures"
OUT.mkdir(parents=True, exist_ok=True)
V11 = RES.parent / "results_v11"

R = json.loads((RES / "analysis" / "v12_results.json").read_text(encoding="utf-8"))
LAT = json.loads((V11 / "latency" / "latency_summary.json").read_text(encoding="utf-8"))
SAM2L = json.loads((V11 / "sam2l" / "sam2l_summary.json").read_text(encoding="utf-8"))
OKS = json.loads((RES / "ok_stress" / "ok_stress_v12_summary.json").read_text(encoding="utf-8"))
SETB_PATH = RES / "setting_b_v12" / "setting_b_v12_summary.json"
SETB = json.loads(SETB_PATH.read_text(encoding="utf-8")) if SETB_PATH.exists() else None

C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#555555", "#e6e6e6"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "lines.linewidth": 2.0,
    "legend.frameon": False, "savefig.dpi": 600,
})
SUITES = [("MVTec_AD", "MVTec AD"), ("VisA", "VisA"), ("Magnetic_Tile", "Magnetic Tile"), ("KSDD2", "KSDD2 (hold-out)")]
CONDS = [("pad10", "+10%"), ("pad30", "+30%"), ("pad50", "+50%"), ("jitter", "jitter")]


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ------------------------------------------------------------------ 0. Graphical Abstract V12
def fig_graphical_abstract():
    fig = plt.figure(figsize=(13.8, 5.4))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.04, 1.04, 1.08], wspace=0.38, left=0.04, right=0.98, top=0.84, bottom=0.11)
    fig.suptitle(
        "Domain-Invariant Quality-Aware Review Routing for Zero-Shot Promptable Industrial Defect Segmentation",
        fontsize=11.8, fontweight="bold", color=INK, y=0.955,
    )

    # Panel 1: 4-Backbone + Decoder/Surface Split (Main vs KSDD2)
    ax1 = fig.add_subplot(gs[0, 0])
    cp = R["cost_v10"]["pooled"]
    s1c = R["sam1_control"]
    main_errs = [
        100 * cp["sam"]["e0"],
        100 * SAM2L["pooled_main_erroneous_box"],
        100 * s1c["pooled_main_erroneous_sam1_box"],
        100 * s1c["pooled_main_erroneous_hq_box"],
    ]
    ks_errs = [
        100 * R["transfer"]["sam/MVTec_AD+VisA+Magnetic_Tile->KSDD2"]["erroneous"],
        100 * SAM2L["suites"]["KSDD2"]["pooled_erroneous_box"],
        100 * s1c["pooled_ksdd2_erroneous_sam1_box"],
        100 * s1c["pooled_ksdd2_erroneous_hq_box"],
    ]
    x = np.arange(4)
    w = 0.36
    b1 = ax1.bar(x - w / 2, main_errs, width=w, color=C[0], label="Pooled Main (14,948)")
    b2 = ax1.bar(x + w / 2, ks_errs, width=w, color=C[1], label="KSDD2 Steel (1,536)")
    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, v + 1.0, f"{v:.1f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=INK)
    ax1.set_xticks(x, ["SAM 2.1-S\n(46M)", "SAM 2.1-L\n(224M)", "SAM 1\nViT-B", "HQ-SAM\nViT-B"], fontsize=7.4)
    ax1.set_ylim(0, 74)
    ax1.set_ylabel("Masks below IoU 0.5 (%)", fontsize=8.6)
    ax1.set_title("1. Controlled 4-Backbone Audit", fontsize=9.8, fontweight="bold", color=INK, pad=8)
    ax1.legend(loc="upper right", fontsize=7.2)
    ax1.text(0.5, -0.19, "HQ-SAM helps object MVTec +50% (+0.085 IoU),\nwhereas vanilla SAM 1 wins grained steel KSDD2 (24.7% vs 35.1%)",
             transform=ax1.transAxes, ha="center", va="top", fontsize=7.2, color=INK2)

    # Panel 2: Single-Pass Calibrated T1-L Architecture
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_xlim(0, 100)
    ax2.set_ylim(0, 100)
    ax2.axis("off")
    ax2.set_title("2. Single-Pass Tier 1-Light Router", fontsize=9.8, fontweight="bold", color=INK, pad=8)

    def gbox(xb, yb, wb, hb, title, sub="", fc="#f6f8fb", ec=INK2, lw=1.3, tc=INK):
        ax2.add_patch(FancyBboxPatch((xb, yb), wb, hb, boxstyle="round,pad=1.0,rounding_size=2.5", fc=fc, ec=ec, lw=lw))
        if sub:
            ax2.text(xb + wb / 2, yb + hb * 0.66, title, ha="center", va="center", fontsize=8.0, fontweight="bold", color=tc)
            ax2.text(xb + wb / 2, yb + hb * 0.27, sub, ha="center", va="center", fontsize=7.0, color=INK2)
        else:
            ax2.text(xb + wb / 2, yb + hb / 2, title, ha="center", va="center", fontsize=8.0, fontweight="bold", color=tc)

    def garr(x1, y1, x2, y2, col=INK):
        ax2.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", color=col, lw=1.4))

    gbox(10, 81, 80, 14, "Frozen SAM / HQ-SAM", "Coarse box B  →  mask M, logits ℓ, native score", fc="#f4f5f7", ec=INK2)
    garr(50, 80, 50, 72)
    t1l_lo = round(LAT["by_suite"]["all"]["configs"]["sam_T1L"]["median_ms_image"])
    t1l_hi = round(LAT["by_suite"]["all"]["configs"]["hq_T1L"]["median_ms_image"])
    ece_ens = R["prob_calibration_v12"]["hq/pooled_main"]["models"]["T1L_ens"]["ece"]
    ece_nat = R["prob_calibration_v12"]["hq/pooled_main"]["models"]["native_risk"]["ece"]
    ece_spl = R["prob_calibration_v12"]["hq/pooled_main"]["models"]["stab_platt"]["ece"]
    gbox(4, 44, 92, 27, "7-Feature T1-L (No Appearance Cues) & T1-L-noArea",
         f"Exact discrete raster geometry + native IoU + Stab(M) | {t1l_lo}–{t1l_hi} ms/img\n"
         f"ECE {ece_nat:.3f} (nat.) / {ece_spl:.3f} (Platt Stab.) → {ece_ens:.3f} (Ens); beats MetaSeg",
         fc="#eaf2fd", ec=C[0], lw=1.8, tc=C[0])
    garr(28, 43, 24, 32, C[1])
    garr(72, 43, 76, 32, C[2])
    gbox(3, 10, 43, 21, "Top b% High Risk", "Human QC Review\n(+Stage-1 FP gate if OK high)", fc="#fff2ea", ec=C[1], lw=1.5, tc=C[1])
    gbox(54, 10, 43, 21, "Rest 1 − b% Low Risk", "Auto-Accepted\n(monotone low escape)", fc="#eafaf5", ec=C[2], lw=1.5, tc="#00876c")
    ax2.text(50, -3.5, "No colour/contrast heuristics → zero-shot KSDD2 up to 0.894 (LR)", ha="center", va="bottom", fontsize=7.0, color=INK2)

    # Panel 3: Crisp Clean Outcomes (NO overlapping error bars!)
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.set_title("3. Downstream HITL & Efficiency ROI", fontsize=9.8, fontweight="bold", color=INK, pad=8)
    if SETB:
        a10 = SETB["arms_hq_10seed"]
        a5 = SETB["arms_hq_5seed"]
        pt10 = SETB["paired_tests_hq_10seed"]
        horiz_items = [
            ("Unfiltered b=0%\n(10-seed HQ)", a10["hq_nonempty_b0"]["seg_map50"]["mean"], INK2),
            ("50% Filter (no rev.)\n(5-seed HQ)", a5["hq_t1l_filter50"]["seg_map50"]["mean"], "#8c8c8c"),
            ("Rand. Multi 30%\n(10-seed HQ)", a10["hq_rand_multi_b30"]["seg_map50"]["mean"], C[4]),
            ("T1-L 30% HITL\n(10-seed HQ)", a10["hq_t1l_b30"]["seg_map50"]["mean"], C[0]),
            ("Det. 100% GT\n(10-seed HQ)", a10["hq_detected_100gt"]["seg_map50"]["mean"], C[2]),
        ]
        ys = np.arange(len(horiz_items))
        bars3 = ax3.barh(ys, [z[1] for z in horiz_items], color=[z[2] for z in horiz_items], height=0.58)
        for bar, (_, val, _) in zip(bars3, horiz_items):
            ax3.text(val + 0.008, bar.get_y() + bar.get_height() / 2, f"{val:.3f}", va="center", ha="left", fontsize=7.8, fontweight="bold", color=INK)
        ax3.set_yticks(ys, [z[0] for z in horiz_items], fontsize=7.1)
        ax3.invert_yaxis()
        ax3.set_xlim(0.28, 0.625)
        ax3.set_xlabel("Downstream YOLO11n-seg Mask mAP50", fontsize=8.4)
        d_b0 = pt10["hq_t1l_b30_vs_hq_nonempty_b0"]["map50_diff"]
        gc = 100 * a10["hq_t1l_b30"]["detected_gap_closure_m50"]
        ax3.text(0.97, 0.96, f"T1-L 30% HITL: +{d_b0:.3f} (p<0.001)\n{gc:.0f}% of detected GT gap closed",
                 transform=ax3.transAxes, ha="right", va="top", fontsize=7.0, fontweight="bold", color=C[0],
                 bbox=dict(facecolor="#eef4fc", edgecolor=C[0], boxstyle="round,pad=0.25"))
    rl_red = 100 * cp["hq"]["redraw_cases"]["tpoly=79.2/tedit=10.0"]["T1L_gbdt"]["res<=20%"]["review_load_vs_random"]
    sav = 100 * cp["hq"]["redraw_cases"]["tpoly=79.2/tedit=10.0"]["T1L_gbdt"]["res<=20%"]["saving"]
    csav = 100 * cp["hq"]["interactive_cases"]["tpoly=79.2/tedit=10.0"]["T1L_gbdt"]["res<=20%"]["saving"]
    ax3.text(0.5, -0.19, f"−{rl_red:.1f}% human QC volume vs Random at ≤20% err.\nTime saved: {sav:.1f}% redraw / {csav:.1f}% click-first ($t_{{\\mathrm{{poly}}}}$=79.2 s)",
             transform=ax3.transAxes, ha="center", va="top", fontsize=7.2, color=INK2)

    save(fig, "fig_v12_graphical_abstract")


# ------------------------------------------------------------------ 1. Fig. 1 workflow (with real thumbnails!)
def fig_workflow():
    fig, ax = plt.subplots(figsize=(12.8, 5.2))
    ax.set_xlim(-1.5, 108.5)
    ax.set_ylim(-2.0, 44.5)
    ax.axis("off")

    def box(x, y, w, h, title, body, edge=INK2, fill="#f7f8fa", lw=1.3, fsize=6.8, lspace=1.36):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.35,rounding_size=1.1", fc=fill, ec=edge, lw=lw))
        ax.text(x + w / 2, y + h - 1.2, title, ha="center", va="top", fontsize=8.3, weight="bold", color=INK)
        ax.text(x + w / 2, y + h - 4.6, body, ha="center", va="top", fontsize=fsize, color=INK, linespacing=lspace)

    def arrow(x1, y1, x2, y2, col=INK, ls="-"):
        ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", color=col, lw=1.25, linestyle=ls))

    J = "\n".join
    y0, hh = 21.0, 22.0
    box(0.0, y0, 14.8, hh, "1. Coarse Input", J(["Image + coarse box B", "per defect region", "(human or YOLO det.)", "", "NPI cold start"]))
    box(17.8, y0, 18.2, hh, "2. Frozen Backbone", J(["SAM 2.1-S/L, SAM 1", "or HQ-SAM ViT-B", "Box → mask M, ℓ, conf", "No weight fine-tuning", "Leaks / misses persist"]))
    box(39.0, y0, 28.5, hh, "3. Quality Estimation", J([
        "Tier 0: free Stab(M) logit stability",
        "Tier 1-L (7 feat): discrete raster geom",
        "  + conf + Stab(M) [T1-L-noArea: 6]",
        "Baselines: Platt, MetaSeg, T1-F",
        "Tier 2-L (+4 passes) | Tier 3-L (+2nd)",
    ]), edge=C[0], fill="#eef4fc", lw=1.6, fsize=6.6, lspace=1.35)
    box(70.5, y0, 17.8, hh, "4. Calibrated Routing", J(["P(IoU < 0.5) & Joint Eq.(4)", "Budget-matched 2-Stage", "Top b% → human QC", "Rest 1 − b% → accept", "Saves −43% QC load"]), edge=C[0], fill="#eef4fc", lw=1.6)
    d_b0_wf = SETB["paired_tests_hq_10seed"]["hq_t1l_b30_vs_hq_nonempty_b0"]["map50_diff"] if SETB else 0.110
    box(91.2, y0, 15.8, hh, "5. Downstream", J(["Verified human GT +", "accepted pseudo-masks", "→ train edge AOI", "(YOLO11n-seg)", f"+{d_b0_wf:.3f} mAP50 lift"]))

    for x1, x2 in [(15.1, 17.5), (36.3, 38.7), (67.8, 70.2), (88.6, 90.9)]:
        arrow(x1, y0 + hh / 2, x2, y0 + hh / 2)

    # Embed real defect thumbnails below Stages 1 & 2 if available
    tdir = OUT / "_thumbs"
    thumbs = [
        (tdir / "thumb_input_box.png", 6.2, 8.2, 0.20),
        (tdir / "thumb_sam_leak.png", 18.1, 8.2, 0.20),
        (tdir / "thumb_hq_good.png", 30.0, 8.2, 0.20),
    ]
    thumbs_ok = all(p.is_file() for p, _, _, _ in thumbs)
    if thumbs_ok:
        ax.add_patch(FancyBboxPatch((0.0, -0.8), 36.2, 18.8, boxstyle="round,pad=0.35,rounding_size=1.0", fc="#fafafa", ec="#cccccc", lw=1.1))
        ax.text(18.1, 17.3, "Real Defect Pipeline Visual (MVTec +50% Box Example)", ha="center", va="top", fontsize=7.6, weight="bold", color=INK)
        for p, tx, ty, zm in thumbs:
            arr = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
            ab = AnnotationBbox(OffsetImage(arr, zoom=zm), (tx, ty), frameon=False)
            ax.add_artist(ab)
    else:
        box(0.0, 0.0, 36.0, 16.5, "Audited Baselines", J([
            "SalRepair-ZS, interactive clicks (1–3),",
            "MetaSeg dispersion, Platt calibration,",
            "and unattended 50% pseudo-label filters",
        ]), edge="#bdbdbd", fill="#fafafa", fsize=6.8)

    box(39.0, -0.8, 68.0, 18.8, "Four-Benchmark Validation & Statistical Audit Scope", J([
        "Complete test sets: MVTec AD (15 cat.), VisA (12 cat.), Magnetic Tile (5 types) = 2,846 imgs (14,948 pairs)",
        "External hold-out: KolektorSDD2 (356 imgs, 1,536 pairs) | Real factory OK stress test: 1,419 defect-free imgs",
        "Controlled ablations: SAM 2.1-S (46M), SAM 2.1-L (224M), Vanilla SAM 1 ViT-B, HQ-SAM ViT-B",
        "Metrics: LOCO, Cross-Dataset/Cross-Backbone transfer, Platt ECE/Brier, 4-classifier & scale-shift tests",
        "Downstream HITL: 10-seed HQ-SAM + 5-seed SAM 2.1-S YOLO11n-seg with multi-draw Random & Native conf arms",
    ]), edge="#bdbdbd", fill="#fafafa", fsize=6.5, lspace=1.35)
    arrow(27.0, 18.4, 27.0, 20.7, col="#888888", ls="--")
    arrow(53.0, 18.4, 53.0, 20.7, col="#888888", ls="--")
    save(fig, "fig_v12_workflow")


# ------------------------------------------------------------------ 2. Fig. 2 CLEAN 5-curve segmentation + SAM 1 ViT-B
def _plot_seg_core(series_spec, out_name, ylim=(0.05, 0.90), ncol=3):
    fig, axes = plt.subplots(1, 4, figsize=(11.6, 3.45), sharey=True)
    for ax, (s, title) in zip(axes, SUITES):
        for idx, (src_type, key, lab, col, mk, ls) in enumerate(series_spec):
            ys, lo, hi = [], [], []
            for c, _ in CONDS:
                if src_type == "main":
                    m = R["segmentation"][f"{s}/{c}"]["methods"][key]
                elif src_type == "sam2l":
                    m = SAM2L["suites"][s]["conditions"][c][key]
                elif src_type == "sam1":
                    m = R["sam1_control"]["suites"][s]["conditions"][c][key]
                val = m.get("macro_mean_iou", m.get("region_mean_iou"))
                ci = m.get("ci", m.get("ci_image_boot"))
                ys.append(val)
                lo.append(val - ci[0])
                hi.append(ci[1] - val)
            xoff = (idx - (len(series_spec) - 1) / 2.0) * 0.032
            ax.errorbar([0 + xoff, 1 + xoff, 2 + xoff], ys[:3], yerr=[lo[:3], hi[:3]],
                        color=col, ls=ls, marker=mk, ms=5.6, elinewidth=0.95, capsize=2.2,
                        label=lab if s == "MVTec_AD" else None, mec="white", mew=0.6)
            ax.errorbar([3.4 + xoff], [ys[3]], yerr=[[lo[3]], [hi[3]]],
                        color=col, marker=mk, ms=5.6, ls="none", elinewidth=0.95, capsize=2.2, mec="white", mew=0.6)
        ax.set_xticks([0, 1, 2, 3.4], [lbl for _, lbl in CONDS])
        ax.axvline(2.7, color=GRID, lw=1.0)
        ax.set_title(title, color=INK, fontsize=10)
        ax.set_ylim(*ylim)
    axes[0].set_ylabel("Mean region IoU vs human GT")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=ncol, bbox_to_anchor=(0.5, -0.17), fontsize=8.2)
    save(fig, out_name)


def fig_segmentation():
    core = [
        ("main", "sam_box", "SAM 2.1-S box (46M)", C[0], "o", "-"),
        ("sam2l", "samL_box", "SAM 2.1-L box (224M)", C[7], "*", "-."),
        ("sam1", "sam1_box", "Vanilla SAM 1 ViT-B box", C[6], "^", "--"),
        ("main", "hq_box", "HQ-SAM ViT-B box", C[1], "o", "-"),
        ("main", "hq_oracle3", "HQ-SAM + 3 clicks", C[2], "D", ":"),
    ]
    _plot_seg_core(core, "fig_v12_segmentation", ylim=(0.10, 0.90), ncol=3)

    supp = [
        ("main", "sam_box", "SAM 2.1-S box", C[0], "o", "-"),
        ("main", "sam_centre_click", "SAM 2.1-S + centre", C[0], "s", "--"),
        ("main", "hq_box", "HQ-SAM box", C[1], "o", "-"),
        ("main", "hq_centre_click", "HQ-SAM + centre", C[1], "s", "--"),
        ("main", "lite", "SalRepair-ZS", C[2], "^", "-"),
        ("main", "sam_oracle3", "SAM 2.1-S + 3 clicks", C[5], "P", ":"),
        ("sam2l", "samL_oracle3", "SAM 2.1-L + 3 clicks", C[7], "*", ":"),
    ]
    _plot_seg_core(supp, "fig_v12_supp_seg_full", ylim=(0.10, 0.90), ncol=4)


# ------------------------------------------------------------------ 3. Fig. 4 escape curves
def fig_escape():
    cs = R["cost_v10"]["pooled"]
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.6), sharey=True)
    for ax, (t, title) in zip(axes, [("sam", "SAM 2.1-S box masks"), ("hq", "HQ-SAM box masks")]):
        sw = cs[t]
        g = [100 * x for x in sw["grid"]]
        E = sw["escape_curves"]
        for key, lab, col, ls in [
            ("T1L_gbdt", "Tier 1-L (7 feat.)", C[0], "-"),
            ("T2L_gbdt", "Tier 2-L (+aux)", C[2], "--"),
            ("stability", "Stability score (free)", C[1], "-."),
            ("agree_tta", "SAM-U (box jitter)", C[6], (0, (3, 1, 1, 1))),
            ("conf", "Native predicted IoU", C[4], ":"),
            ("random", "Random routing", INK2, "-"),
        ]:
            ax.plot(g[:-1], [100 * v for v in E[key][:-1]], color=col, ls=ls, lw=2.0 if key != "random" else 1.2, label=lab)
        ax.set_title(title, color=INK, fontsize=10)
        ax.set_xlabel("Review budget b (% of masks sent to QC)")
        ax.set_xlim(0, 90)
        if t == "hq":
            err10 = 100.0 * R["high_budget_diag"]["hq"]["conf"]["lowest_10pct"]["erroneous"]
            err10_st = 100.0 * R["high_budget_diag"]["hq"]["stability"]["lowest_10pct"]["erroneous"]
            ax.annotate(f"Overconfident tail (b > 75%)\nnative: {err10:.1f}%, stab.: {err10_st:.1f}% err.",
                        xy=(85, 100 * E["conf"][85]), xytext=(42, 41.5),
                        arrowprops=dict(arrowstyle="->", color=C[4], lw=1.0), fontsize=7.4, color=INK)
    axes[0].set_ylabel("Escape rate among accepted masks (%)")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.19), fontsize=8.3)
    save(fig, "fig_v12_escape")


# ------------------------------------------------------------------ 4. Fig. 5 3-panel ablation (HQ + MetaSeg/noArea, SAM + noArea, KSDD2 perm)
def fig_ablation():
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.0, 3.7), gridspec_kw={"width_ratios": [1.1, 1.0, 1.0]})
    datasets = [("MVTec_AD", "MVTec\nLOCO"), ("VisA", "VisA\nLOCO"), ("Magnetic_Tile", "MT\nLOCO"), ("KSDD2", "KSDD2\nTrans.")]
    x = np.arange(len(datasets))

    # (a) HQ-SAM incl. T1-L (7), T1-L-noArea (6), MetaSeg (7), T1-F (13), Native (2)
    w = 0.15
    hq_bars = [
        ("T1L", "T1-L (7 feat.)", C[0]),
        ("noArea", "T1-L-noArea (6)", C[2]),
        ("MetaSeg", "MetaSeg (7 logits)", C[6]),
        ("T1F", "T1-F (13, with app.)", C[4]),
        ("Native", "Native (2)", C[1]),
    ]
    for idx, (bk, lab, col) in enumerate(hq_bars):
        vals = []
        for ds, _ in datasets:
            if bk == "T1L":
                v = R["ablation"][f"hq/{ds}"]["T1L_without_appearance"]["auroc"]
            elif bk == "noArea":
                v = R["t1l_noArea"]["loco"][f"hq/{ds}"]["T1L_noArea_gbdt"]["auroc"] if ds != "KSDD2" else R["t1l_noArea"]["transfer"]["hq/MVTec_AD+VisA+Magnetic_Tile->KSDD2"]["T1L_noArea_gbdt"]["auroc"]
            elif bk == "MetaSeg":
                v = R["metaseg_comparison"]["hq"][ds]["MetaSeg_gbdt"]["auroc"]
            elif bk == "T1F":
                v = R["ablation"][f"hq/{ds}"]["T1F"]["auroc"]
            else:
                v = R["ablation"][f"hq/{ds}"]["only_native"]["auroc"]
            vals.append(v)
        ax1.bar(x + (idx - 2) * w, vals, width=w, color=col, label=lab)
    ax1.set_xticks(x, [lbl for _, lbl in datasets], fontsize=7.8)
    ax1.set_ylim(0.55, 1.03)
    ax1.set_ylabel("AUROC (HQ-SAM)")
    ax1.set_title("(a) HQ-SAM vs MetaSeg & T1-L-noArea", color=INK, fontsize=9.4)
    ax1.legend(loc="upper center", ncol=2, fontsize=6.6, columnspacing=0.8)

    # (b) SAM 2.1-S ablation
    sam_bars = [
        ("T1L", "T1-L (7 feat.)", C[0]),
        ("noArea", "T1-L-noArea (6)", C[2]),
        ("T1F", "T1-F (13, with app.)", C[4]),
        ("only_geometry", "Geometry (5)", C[3]),
        ("only_native", "Native (2)", C[1]),
    ]
    for idx, (bk, lab, col) in enumerate(sam_bars):
        vals = []
        for ds, _ in datasets:
            if bk == "T1L":
                v = R["ablation"][f"sam/{ds}"]["T1L_without_appearance"]["auroc"]
            elif bk == "noArea":
                v = R["t1l_noArea"]["loco"][f"sam/{ds}"]["T1L_noArea_gbdt"]["auroc"] if ds != "KSDD2" else R["t1l_noArea"]["transfer"]["sam/MVTec_AD+VisA+Magnetic_Tile->KSDD2"]["T1L_noArea_gbdt"]["auroc"]
            else:
                v = R["ablation"][f"sam/{ds}"][bk]["auroc"]
            vals.append(v)
        ax2.bar(x + (idx - 2) * w, vals, width=w, color=col, label=lab)
    ax2.set_xticks(x, [lbl for _, lbl in datasets], fontsize=7.8)
    ax2.set_ylim(0.55, 1.03)
    ax2.set_ylabel("AUROC (SAM 2.1-S)")
    ax2.set_title("(b) SAM 2.1-S scale-shift & app. ablation", color=INK, fontsize=9.4)
    ax2.legend(loc="upper center", ncol=2, fontsize=6.6, columnspacing=0.8)

    # (c) KSDD2 Permutation importance
    feats = ["inside_frac", "fill_box", "stability", "area_img_frac", "conf", "solidity", "n_cc"]
    flabels = ["inside_frac", "fill_box", "stability", "area_img_frac", "conf", "solidity", "n_cc"]
    y = np.arange(len(feats))
    hb = 0.36
    pi_sam = [R["perm_importance"]["sam/KSDD2"]["gbdt"][f]["mean"] for f in feats]
    pi_hq = [R["perm_importance"]["hq/KSDD2"]["gbdt"][f]["mean"] for f in feats]
    ax3.barh(y - hb / 2, pi_sam, height=hb, color=C[0], label="SAM 2.1-S (KSDD2)")
    ax3.barh(y + hb / 2, pi_hq, height=hb, color=C[1], label="HQ-SAM (KSDD2)")
    ax3.axvline(0.0, color=INK2, lw=0.9)
    ax3.set_yticks(y, flabels, fontsize=7.8)
    ax3.invert_yaxis()
    ax3.set_xlabel("Permutation AUROC drop")
    ax3.set_title("(c) KSDD2 feature importance & area shift", color=INK, fontsize=9.4)
    ax3.legend(loc="lower right", fontsize=7.3)
    fig.tight_layout()
    save(fig, "fig_v12_ablation")


# ------------------------------------------------------------------ 5. Fig. 6 calibration (w/ Platt-calibrated Stability!)
def fig_calibration():
    pc = R["prob_calibration_v12"]
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.9), sharey=True)
    panels = [
        ("pooled_main", "(a) Pooled LOCO (14,948 pairs: MVTec + VisA + MT)"),
        ("KSDD2", "(b) Untouched KSDD2 hold-out (1,536 pairs)"),
    ]
    specs = [
        ("hq", "T1L_ens", "HQ-SAM T1-L Ens.", C[0], "-", "o", 2.2),
        ("hq", "T1L_gbdt", "HQ-SAM T1-L GBDT", C[2], "--", "s", 1.8),
        ("sam", "T1L_gbdt", "SAM 2.1-S T1-L GBDT", C[6], "-.", "^", 1.8),
        ("hq", "stab_platt", "HQ-SAM Platt Stability (1-feat.)", C[5], "-", "P", 1.9),
        ("hq", "stab_risk", "HQ-SAM Raw Stab. (1 − Stab)", C[3], ":", "D", 1.6),
        ("hq", "native_risk", "HQ-SAM Raw Native (1 − conf)", C[1], "-", "v", 1.8),
        ("sam", "native_risk", "SAM 2.1-S Raw Native (1 − conf)", C[4], "--", "X", 1.7),
    ]
    for ax, (ds, title) in zip(axes, panels):
        ax.plot([0, 1], [0, 1], color=INK2, ls="--", lw=1.1, label="Perfect calibration" if ds == "pooled_main" else None)
        for t, mk_key, base_lab, col, ls, mk, lw in specs:
            rec = pc[f"{t}/{ds}"]["models"][mk_key]
            rel = rec["reliability"]
            xs = [mp for mp, fp, cnt in zip(rel["mean_pred"], rel["frac_pos"], rel["count"]) if mp is not None and cnt >= 5]
            ys = [fp for mp, fp, cnt in zip(rel["mean_pred"], rel["frac_pos"], rel["count"]) if mp is not None and cnt >= 5]
            lab = f"{base_lab} (ECE {rec['ece']:.3f}, Brier {rec['brier']:.3f})" if ds == "pooled_main" else None
            ax.plot(xs, ys, color=col, ls=ls, marker=mk, ms=5.0, lw=lw, label=lab, mec="white", mew=0.6)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Predicted error risk P(IoU < 0.5)")
        ax.set_title(title, color=INK, fontsize=9.6)
        if ds == "KSDD2":
            hq_t = pc["hq/KSDD2"]["models"]["T1L_gbdt"]
            hq_sp = pc["hq/KSDD2"]["models"]["stab_platt"]
            sm_t = pc["sam/KSDD2"]["models"]["T1L_gbdt"]
            sm_sp = pc["sam/KSDD2"]["models"]["stab_platt"]
            txt = (
                f"HQ KSDD2 ECE / Brier:\n"
                f"  T1-L: {hq_t['ece']:.3f} / {hq_t['brier']:.3f} vs Platt Stab {hq_sp['ece']:.3f} / {hq_sp['brier']:.3f}\n"
                f"SAM KSDD2 (prevalence shift):\n"
                f"  T1-L: {sm_t['ece']:.3f} / {sm_t['brier']:.3f} vs Platt Stab {sm_sp['ece']:.3f} / {sm_sp['brier']:.3f}"
            )
            ax.text(0.98, 0.03, txt, transform=ax.transAxes, ha="right", va="bottom", fontsize=6.4, color=INK,
                    bbox=dict(facecolor="white", edgecolor="#cccccc", boxstyle="round,pad=0.3", alpha=0.95))
    axes[0].set_ylabel("Observed empirical error rate (IoU < 0.5)")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.27), fontsize=7.5)
    save(fig, "fig_v12_calibration")


# ------------------------------------------------------------------ 6. Fig. 7 cost curves (w/ Click-rev Stability!)
def fig_cost():
    cm = R["cost_v10"]["pooled"]
    Rr = cm["hq"]["regions_per_image"]
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.6), sharey=True)
    for ax, tpoly in zip(axes, [15.0, 30.0, 79.2]):
        tedit = 10.0
        for t, col, lab in [("hq", C[1], "HQ-SAM"), ("sam", C[0], "SAM 2.1-S")]:
            sw = cm[t]
            g = sw["grid"]
            e0 = sw["e0"]
            for key, ls, sfx in [
                ("T1L_gbdt", "-", "box + T1-L redraw"),
                ("stability", "-.", "box + Stability redraw"),
                ("random", ":", "box + Random redraw"),
            ]:
                eps = sw["escape_curves"][key]
                E = [(1 - b) * e for b, e in zip(g, eps)]
                T = [Rr * (7.0 + b * tedit + (e0 - Ev) * tpoly) for b, Ev in zip(g, E)]
                ax.plot(T, [100 * v for v in E], color=col, ls=ls, lw=2.0 if ls == "-" else 1.25,
                        label=f"{lab}: {sfx}" if tpoly == 15.0 else None)
            ic_t1l = sw["interactive_cases"][f"tpoly={tpoly}/tedit={tedit}"]["T1L_gbdt"]["curve"]
            ax.plot([pt[1] for pt in ic_t1l], [100 * pt[2] for pt in ic_t1l],
                    color=col, ls="--", lw=1.7, label=f"{lab}: T1-L click-first" if tpoly == 15.0 else None)
            if t == "hq":
                ic_stb = sw["interactive_cases"][f"tpoly={tpoly}/tedit={tedit}"]["stability"]["curve"]
                ax.plot([pt[1] for pt in ic_stb], [100 * pt[2] for pt in ic_stb],
                        color=C[5], ls="-.", lw=1.3, label="HQ-SAM: Stability click-first" if tpoly == 15.0 else None)
            case = sw["redraw_cases"][f"tpoly={tpoly}/tedit={tedit}"]
            xs = [case[f"box+{k}clicks_no_review"]["T_s"] for k in (1, 2, 3)]
            ys = [100 * case[f"box+{k}clicks_no_review"]["residual"] for k in (1, 2, 3)]
            ax.plot(xs, ys, color=col, marker="D", ms=5.0, ls="none", mec="white", mew=0.7,
                    label=f"{lab}: box + 1–3 clicks (no rev.)" if tpoly == 15.0 else None)
            ad = case["box+adaptive3clicks"]
            ax.plot([ad["T_s"]], [100 * ad["residual"]], color=col, marker="s", ms=5.8, ls="none", mec="black", mew=0.8,
                    label=f"{lab}: box + adaptive 3 clicks" if tpoly == 15.0 else None)
        xline = Rr * tpoly
        ax.axvline(xline, color=INK2, lw=1.0, ls="--")
        xmin, xmax = ax.get_xlim()
        ax.set_ylim(-2.5, 65.5)
        ax.text(
            xline - 0.015 * (xmax - xmin), 62.5, "manual polygons",
            color=INK2, fontsize=7.5, rotation=90, va="top", ha="right",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.88, pad=1.2), zorder=5,
        )
        ax.set_title(rf"$t_{{\mathrm{{poly}}}} = {tpoly:g}$ s, $t_{{\mathrm{{edit}}}} = {tedit:g}$ s", color=INK, fontsize=9.8)
        ax.set_xlabel("Modelled human time per image (s)")
    axes[0].set_ylabel("Residual erroneous masks (%)")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.28), fontsize=7.4)
    save(fig, "fig_v12_cost")


# ------------------------------------------------------------------ 7. Fig. 8 3-panel OK-stress & budget-matched b=30%
def fig_ok_stress():
    reg_order = ["ok_0pct", "ok_50pct", "ok_67pct", "ok_77pct"]
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.0, 3.85), gridspec_kw={"width_ratios": [1.0, 1.0, 1.05]})
    series = [
        ("joint_lr", "Joint Eq. (4) LR", C[5], "-", "D"),
        ("joint_gbdt", "Joint Eq. (4) GBDT", C[0], "-", "o"),
        ("det_conf", r"Detector conf. ($1 - p_{\mathrm{det}}$)", C[4], "--", "v"),
        ("T1L_gbdt", "T1-L GBDT (mask only)", C[1], "-.", "s"),
        ("stability", "Logit stability (free)", C[3], ":", "^"),
        ("conf", "Native predicted IoU (conf)", INK2, "-", "X"),
    ]
    for ax, (bb, title) in zip((ax1, ax2), [("hq", "(a) HQ-SAM AUROC vs. OK share"), ("sam", "(b) SAM 2.1-S AUROC vs. OK share")]):
        d_bb = OKS["backbones"][bb]
        xs = np.arange(len(reg_order))
        xlabels = [f"{100*d_bb[rn]['ok_img_share']:.1f}%\n({100*d_bb[rn]['overall_fp_box_rate']:.1f}% FP)" for rn in reg_order]
        for key, lab, col, ls, mk in series:
            ys = [d_bb[rn]["bad_mask_detection"][key]["auroc"] for rn in reg_order]
            ax.plot(xs, ys, color=col, ls=ls, marker=mk, ms=5.5, lw=1.9, label=lab if bb == "hq" else None, mec="white", mew=0.6)
        ax.set_xticks(xs, xlabels, fontsize=7.4)
        ax.set_ylim(0.50, 0.87)
        ax.set_xlabel("OK image share (pool FP rate)")
        ax.set_title(title, color=INK, fontsize=9.4)
        if bb == "sam":
            nc77 = d_bb["ok_77pct"]["bad_mask_detection"]["conf"]["auroc"]
            jg77 = d_bb["ok_77pct"]["bad_mask_detection"]["joint_gbdt"]["auroc"]
            ax.annotate(f"SAM Native conf\n({nc77:.3f} vs Joint {jg77:.3f})", xy=(3, nc77), xytext=(1.1, 0.77),
                        arrowprops=dict(arrowstyle="->", color=INK2, lw=1.0), fontsize=7.1, color=INK,
                        bbox=dict(facecolor="#f8f9fb", edgecolor="#cccccc", boxstyle="round,pad=0.22"))
    ax1.set_ylabel("Matched-GT-region bad-mask AUROC")

    # Panel (c): Fixed b=30% Budget Trade-off on HQ-SAM 77.4% OK
    b30 = OKS["backbones"]["hq"]["ok_77pct"]["budget30_comparison"]
    routers = [
        ("T1L_gbdt", "T1-L\n(mask)"),
        ("joint_gbdt", "Joint\nEq. (4)"),
        ("two_stage_b15_b15", "2-Stage\n(15%+15%)"),
        ("two_stage_b20_b10", "2-Stage\n(20%+10%)"),
        ("det_conf", "Detector\nconf. only"),
    ]
    rx = np.arange(len(routers))
    rw = 0.36
    precs = [100 * b30[k]["bad_precision"] for k, _ in routers]
    def_recs = [100 * b30[k]["true_defect_err_recall"] for k, _ in routers]
    bars_p = ax3.bar(rx - rw / 2, precs, width=rw, color=C[0], label="Overall erroneous precision@30%")
    bars_r = ax3.bar(rx + rw / 2, def_recs, width=rw, color=C[2], label="True-defect error recall@30%")
    for bars in (bars_p, bars_r):
        for bar in bars:
            v = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width() / 2, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=INK)
    ax3.set_xticks(rx, [lbl for _, lbl in routers], fontsize=7.2)
    ax3.set_ylim(0, 118)
    ax3.set_ylabel("Share at fixed b = 30% (%)")
    ax3.set_title("(c) b=30% routing trade-off (HQ, 77.4% OK)", color=INK, fontsize=9.4)
    ax3.legend(loc="upper right", fontsize=6.6, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")

    h, lab = ax1.get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, bbox_to_anchor=(0.35, -0.22), fontsize=7.8)
    fig.tight_layout()
    save(fig, "fig_v12_ok_stress")


# ------------------------------------------------------------------ 8. Fig. 9 dual-backbone HITL downstream (V12 multi-draw & sam_conf)
def fig_hitl_downstream():
    if SETB is None:
        return
    a10 = SETB["arms_hq_10seed"]
    a5 = SETB["arms_hq_5seed"]
    asam = SETB["arms_sam_5seed"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.1), gridspec_kw={"width_ratios": [1.15, 1.2]})

    # Panel (a): Dual-backbone 30% HITL comparison (10-seed HQ-SAM + 5-seed SAM 2.1-S, incl. multi-draw Rand & SAM Native conf!)
    cats = [
        ("Unrev.\n(b=0%)", "hq_nonempty_b0", "sam_nonempty_b0"),
        ("Rand.\nMulti30", "hq_rand_multi_b30", "sam_rand_multi_b30"),
        ("Native\nconf 30%", None, "sam_conf_b30"),
        ("Stab.\n30%", "hq_stab_b30", "sam_stab_b30"),
        ("Det. conf\n30%", "hq_detconf_b30", "sam_detconf_b30"),
        ("Joint\n30%", "hq_joint_b30", "sam_joint_b30"),
        ("T1-L\n30%", "hq_t1l_b30", "sam_t1l_b30"),
        ("Det.\n100%GT", "hq_detected_100gt", "sam_detected_100gt"),
    ]
    xs = np.arange(len(cats))
    w = 0.36
    for i, (_, hk, sk) in enumerate(cats):
        if hk is not None and sk is not None:
            ax1.bar(i - w / 2, a10[hk]["seg_map50"]["mean"], yerr=a10[hk]["seg_map50"]["sd"],
                    width=w, color=C[1], capsize=2.2, label="HQ-SAM (10 seeds)" if i == 0 else None)
            ax1.bar(i + w / 2, asam[sk]["seg_map50"]["mean"], yerr=asam[sk]["seg_map50"]["sd"],
                    width=w, color=C[0], capsize=2.2, label="SAM 2.1-S (5 seeds)" if i == 0 else None)
        elif sk is not None:
            ax1.bar(i, asam[sk]["seg_map50"]["mean"], yerr=asam[sk]["seg_map50"]["sd"],
                    width=w * 1.15, color=C[0], capsize=2.2, hatch="//", edgecolor="white")
    ax1.axhline(a5["ref_seed_only"]["seg_map50"]["mean"], color=INK2, ls=":", lw=1.2, label=f"Seed GT only ({a5['ref_seed_only']['seg_map50']['mean']:.3f})")
    ax1.axhline(a5["ref_all_pool_gt"]["seg_map50"]["mean"], color=C[6], ls="-.", lw=1.2, label=f"All pool GT ({a5['ref_all_pool_gt']['seg_map50']['mean']:.3f})")
    ax1.set_xticks(xs, [c[0] for c in cats], fontsize=7.0)
    ax1.set_ylim(0.18, 0.74)
    ax1.set_ylabel("Downstream YOLO11n-seg Mask mAP50")
    ax1.set_title("(a) Dual-backbone 30% HITL routing (± SD; multi-draw Rand.)", color=INK, fontsize=9.4)
    ax1.legend(loc="upper left", ncol=2, fontsize=6.5, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")

    # Panel (b): Strictly 5-seed HQ-SAM progression (explicitly showing 5-seed b=0% = 0.369 baseline!)
    b0_5s = a5["hq_nonempty_b0"]["seg_map50"]["mean"]
    comp_items = [
        ("Seed\nonly", a5["ref_seed_only"]["seg_map50"]["mean"], a5["ref_seed_only"]["seg_map50"]["sd"], INK2),
        ("HQ b=0%\n(5-seed)", b0_5s, a5["hq_nonempty_b0"]["seg_map50"]["sd"], C[1]),
        ("T1-L\nflt50", a5["hq_t1l_filter50"]["seg_map50"]["mean"], a5["hq_t1l_filter50"]["seg_map50"]["sd"], "#6ba8ec"),
        ("Joint\nflt50", a5["hq_joint_filter50"]["seg_map50"]["mean"], a5["hq_joint_filter50"]["seg_map50"]["sd"], C[6]),
        ("Stab.\nflt50", a5["hq_stab_filter50"]["seg_map50"]["mean"], a5["hq_stab_filter50"]["seg_map50"]["sd"], C[3]),
        ("YOLO\nself", a5["ref_yolo_self"]["seg_map50"]["mean"], a5["ref_yolo_self"]["seg_map50"]["sd"], "#17a589"),
        ("Rand\n20%", a5["hq_rand_b20"]["seg_map50"]["mean"], a5["hq_rand_b20"]["seg_map50"]["sd"], "#999999"),
        ("T1-L\n20%", a5["hq_t1l_b20"]["seg_map50"]["mean"], a5["hq_t1l_b20"]["seg_map50"]["sd"], "#4fa0f0"),
        ("RandM\n30%", a5["hq_rand_multi_b30"]["seg_map50"]["mean"], a5["hq_rand_multi_b30"]["seg_map50"]["sd"], "#666666"),
        ("Joint\n30%", a5["hq_joint_b30"]["seg_map50"]["mean"], a5["hq_joint_b30"]["seg_map50"]["sd"], C[5]),
        ("T1-L\n30%", a5["hq_t1l_b30"]["seg_map50"]["mean"], a5["hq_t1l_b30"]["seg_map50"]["sd"], C[0]),
        ("Det.\n100%GT", a5["hq_detected_100gt"]["seg_map50"]["mean"], a5["hq_detected_100gt"]["seg_map50"]["sd"], C[2]),
    ]
    xs2 = np.arange(len(comp_items))
    ax2.bar(xs2, [z[1] for z in comp_items], yerr=[z[2] for z in comp_items], color=[z[3] for z in comp_items], capsize=2.2, width=0.64)
    ax2.axhline(b0_5s, color=C[1], ls="--", lw=1.0, alpha=0.8)
    ax2.set_xticks(xs2, [z[0] for z in comp_items], fontsize=6.4)
    ax2.set_ylim(0.0, 0.62)
    ax2.set_ylabel("Downstream YOLO11n-seg Mask mAP50 (Seeds 0–4)")
    ax2.set_title(f"(b) 5-seed HQ-SAM progression & filter negative result (5-seed b=0%: {b0_5s:.3f})", color=INK, fontsize=9.2)
    fig.tight_layout()
    save(fig, "fig_v12_hitl_downstream")


fig_graphical_abstract()
fig_workflow()
fig_segmentation()
fig_escape()
fig_ablation()
fig_calibration()
fig_cost()
fig_ok_stress()
fig_hitl_downstream()
print("Saved V12 figures ->", OUT)
