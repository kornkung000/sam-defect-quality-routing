"""PaperV12 4x5 qualitative figure across MVTec AD, Industrial VisA (no food), Magnetic Tile, and KSDD2.

Columns: [Input + prompt box | Human GT | SAM 2.1-S | SAM 1 ViT-B (vanilla ablation) | HQ-SAM ViT-B]
Reads predictions from results_v12/analysis/ and results_v12/sam1_metaseg/, re-renders
masks from frozen backbones (including vanilla SAM 1 ViT-B without hf_token), verifies
IoU match (<1e-3), and writes fig_v12_qualitative.{png,pdf} + qualitative_selection_v12.json.

Usage:
  .venv/Scripts/python.exe scripts/make_qualitative_v12.py results_v12/analysis results_v12/figures
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import stage1_benchmark_v6 as s1  # noqa: E402
import v7_quality_tiers as vt  # noqa: E402
from label_ai import LabelAI  # noqa: E402
from v12_sam1_and_metaseg import hq_and_sam1_one  # noqa: E402

A_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results_v12" / "analysis"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "results_v12" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

TEAL, BLUE, PURPLE, ORANGE, GOLD, INK = "#00b894", "#257de0", "#6a4ce2", "#f47230", "#f2a600", "#191919"
INDUSTRIAL_VISA_CATS = ["pcb1", "pcb2", "pcb3", "pcb4", "capsules", "candle"]


def pick_cases():
    loco = pd.read_csv(A_DIR / "loco_predictions_v12.csv")
    ks_s = pd.read_csv(A_DIR / "ksdd2_predictions_sam_v12.csv")
    ks_h = pd.read_csv(A_DIR / "ksdd2_predictions_hq_v12.csv")
    s1_m = pd.read_csv(ROOT / "results_v12" / "sam1_metaseg" / "sam1_metaseg_main.csv")
    s1_k = pd.read_csv(ROOT / "results_v12" / "sam1_metaseg" / "sam1_metaseg_ksdd2.csv")

    sam_l = loco[loco.target == "sam"].copy()
    hq_l = loco[loco.target == "hq"].copy()
    m = sam_l.merge(hq_l, on=["id", "suite", "category", "condition", "region", "gt_area_frac"], suffixes=("_sam", "_hq"))
    m = m.merge(
        s1_m[["id", "condition", "region", "sam1_iou_full", "sam1_stability"]],
        on=["id", "condition", "region"],
        validate="one_to_one",
    )

    rcount = m.groupby(["id", "condition"])["region"].transform("count")
    m1 = m[rcount == 1].copy()

    picks = []

    # (a) MVTec AD +50% loose box: SAM 2.1-S leaks badly, HQ-SAM stays tight (+shows SAM 1 ViT-B intermediate)
    c_a = m1[
        (m1.suite == "MVTec_AD")
        & (m1.condition == "pad50")
        & (m1.iou_full_sam < 0.30)
        & (m1.iou_full_hq >= 0.70)
        & (m1.T1L_gbdt_sam >= 0.70)
        & (m1.T1L_gbdt_hq <= 0.45)
    ]
    c_a = c_a.assign(score=(c_a.iou_full_hq - c_a.iou_full_sam) + (c_a.iou_full_hq - c_a.sam1_iou_full).clip(lower=0.0)).sort_values("score", ascending=False)
    picks.append(("a", "(a) Textured tile glue strip (+50% box)", c_a.iloc[0].to_dict()))

    # (b) Industrial VisA ONLY (exclude food classes!): inside-box failure caught by T1-L
    c_b = m1[
        (m1.suite == "VisA")
        & (m1.category.isin(INDUSTRIAL_VISA_CATS))
        & (m1.condition.isin(["pad30", "pad50"]))
        & (m1.iou_full_hq < 0.35)
        & (m1.inside_frac_hq <= -0.90)
        & (m1.T1L_gbdt_hq >= 0.70)
    ]
    if len(c_b) == 0:
        c_b = m1[
            (m1.suite == "VisA")
            & (m1.category.isin(INDUSTRIAL_VISA_CATS))
            & (m1.condition.isin(["pad30", "pad50"]))
            & (m1.iou_full_hq < 0.40)
            & (m1.T1L_gbdt_hq >= 0.65)
        ]
    if len(c_b) == 0:
        raise RuntimeError("No industrial VisA candidate found matching inside-box failure criteria")
    # Prefer PCB defect if available, then capsules/candle
    c_b = c_b.assign(
        is_pcb=c_b.category.str.startswith("pcb").astype(float),
        score=(c_b.T1L_gbdt_hq - c_b.iou_full_hq) + 0.25 * c_b.category.str.startswith("pcb").astype(float),
    ).sort_values("score", ascending=False)
    picks.append(("b", "(b) Industrial VisA inside-box fail", c_b.iloc[0].to_dict()))

    # (c) Magnetic Tile tiny low-contrast defect (<0.5% area) highlighting ferrite regime
    c_c = m1[
        (m1.suite == "Magnetic_Tile")
        & (m1.gt_area_frac < 0.005)
        & (m1.condition.isin(["pad30", "jitter", "pad50"]))
        & ((m1.sam1_iou_full >= 0.65) | (m1.iou_full_hq >= 0.70))
        & (m1.iou_full_sam < 0.45)
        & (m1.T1L_gbdt_sam >= 0.65)
    ].copy()
    if len(c_c) == 0:
        raise RuntimeError("No Magnetic Tile candidate found matching criteria")
    c_c = c_c.assign(score=(c_c[["sam1_iou_full", "iou_full_hq"]].max(axis=1) - c_c.iou_full_sam)).sort_values("score", ascending=False)
    picks.append(("c", "(c) Achromatic ferrite defect", c_c.iloc[0].to_dict()))

    # (d) Held-out KSDD2 commutator: vanilla SAM 1 ViT-B succeeds where HQ-SAM / SAM 2.1-S degrades
    mk = ks_s.merge(ks_h, on=["id", "suite", "category", "condition", "region", "gt_area_frac"], suffixes=("_sam", "_hq"))
    mk = mk.merge(s1_k[["id", "condition", "region", "sam1_iou_full", "sam1_stability"]], on=["id", "condition", "region"], validate="one_to_one")
    rck = mk.groupby(["id", "condition"])["region"].transform("count")
    mk1 = mk[(rck == 1) & (mk.condition.isin(["jitter", "pad30", "pad50"]))]
    mk_s1win = mk1[(mk1.sam1_iou_full >= 0.70) & (mk1.iou_full_hq < 0.45) & (mk1.T1L_gbdt_hq >= 0.60)]
    if len(mk_s1win) > 0:
        mk_pick = mk_s1win.assign(score=mk_s1win.sam1_iou_full - mk_s1win.iou_full_hq).sort_values("score", ascending=False).iloc[0]
    else:
        mk_pick = mk1.assign(score=(mk1.sam1_iou_full - mk1.iou_full_hq).abs() + (mk1.iou_full_hq - mk1.iou_full_sam).abs()).sort_values("score", ascending=False).iloc[0]
    picks.append(("d", "(d) Held-out KSDD2 steel surface", mk_pick.to_dict()))

    return picks


def main():
    picks = pick_cases()
    main_samples, _ = s1.load_samples({"MVTec_AD", "VisA", "Magnetic_Tile"})
    ksdd2_samples = json.loads((ROOT / "results_v7" / "ksdd2_samples.json").read_text(encoding="utf-8"))
    smap = {s["id"]: s for s in (main_samples + ksdd2_samples)}

    ai = LabelAI(model_path=s1.SAM_CKPT, default_domain_mode="agnostic", color_distance="opencv8")
    sam = vt.patch_sam2(ai._ensure_predictor())
    hq = s1.load_hq_model()

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8})
    fig, axes = plt.subplots(4, 5, figsize=(11.8, 9.6))
    col_headers = [
        "Input + prompt box",
        "Human GT",
        "SAM 2.1-S box",
        "SAM 1 ViT-B (no HQ)",
        "HQ-SAM ViT-B",
    ]

    meta_out = []
    for r_idx, (rk, rtitle, info) in enumerate(picks):
        sid = info["id"]
        cond = info["condition"]
        smp = smap[sid]
        image = cv2.imread(smp["image_path"])
        gt = s1._read_mask(Path(smp["mask_path"]))
        if image.shape[:2] != gt.shape:
            gt = cv2.resize(gt, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
        h, w = gt.shape
        shape = (h, w)
        boxes, _ = s1.make_boxes(gt, cond, f"2026:{sid}:{cond}")
        box = boxes[int(info["region"])]

        with ai.lock:
            sam.reset_image()
            sam.set_image(image)
            m_sam, c_sam, s_sam = vt.sam2_one(sam, shape, box)
            hq.reset_image()
            hq.set_image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            (m_hq, c_hq, s_hq, _), (m_s1, c_s1, s_s1, _) = hq_and_sam1_one(hq, shape, box)

        # Region GT for single-region image (rcount == 1 verified above)
        iou_sam = vt.iou(m_sam, gt)
        iou_s1 = vt.iou(m_s1, gt)
        iou_hq = vt.iou(m_hq, gt)
        assert abs(iou_sam - info["iou_full_sam"]) < 1e-3, f"SAM IoU mismatch {sid}: {iou_sam} vs {info['iou_full_sam']}"
        assert abs(iou_s1 - info["sam1_iou_full"]) < 1e-3, f"SAM1 IoU mismatch {sid}: {iou_s1} vs {info['sam1_iou_full']}"
        assert abs(iou_hq - info["iou_full_hq"]) < 1e-3, f"HQ IoU mismatch {sid}: {iou_hq} vs {info['iou_full_hq']}"

        x1, y1, x2, y2 = box
        side = max(int(max(x2 - x1, y2 - y1) * 1.45) + 24, 96)
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        cx1 = max(0, min(w - side, cx - side // 2))
        cy1 = max(0, min(h - side, cy - side // 2))
        cx2 = min(w, cx1 + side)
        cy2 = min(h, cy1 + side)

        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)[cy1:cy2, cx1:cx2]
        crops = [None, gt[cy1:cy2, cx1:cx2], m_sam[cy1:cy2, cx1:cx2], m_s1[cy1:cy2, cx1:cx2], m_hq[cy1:cy2, cx1:cx2]]
        cols = [None, TEAL, BLUE, PURPLE, ORANGE]

        cond_lbl = {"pad10": "+10%", "pad30": "+30%", "pad50": "+50%", "jitter": "jitter"}[cond]
        cat_lbl = f"{info['category']}" if info["suite"] != "KSDD2" else "KSDD2"
        titles = [
            f"{rtitle}\n{cat_lbl} ({cond_lbl}, {info['gt_area_frac']*100:.2f}% area)",
            "GT mask",
            f"IoU={iou_sam:.2f} | Stab={s_sam:.2f}\nT1-L Risk={info['T1L_gbdt_sam']:.2f}",
            f"IoU={iou_s1:.2f} | Stab={s_s1:.2f}\nSAM1 ViT-B",
            f"IoU={iou_hq:.2f} | Stab={s_hq:.2f}\nT1-L Risk={info['T1L_gbdt_hq']:.2f}",
        ]
        for c_idx in range(5):
            ax = axes[r_idx, c_idx]
            ax.imshow(rgb, interpolation="lanczos" if rgb.shape[0] > 160 else "nearest")
            if c_idx > 0:
                mk = crops[c_idx] > 0
                over = np.zeros((*mk.shape, 4))
                over[mk] = matplotlib.colors.to_rgba(cols[c_idx], 0.45)
                ax.imshow(over)
                if mk.any():
                    ax.contour(mk.astype(float), levels=[0.5], colors=[cols[c_idx]], linewidths=1.1)
            ax.add_patch(Rectangle(
                (x1 - cx1, y1 - cy1), x2 - x1, y2 - y1,
                fill=False, ec=GOLD, lw=1.4 if c_idx == 0 else 0.9, ls="-" if c_idx == 0 else "--"
            ))
            ax.set_xlim(0, rgb.shape[1])
            ax.set_ylim(rgb.shape[0], 0)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(titles[c_idx], fontsize=7.0 if c_idx == 0 else 7.2, color=INK, pad=3.5)

        meta_out.append({
            "row": rk, "id": sid, "suite": info["suite"], "category": info["category"],
            "condition": cond, "gt_area_frac": float(info["gt_area_frac"]),
            "iou_sam": round(iou_sam, 4), "stab_sam": round(s_sam, 4), "risk_t1l_sam": round(float(info["T1L_gbdt_sam"]), 4),
            "iou_sam1": round(iou_s1, 4), "stab_sam1": round(s_s1, 4),
            "iou_hq": round(iou_hq, 4), "stab_hq": round(s_hq, 4), "risk_t1l_hq": round(float(info["T1L_gbdt_hq"]), 4),
        })

    for c_idx, hdr in enumerate(col_headers):
        fig.text(0.105 + c_idx * 0.197, 0.988, hdr, ha="center", va="top", fontsize=9.0, weight="bold", color=INK)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.942, bottom=0.01, wspace=0.05, hspace=0.30)
    fig.savefig(OUT / "fig_v12_qualitative.png", dpi=600, facecolor="white", bbox_inches="tight")
    fig.savefig(OUT / "fig_v12_qualitative.pdf", facecolor="white", bbox_inches="tight")
    plt.close(fig)

    # Save crisp real-defect thumbnail panels from Row (a) for Fig. 1 workflow diagram
    tdir = OUT / "_thumbs"
    tdir.mkdir(parents=True, exist_ok=True)
    ra = picks[0][2]
    sa = smap[ra["id"]]
    img_a = cv2.imread(sa["image_path"])
    gt_a = s1._read_mask(Path(sa["mask_path"]))
    if img_a.shape[:2] != gt_a.shape:
        gt_a = cv2.resize(gt_a, (img_a.shape[1], img_a.shape[0]), interpolation=cv2.INTER_NEAREST)
    ha, wa = gt_a.shape
    box_a = s1.make_boxes(gt_a, ra["condition"], f"2026:{ra['id']}:{ra['condition']}")[0][int(ra["region"])]
    with ai.lock:
        sam.reset_image()
        sam.set_image(img_a)
        m_sam_a, _, _ = vt.sam2_one(sam, (ha, wa), box_a)
        hq.reset_image()
        hq.set_image(cv2.cvtColor(img_a, cv2.COLOR_BGR2RGB))
        m_hq_a, _, _ = vt.hq_one(hq, (ha, wa), box_a)
    ax1, ay1, ax2, ay2 = box_a
    aside = max(int(max(ax2 - ax1, ay2 - ay1) * 1.45) + 24, 96)
    acx, acy = (ax1 + ax2) // 2, (ay1 + ay2) // 2
    cx1 = max(0, min(wa - aside, acx - aside // 2))
    cy1 = max(0, min(ha - aside, acy - aside // 2))
    rgb_a = cv2.cvtColor(img_a, cv2.COLOR_BGR2RGB)[cy1:cy1 + aside, cx1:cx1 + aside]

    def _save_thumb(fname, mask_crop, col_hex, label_txt):
        fig_t, ax_t = plt.subplots(figsize=(1.8, 1.8))
        ax_t.imshow(rgb_a)
        if mask_crop is not None:
            mk = mask_crop > 0
            ov = np.zeros((*mk.shape, 4))
            ov[mk] = matplotlib.colors.to_rgba(col_hex, 0.48)
            ax_t.imshow(ov)
            if mk.any():
                ax_t.contour(mk.astype(float), levels=[0.5], colors=[col_hex], linewidths=1.3)
        ax_t.add_patch(Rectangle((ax1 - cx1, ay1 - cy1), ax2 - ax1, ay2 - ay1, fill=False, ec=GOLD, lw=1.6))
        ax_t.set_xlim(0, rgb_a.shape[1])
        ax_t.set_ylim(rgb_a.shape[0], 0)
        ax_t.set_xticks([])
        ax_t.set_yticks([])
        ax_t.set_title(label_txt, fontsize=8.0, fontweight="bold", pad=2.5, color=INK)
        fig_t.savefig(tdir / fname, dpi=300, bbox_inches="tight", pad_inches=0.03, facecolor="white")
        plt.close(fig_t)

    _save_thumb("thumb_input_box.png", None, GOLD, "Input + Box")
    _save_thumb("thumb_sam_leak.png", m_sam_a[cy1:cy1 + aside, cx1:cx1 + aside], BLUE, f"SAM 2.1-S ({ra['iou_full_sam']:.2f})")
    _save_thumb("thumb_hq_good.png", m_hq_a[cy1:cy1 + aside, cx1:cx1 + aside], ORANGE, f"HQ-SAM ({ra['iou_full_hq']:.2f})")

    (OUT / "qualitative_selection_v12.json").write_text(json.dumps(meta_out, indent=2), encoding="utf-8")
    print("Saved V12 qualitative figure & metadata ->", OUT)
    for row in meta_out:
        print(" ", row)


if __name__ == "__main__":
    main()
