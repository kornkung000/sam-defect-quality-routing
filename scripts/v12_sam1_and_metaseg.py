"""PaperV12 Step 1: Controlled Vanilla SAM 1 ViT-B Ablation + MetaSeg Logit-Dispersion Features.

Reuses the exact 3,202 images (14,948 main + 1,536 KSDD2 = 16,484 region-condition pairs)
from results_v10/tiers/. For every image once encoded by ViT-B:
  1. Runs HQ-SAM ViT-B (hq_token_only=False) to obtain low-res logits + full mask + iou_full
     and verifies 0.0 / <1e-3 match against results_v10/tiers/.
  2. Runs exact vanilla Meta SAM 1 ViT-B (mask_decoder_hq weights WITHOUT hf_token in
     output_tokens and WITHOUT hf_mlp / hq_features fusion) on the identical image_embeddings
     to eliminate encoder-architecture / pretraining confounders when comparing SAM 1 vs HQ-SAM.
  3. Extracts 7 MetaSeg-style pixel probability dispersion features from both HQ-SAM and SAM 1
     256x256 low-res logits at zero extra encoding cost.

Resumable via append-only CSV + completed-image ledger.

Usage (repo root):
  .venv/Scripts/python.exe scripts/v12_sam1_and_metaseg.py --out results_v12/sam1_metaseg --resume
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from ultralytics.models.sam.amg import calculate_stability_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import stage1_benchmark_v6 as s1  # noqa: E402
import v7_quality_tiers as vt  # noqa: E402
from benchmark_v2_q1 import gt_regions  # noqa: E402
from lite_paper_v6 import lite_mode  # noqa: E402
from v10_recompute_solidity import discrete_raster_solidity  # noqa: E402


FIELDS = [
    "id", "suite", "category", "defect", "condition", "region",
    "gt_area_px", "gt_area_frac", "box_gt_coverage",
    "hq_iou_full", "hq_iou_box", "hq_conf", "hq_stability",
    "hq_ms_mean_ent", "hq_ms_bdry_ent", "hq_ms_inner_ent", "hq_ms_ent_ratio",
    "hq_ms_margin_mean", "hq_ms_prob_std", "hq_ms_frac_uncertain",
    "sam1_iou_full", "sam1_iou_box",
    "sam1_fill_box", "sam1_inside_frac", "sam1_area_img_frac", "sam1_n_cc", "sam1_solidity",
    "sam1_conf", "sam1_stability",
    "sam1_ms_mean_ent", "sam1_ms_bdry_ent", "sam1_ms_inner_ent", "sam1_ms_ent_ratio",
    "sam1_ms_margin_mean", "sam1_ms_prob_std", "sam1_ms_frac_uncertain",
]


def _metaseg_features(low_res: np.ndarray) -> dict[str, float]:
    """Compute MetaSeg-style pixel probability dispersion measures on 256x256 logits."""
    p = 1.0 / (1.0 + np.exp(-np.clip(low_res, -30.0, 30.0)))
    p_safe = np.clip(p, 1e-7, 1.0 - 1e-7)
    ent = -(p_safe * np.log2(p_safe) + (1.0 - p_safe) * np.log2(1.0 - p_safe))
    fg = p > 0.5
    support = p > 0.1
    if support.any():
        ps = p[support]
        frac_unc = float(np.mean((ps >= 0.25) & (ps <= 0.75)))
    else:
        frac_unc = 1.0

    if not fg.any():
        return {
            "ms_mean_ent": 1.0,
            "ms_bdry_ent": 1.0,
            "ms_inner_ent": 1.0,
            "ms_ent_ratio": 1.0,
            "ms_margin_mean": 0.0,
            "ms_prob_std": 0.0,
            "ms_frac_uncertain": frac_unc,
        }

    fg_u8 = fg.astype(np.uint8)
    inner = cv2.erode(fg_u8, np.ones((3, 3), np.uint8)) > 0
    bdry = fg & (~inner)
    mean_ent = float(ent[fg].mean())
    bdry_ent = float(ent[bdry].mean()) if bdry.any() else mean_ent
    inner_ent = float(ent[inner].mean()) if inner.any() else mean_ent
    ent_ratio = float(min(100.0, bdry_ent / max(inner_ent, 1e-2)))
    margin_mean = float(np.mean(np.abs(p[fg] - 0.5)))
    prob_std = float(np.std(p[fg]))
    return {
        "ms_mean_ent": round(mean_ent, 6),
        "ms_bdry_ent": round(bdry_ent, 6),
        "ms_inner_ent": round(inner_ent, 6),
        "ms_ent_ratio": round(ent_ratio, 6),
        "ms_margin_mean": round(margin_mean, 6),
        "ms_prob_std": round(prob_std, 6),
        "ms_frac_uncertain": round(frac_unc, 6),
    }


def _geom_features(box: list[int], m: np.ndarray) -> dict[str, float]:
    h, w = m.shape
    x1, y1, x2, y2 = box
    bm = np.zeros((h, w), dtype=bool)
    bm[y1:y2, x1:x2] = True
    mb = m > 0
    area = int(mb.sum())
    n_cc, _, _, _ = cv2.connectedComponentsWithStats(mb.astype(np.uint8))
    return {
        "fill_box": round(float((mb & bm).sum() / max(1, int(bm.sum()))), 6),
        "inside_frac": round(float((mb & bm).sum() / max(1, area)), 6),
        "area_img_frac": round(float(area / float(h * w)), 6),
        "n_cc": int(max(0, n_cc - 1)),
        "solidity": round(discrete_raster_solidity(m), 6),
    }


@torch.no_grad()
def hq_and_sam1_one(pred, shape: tuple[int, int], box: list[int]):
    """Run HQ-SAM (exact hq_one) AND exact vanilla SAM 1 ViT-B on the already-set image."""
    # 1. Exact HQ-SAM predict call
    masks_hq, scores_hq, low_hq = pred.predict(box=np.asarray(box, np.float32), multimask_output=False)
    m_hq = masks_hq[0].astype(np.uint8) * 255
    conf_hq = float(scores_hq[0])
    stab_hq = float(calculate_stability_score(torch.as_tensor(low_hq[0:1]).float(), 0.0, 1.0)[0])
    low_hq_np = low_hq[0].astype(np.float32)

    # 2. Exact Vanilla Meta SAM 1 ViT-B forward (no hf_token in tokens, no HQ feature fusion)
    dec = pred.model.mask_decoder
    box_arr = pred.transform.apply_boxes(np.asarray(box, np.float32), pred.original_size)
    box_t = torch.as_tensor(box_arr, dtype=torch.float, device=pred.device)[None, :]
    sparse_emb, dense_emb = pred.model.prompt_encoder(points=None, boxes=box_t, masks=None)
    out_tokens = torch.cat([dec.iou_token.weight, dec.mask_tokens.weight], dim=0)
    out_tokens = out_tokens.unsqueeze(0).expand(sparse_emb.size(0), -1, -1)
    tokens = torch.cat((out_tokens, sparse_emb), dim=1)
    src = torch.repeat_interleave(pred.features, tokens.shape[0], dim=0) + dense_emb
    pos_src = torch.repeat_interleave(pred.model.prompt_encoder.get_dense_pe(), tokens.shape[0], dim=0)
    b, c, h, w = src.shape
    hs, src_out = dec.transformer(src, pos_src, tokens)
    iou_tok = hs[:, 0, :]
    mask_tok = hs[:, 1:5, :]
    src_out = src_out.transpose(1, 2).view(b, c, h, w)
    up = dec.output_upscaling(src_out)
    hyper = torch.stack([dec.output_hypernetworks_mlps[i](mask_tok[:, i, :]) for i in range(4)], dim=1)
    bb, cc, hh, ww = up.shape
    masks_sam = (hyper @ up.view(bb, cc, hh * ww)).view(bb, -1, hh, ww)
    iou_pred = dec.iou_prediction_head(iou_tok)
    low_s1 = masks_sam[:, 0:1]
    conf_s1 = float(iou_pred[0, 0].item())
    stab_s1 = float(calculate_stability_score(low_s1.float(), 0.0, 1.0)[0].item())
    up_mask = pred.model.postprocess_masks(low_s1, pred.input_size, pred.original_size)
    m_s1 = (up_mask[0, 0] > pred.model.mask_threshold).detach().cpu().numpy().astype(np.uint8) * 255
    if m_s1.shape != shape:
        m_s1 = cv2.resize(m_s1, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    low_s1_np = low_s1[0, 0].detach().cpu().numpy().astype(np.float32)

    return (m_hq, conf_hq, stab_hq, low_hq_np), (m_s1, conf_s1, stab_s1, low_s1_np)


def run_split(samples: list[dict], out_csv: Path, ledger: Path, hq, seed: int, resume: bool, label: str):
    done = set()
    if resume and ledger.is_file():
        for ln in ledger.read_text(encoding="utf-8").splitlines():
            try:
                done.add(json.loads(ln)["id"])
            except (ValueError, KeyError):
                pass
    remaining = [s for s in samples if s["id"] not in done]
    print(f"[{label}] total={len(samples)} done={len(done)} remaining={len(remaining)}", flush=True)
    if not remaining:
        return

    header_written = out_csv.is_file() and out_csv.stat().st_size > 0
    t0 = time.perf_counter()
    for idx, sample in enumerate(remaining, 1):
        img = cv2.imread(sample["image_path"])
        gt = s1._read_mask(Path(sample["mask_path"]))
        if img.shape[:2] != gt.shape:
            gt = cv2.resize(gt, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        h, w = gt.shape
        shape = (h, w)
        regions = gt_regions(gt)

        hq.reset_image()
        hq.set_image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

        rows = []
        for cond in s1.CONDITIONS:
            boxes, bmeta = s1.make_boxes(gt, cond, f"{seed}:{sample['id']}:{cond}")
            for ri, (box, bm) in enumerate(zip(boxes, bmeta)):
                gx1, gy1, gx2, gy2 = regions[ri]
                r_gt = np.zeros_like(gt)
                r_gt[gy1:gy2, gx1:gx2] = gt[gy1:gy2, gx1:gx2]
                gt_area_px = int((r_gt > 0).sum())

                (m_hq, chq, shq, lhq), (m_s1, cs1, ss1, ls1) = hq_and_sam1_one(hq, shape, box)
                x1, y1, x2, y2 = box
                hq_iou_full = vt.iou(m_hq, r_gt)
                hq_iou_box = vt.iou(m_hq[y1:y2, x1:x2], r_gt[y1:y2, x1:x2])
                s1_iou_full = vt.iou(m_s1, r_gt)
                s1_iou_box = vt.iou(m_s1[y1:y2, x1:x2], r_gt[y1:y2, x1:x2])

                ms_hq = _metaseg_features(lhq)
                ms_s1 = _metaseg_features(ls1)
                g_s1 = _geom_features(box, m_s1)

                row = {
                    "id": sample["id"],
                    "suite": sample["suite"],
                    "category": sample["category"],
                    "defect": sample.get("defect", sample["category"]),
                    "condition": cond,
                    "region": ri,
                    "gt_area_px": gt_area_px,
                    "gt_area_frac": round(gt_area_px / float(h * w), 8),
                    "box_gt_coverage": round(float(bm["box_gt_coverage"]), 6),
                    "hq_iou_full": round(hq_iou_full, 6),
                    "hq_iou_box": round(hq_iou_box, 6),
                    "hq_conf": round(chq, 6),
                    "hq_stability": round(shq, 6),
                    **{f"hq_{k}": v for k, v in ms_hq.items()},
                    "sam1_iou_full": round(s1_iou_full, 6),
                    "sam1_iou_box": round(s1_iou_box, 6),
                    **{f"sam1_{k}": v for k, v in g_s1.items()},
                    "sam1_conf": round(cs1, 6),
                    "sam1_stability": round(ss1, 6),
                    **{f"sam1_{k}": v for k, v in ms_s1.items()},
                }
                rows.append(row)

        if rows:
            with out_csv.open("a", newline="", encoding="utf-8") as fh:
                wr = csv.DictWriter(fh, fieldnames=FIELDS)
                if not header_written:
                    wr.writeheader()
                    header_written = True
                wr.writerows(rows)
                fh.flush()
        with ledger.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"id": sample["id"], "n_rows": len(rows)}) + "\n")
            fh.flush()

        if idx % 150 == 0 or idx == 1 or idx == len(remaining):
            el = (time.perf_counter() - t0) / 60.0
            eta = el * (len(remaining) - idx) / idx if idx else 0.0
            print(f"[{label}] {idx}/{len(remaining)} ({sample['id']}) | {el:.1f}m elapsed, ~{eta:.1f}m ETA", flush=True)


def verify_and_audit(out: Path) -> None:
    m_v12 = pd.read_csv(out / "sam1_metaseg_main.csv").drop_duplicates(["id", "condition", "region"], keep="last").reset_index(drop=True)
    k_v12 = pd.read_csv(out / "sam1_metaseg_ksdd2.csv").drop_duplicates(["id", "condition", "region"], keep="last").reset_index(drop=True)
    m_v12.to_csv(out / "sam1_metaseg_main.csv", index=False)
    k_v12.to_csv(out / "sam1_metaseg_ksdd2.csv", index=False)

    m_v10 = pd.read_csv(ROOT / "results_v10" / "tiers" / "tiers_main.csv")
    k_v10 = pd.read_csv(ROOT / "results_v10" / "tiers" / "tiers_ksdd2.csv")

    assert len(m_v12) == 14948 and len(k_v12) == 1536, f"Row count mismatch: main={len(m_v12)}, ksdd2={len(k_v12)}"
    mm = m_v10[["id", "condition", "region", "hq_iou_full"]].merge(
        m_v12[["id", "condition", "region", "hq_iou_full"]], on=["id", "condition", "region"], suffixes=("_v10", "_v12"), validate="one_to_one"
    )
    mk = k_v10[["id", "condition", "region", "hq_iou_full"]].merge(
        k_v12[["id", "condition", "region", "hq_iou_full"]], on=["id", "condition", "region"], suffixes=("_v10", "_v12"), validate="one_to_one"
    )
    max_diff_main = float(np.max(np.abs(mm["hq_iou_full_v10"] - mm["hq_iou_full_v12"])))
    max_diff_ksdd2 = float(np.max(np.abs(mk["hq_iou_full_v10"] - mk["hq_iou_full_v12"])))
    assert max_diff_main < 1e-4 and max_diff_ksdd2 < 1e-4, f"HQ IoU mismatch! main={max_diff_main}, ksdd2={max_diff_ksdd2}"

    sol = np.concatenate([m_v12["sam1_solidity"].to_numpy(float), k_v12["sam1_solidity"].to_numpy(float)])
    assert int(np.sum(sol > 1.0)) == 0 and int(np.sum(sol < 0.0)) == 0
    m_check = m_v12.drop(columns=["hq_stability", "sam1_stability"], errors="ignore")
    k_check = k_v12.drop(columns=["hq_stability", "sam1_stability"], errors="ignore")
    assert not m_check.isna().any().any() and not k_check.isna().any().any()
    # Match Eq. (1) convention Stab(M) = 0 when empty
    for df_ in (m_v12, k_v12):
        df_["hq_stability"] = df_["hq_stability"].fillna(0.0)
        df_["sam1_stability"] = df_["sam1_stability"].fillna(0.0)
    m_v12.to_csv(out / "sam1_metaseg_main.csv", index=False)
    k_v12.to_csv(out / "sam1_metaseg_ksdd2.csv", index=False)

    audit = {
        "main_rows": int(len(m_v12)),
        "ksdd2_rows": int(len(k_v12)),
        "hq_iou_full_maxabs_main": max_diff_main,
        "hq_iou_full_maxabs_ksdd2": max_diff_ksdd2,
        "sam1_main_erroneous": float((m_v12["sam1_iou_full"] < 0.5).mean()),
        "hq_main_erroneous": float((m_v12["hq_iou_full"] < 0.5).mean()),
        "sam1_ksdd2_erroneous": float((k_v12["sam1_iou_full"] < 0.5).mean()),
        "hq_ksdd2_erroneous": float((k_v12["hq_iou_full"] < 0.5).mean()),
    }
    (out / "sam1_metaseg_verify.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print("VERIFIED:", json.dumps(audit, indent=2), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "results_v12" / "sam1_metaseg")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()

    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    main_samples, _ = s1.load_samples({"MVTec_AD", "VisA", "Magnetic_Tile"})
    ksdd2_samples = json.loads((ROOT / "results_v7" / "ksdd2_samples.json").read_text(encoding="utf-8"))

    hq = s1.load_hq_model()
    run_split(main_samples, out / "sam1_metaseg_main.csv", out / "completed_main.jsonl", hq, a.seed, a.resume, "main")
    run_split(ksdd2_samples, out / "sam1_metaseg_ksdd2.csv", out / "completed_ksdd2.jsonl", hq, a.seed, a.resume, "ksdd2")
    verify_and_audit(out)


if __name__ == "__main__":
    with lite_mode():
        main()
