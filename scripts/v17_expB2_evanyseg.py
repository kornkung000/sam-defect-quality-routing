"""V17 Experiment B2: EvanySeg (Ahjolsenbics et al., PRCV 2025), zero-shot, as published. Descriptive only.

Source code: github.com/ahjolsenbics/EvanySeg, commit f917be2824e0831aa49cc258c6fb516ae7de2f26 (read, not executed).
Weights (Google Drive links in the README; no licence file in the repository; used for evaluation only, NOT
redistributed; kept outside the project in ../external_untrusted/EvanySeg_weights/):
  ViT_base_bbox_dice.pth   SHA-256 ad9c02fb2f374e1180e9af7fd18d767c8b4bc7e5e04cd3c01105cb25fb2c2923   (primary, as planned)
  ResNet101_bbox_dice.pth  SHA-256 cb9c596e5a0d186e6a6089879d94e5baf8308847762d6939d372c58058a3912f   (secondary)
Input exactly as in EvanySeg dataset.py / test.py: the RGB image cropped to the prompt box, red channel replaced by
0.5 R + 0.5 mask (mask 0/255, stored in uint8), ToPILImage -> Resize((224, 224)) -> ToTensor -> ImageNet Normalize.
Output: predicted Dice (linear head trained with MSE). Risk = 1 - predicted Dice. No re-training, no calibration.
ViT: the checkpoint uses transformers-4.x key names; it is evaluated with a pure-PyTorch ViT-B/16 that reads those
names (pre-LN, exact GELU, LayerNorm eps 1e-12, CLS token), cross-checked against transformers' ViTModel with renamed
keys (--selftest).
Masks: regenerated with the B1 code (same boxes and model calls) and checked against the stored IoU (tolerance 1e-4).
Comparison: T1-L GBDT out-of-fold predictions on the same rows (LOCO within dataset as Table 5; All 3 -> KSDD2).

Outputs: results_v17/B/b2_evanyseg/ (selftest.json, preds_<model>.csv, summary.json)
Usage (from bananafinisforjernal/):  .venv/Scripts/python.exe scripts/v17_expB2_evanyseg.py --selftest
                                      .venv/Scripts/python.exe scripts/v17_expB2_evanyseg.py
"""
from __future__ import annotations

import argparse
import os
from datetime import datetime
import hashlib
import json
import math
import platform
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import analyze_v10 as av10  # noqa: E402
import v17_expB1_export as ex  # noqa: E402

WDIR = ROOT.parent / "external_untrusted" / "EvanySeg_weights"
CKPT = {"vit_b": ("ViT_base_bbox_dice.pth", "ad9c02fb2f374e1180e9af7fd18d767c8b4bc7e5e04cd3c01105cb25fb2c2923"),
        "resnet101": ("ResNet101_bbox_dice.pth", "cb9c596e5a0d186e6a6089879d94e5baf8308847762d6939d372c58058a3912f")}
OUT = ROOT / "results_v17" / "B" / "b2_evanyseg"
SUITES = ["MVTec_AD", "VisA", "Magnetic_Tile"]
T1L = ["fill_box", "inside_frac", "area_img_frac", "n_cc", "solidity", "conf", "stability"]
TF = transforms.Compose([transforms.ToPILImage(), transforms.Resize((224, 224)), transforms.ToTensor(),
                         transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))])


# ----------------------------------------------------------------------------- models
class Block(nn.Module):
    def __init__(self, d=768, h=12, mlp=3072):
        super().__init__()
        self.h = h
        self.ln1, self.ln2 = nn.LayerNorm(d, eps=1e-12), nn.LayerNorm(d, eps=1e-12)
        self.q, self.k, self.v, self.o = (nn.Linear(d, d) for _ in range(4))
        self.fc1, self.fc2 = nn.Linear(d, mlp), nn.Linear(mlp, d)

    def forward(self, x):
        b, n, d = x.shape
        y = self.ln1(x)
        sp = lambda t: t.view(b, n, self.h, d // self.h).transpose(1, 2)  # noqa: E731
        q, k, v = sp(self.q(y)), sp(self.k(y)), sp(self.v(y))
        a = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(d // self.h), dim=-1)
        x = x + self.o((a @ v).transpose(1, 2).reshape(b, n, d))
        return x + self.fc2(nn.functional.gelu(self.fc1(self.ln2(x))))


class PureViT(nn.Module):
    """ViT-B/16 reading the transformers-4.x key names of the EvanySeg checkpoint."""

    def __init__(self):
        super().__init__()
        self.patch = nn.Conv2d(3, 768, 16, 16)
        self.cls = nn.Parameter(torch.zeros(1, 1, 768))
        self.pos = nn.Parameter(torch.zeros(1, 197, 768))
        self.blocks = nn.ModuleList(Block() for _ in range(12))
        self.ln = nn.LayerNorm(768, eps=1e-12)
        self.head = nn.Linear(768, 1)

    def load_evanyseg(self, sd):
        m = {"vit.embeddings.cls_token": "cls", "vit.embeddings.position_embeddings": "pos",
             "vit.embeddings.patch_embeddings.projection.weight": "patch.weight", "vit.embeddings.patch_embeddings.projection.bias": "patch.bias",
             "vit.layernorm.weight": "ln.weight", "vit.layernorm.bias": "ln.bias", "classifier.weight": "head.weight", "classifier.bias": "head.bias"}
        sub = {"attention.attention.query": "q", "attention.attention.key": "k", "attention.attention.value": "v",
               "attention.output.dense": "o", "intermediate.dense": "fc1", "output.dense": "fc2",
               "layernorm_before": "ln1", "layernorm_after": "ln2"}
        new = {}
        for k, v in sd.items():
            if k in m:
                new[m[k]] = v
                continue
            i, rest = k[len("vit.encoder.layer."):].split(".", 1)
            name, wb = rest.rsplit(".", 1)
            new[f"blocks.{i}.{sub[name]}.{wb}"] = v
        self.load_state_dict(new, strict=True)
        return self

    def forward(self, x):
        x = self.patch(x).flatten(2).transpose(1, 2)
        x = torch.cat([self.cls.expand(len(x), -1, -1), x], 1) + self.pos
        for b in self.blocks:
            x = b(x)
        return self.head(self.ln(x)[:, 0]).squeeze(1)


class ResNetEval(nn.Module):
    def __init__(self):
        super().__init__()
        r = torchvision.models.resnet101(weights=None)
        self.backbone = nn.Sequential(*list(r.children())[:-1], nn.Flatten())
        self.dice_classifier = nn.Linear(2048, 1)

    def forward(self, x):
        return self.dice_classifier(self.backbone(x)).squeeze(1)


def load_ckpt(name: str) -> dict:
    f, h = CKPT[name]
    p = WDIR / f
    got = hashlib.sha256(p.read_bytes()).hexdigest()
    if got != h:
        raise SystemExit(f"STOP: {f} SHA-256 {got} differs from the recorded {h}")
    return torch.load(p, map_location="cpu", weights_only=True)


def build(name: str, dev):
    sd = load_ckpt(name)
    if name == "vit_b":
        net = PureViT().load_evanyseg(sd)
    else:
        net = ResNetEval()
        net.load_state_dict(sd, strict=True)
    return net.to(dev).eval()


def evany_input(img_bgr: np.ndarray, m: np.ndarray, box) -> torch.Tensor:
    x1, y1, x2, y2 = box
    crop = cv2.cvtColor(img_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2RGB).copy()
    pm = ((m[y1:y2, x1:x2] > 0) * 255).astype(np.float64)
    crop[:, :, 0] = 0.5 * crop[:, :, 0] + 0.5 * pm  # uint8 assignment as in EvanySeg dataset.py
    return TF(crop)


# ----------------------------------------------------------------------------- selftest
def selftest(dev) -> dict:
    from transformers import ViTConfig, ViTForImageClassification
    import transformers
    sd = load_ckpt("vit_b")
    hf = list(ViTForImageClassification(ViTConfig()).children())[0]
    ren = {}
    sub = {"attention.attention.query": "attention.q_proj", "attention.attention.key": "attention.k_proj",
           "attention.attention.value": "attention.v_proj", "attention.output.dense": "attention.o_proj",
           "intermediate.dense": "mlp.fc1", "output.dense": "mlp.fc2", "layernorm_before": "layernorm_before", "layernorm_after": "layernorm_after"}
    for k, v in sd.items():
        if k.startswith("classifier"):
            continue
        if k.startswith("vit.encoder.layer."):
            i, rest = k[len("vit.encoder.layer."):].split(".", 1)
            name, wb = rest.rsplit(".", 1)
            ren[f"layers.{i}.{sub[name]}.{wb}"] = v
        else:
            ren[k[len("vit."):]] = v
    hf.load_state_dict(ren, strict=True)
    hf = hf.to(dev).eval()
    head = nn.Linear(768, 1).to(dev)
    head.load_state_dict({"weight": sd["classifier.weight"], "bias": sd["classifier.bias"]})
    pv = build("vit_b", dev)
    # 16 real inputs: first 4 images of MVTec AD, HQ-SAM masks
    run = ex.Runner("hq")
    xs = []
    import stage1_benchmark_v6 as s1
    from benchmark_v2_q1 import gt_regions  # noqa: F401
    for s in ex.samples_for("main")[:4]:
        img = cv2.imread(s["image_path"])
        gt = s1._read_mask(Path(s["mask_path"]))
        run.set_image(img)
        for cond in s1.CONDITIONS:
            box = s1.make_boxes(gt, cond, f"{ex.SEED}:{s['id']}:{cond}")[0][0]
            xs.append(evany_input(img, run.mask(gt.shape, box), box))
    x = torch.stack(xs).to(dev)
    with torch.no_grad():
        a = pv(x)
        b = head(hf(pixel_values=x)[0][:, 0]).squeeze(1)
    return {"n_inputs": len(xs), "max_abs_diff_pure_vs_transformers": float((a - b).abs().max()),
            "pred_dice_examples": [round(float(v), 4) for v in a[:6]], "transformers": transformers.__version__,
            "pass": bool(float((a - b).abs().max()) < 1e-4)}


# ----------------------------------------------------------------------------- run
def t1l_reference(model: str) -> pd.DataFrame:
    out = []
    d = pd.read_csv(ROOT / "results_v10/tiers/tiers_main.csv").drop_duplicates(["id", "condition", "region"], keep="last").reset_index(drop=True)
    for su in SUITES:
        f = d[d.suite == su].reset_index(drop=True)
        y = (f[f"{model}_iou_full"] < 0.5).to_numpy()
        pg, _ = av10.loco(f[[f"{model}_{c}" for c in T1L]].to_numpy(float), y, f.category.to_numpy())
        out.append(pd.DataFrame({"id": f.id, "condition": f.condition, "region": f.region, "t1l_gbdt": pg}))
    k = pd.read_csv(ROOT / "results_v10/tiers/tiers_ksdd2.csv").drop_duplicates(["id", "condition", "region"], keep="last").reset_index(drop=True)
    pg, _, _, _, _ = av10.fit_predict(d[[f"{model}_{c}" for c in T1L]].to_numpy(float), (d[f"{model}_iou_full"] < 0.5).to_numpy(),
                                      k[[f"{model}_{c}" for c in T1L]].to_numpy(float))
    out.append(pd.DataFrame({"id": k.id, "condition": k.condition, "region": k.region, "t1l_gbdt": pg}))
    return pd.concat(out, ignore_index=True)


def run_model(model: str, nets: dict, dev, out: Path, max_images: int = 0) -> pd.DataFrame:
    f_out = out / f"preds_{model}.csv"
    if f_out.is_file():
        return pd.read_csv(f_out)
    import stage1_benchmark_v6 as s1
    from benchmark_v2_q1 import gt_regions
    run = ex.Runner(model)
    rows, t_net = [], {k: [] for k in nets}
    # crash-safe execution (added 2026-12-24 after two unexpected machine resets during this step; results unchanged):
    # rows of each part are checkpointed every 100 images, and the image about to be processed is written to progress.txt
    for part in ("main", "ksdd2"):
        f_ck, f_ckt = out / f"partial_{model}_{part}.csv", out / f"partial_{model}_{part}_times.json"
        done, t_part = set(), {k: [] for k in nets}
        if f_ck.is_file():
            prev = pd.read_csv(f_ck)
            rows += prev.to_dict("records")
            done = set(prev.id.astype(str))
            for k_, v_ in json.loads(f_ckt.read_text(encoding="utf-8")).items():
                t_net[k_] += v_
                t_part[k_] += v_
            print(f"  [{model}/{part}] resumed: {len(done)} images from {f_ck.name}", flush=True)

        path, col = ex.STORED[(model, part)]
        st = pd.read_csv(path).drop_duplicates(["id", "condition", "region"], keep="last").set_index(["id", "condition", "region"])[col]
        samples = ex.samples_for(part)
        if max_images:
            samples = samples[:max_images]
        t0 = time.perf_counter()
        part_rows = [r for r in rows if r["id"] in done]
        for k, s in enumerate(samples, 1):
            if str(s["id"]) in done:
                continue
            with open(out / "progress.txt", "w", encoding="utf-8") as fp:
                fp.write(f"{datetime.now().isoformat(timespec='seconds')} {model} {part} {k} {s['id']}\n")
                fp.flush()
                os.fsync(fp.fileno())
            img = cv2.imread(s["image_path"])
            gt = s1._read_mask(Path(s["mask_path"]))
            if img.shape[:2] != gt.shape:
                gt = cv2.resize(gt, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
            regions = gt_regions(gt)
            run.set_image(img)
            batch, meta = [], []
            for cond in s1.CONDITIONS:
                for ri, box in enumerate(s1.make_boxes(gt, cond, f"{ex.SEED}:{s['id']}:{cond}")[0]):
                    gx1, gy1, gx2, gy2 = regions[ri]
                    r_gt = np.zeros_like(gt)
                    r_gt[gy1:gy2, gx1:gx2] = gt[gy1:gy2, gx1:gx2]
                    m = run.mask(gt.shape, box)
                    v = ex.vt.iou(m, r_gt)
                    ref = float(st.loc[(s["id"], cond, ri)])
                    if abs(v - ref) > ex.TOL:
                        raise SystemExit(f"STOP: {model} {s['id']} {cond} {ri}: IoU {v} differs from stored {ref}")
                    batch.append(evany_input(img, m, box))
                    meta.append({"id": s["id"], "suite": s["suite"], "category": s["category"], "condition": cond, "region": ri,
                                 "iou_full": v, "box_w": box[2] - box[0], "box_h": box[3] - box[1]})
            x = torch.stack(batch).to(dev)
            with torch.no_grad():
                for name, net in nets.items():
                    if dev.type == "cuda":
                        torch.cuda.synchronize()
                    t1 = time.perf_counter()
                    p = net(x).float().cpu().numpy()
                    if dev.type == "cuda":
                        torch.cuda.synchronize()
                    t_net[name].append((time.perf_counter() - t1) / len(batch))
                    t_part[name].append(t_net[name][-1])
                    for r, pv in zip(meta, p):
                        r[f"pred_dice_{name}"] = float(pv)
            rows += meta
            part_rows += meta
            if k % 100 == 0:
                pd.DataFrame(part_rows).to_csv(f_ck.with_suffix(".tmp"), index=False)
                os.replace(f_ck.with_suffix(".tmp"), f_ck)
                f_ckt.write_text(json.dumps(t_part), encoding="utf-8")
            if k % 300 == 0 or k == len(samples):
                print(f"  [{model}/{part}] {k}/{len(samples)} images, {(time.perf_counter() - t0) / 60:.1f} min", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(f_out, index=False)
    (out / f"runtime_{model}.json").write_text(json.dumps({k: {"median_ms_per_mask_batched": round(1000 * float(np.median(v)), 3)} for k, v in t_net.items()}, indent=1), encoding="utf-8")
    return df


def ece(y, p, bins=10):
    p, y = np.clip(np.asarray(p, float), 0, 1), np.asarray(y, float)
    b = np.clip(np.digitize(p, np.linspace(0, 1, bins + 1)[1:-1]), 0, bins - 1)
    return float(sum(abs(y[b == k].mean() - p[b == k].mean()) * (b == k).mean() for k in range(bins) if (b == k).any()))


def summarize(model: str, df: pd.DataFrame, nets) -> dict:
    from sklearn.metrics import average_precision_score
    from scipy.stats import spearmanr
    ref = t1l_reference(model)
    df = df.merge(ref, on=["id", "condition", "region"], how="left", validate="one_to_one")
    out = {}
    for su in SUITES + ["KSDD2"]:
        f = df[df.suite == su].reset_index(drop=True)
        y = (f.iou_full < 0.5).to_numpy().astype(int)
        if len(f) == 0 or y.min() == y.max():
            continue
        cell = {"n": int(len(f)), "error_rate": float(y.mean()), "n_box_side_below_16px": int(((f.box_w < 16) | (f.box_h < 16)).sum())}
        sig = {"t1l_gbdt": f.t1l_gbdt.to_numpy()}
        for name in nets:
            sig[f"evanyseg_{name}"] = 1 - f[f"pred_dice_{name}"].to_numpy()
        for k, s in sig.items():
            cell[k] = {"auroc": av10.auroc(y, s), "auprc": float(average_precision_score(y, s)), "escape@30": av10.escape(y, s, 0.3),
                       "ece10": ece(y, s), "brier": float(np.mean((np.clip(s, 0, 1) - y) ** 2))}
        for name in nets:
            cell[f"evanyseg_{name}"]["spearman_pred_dice_vs_true_iou"] = float(spearmanr(f[f"pred_dice_{name}"], f.iou_full).statistic)
            big = ((f.box_w >= 16) & (f.box_h >= 16)).to_numpy()
            cell[f"evanyseg_{name}"]["auroc_boxes_ge16px"] = av10.auroc(y[big], sig[f"evanyseg_{name}"][big])
        g = f.id.to_numpy() if su == "KSDD2" else f.category.to_numpy()
        a = sig["t1l_gbdt"]
        ci = av10.cluster_boot(g, lambda idx: {f"t1l_minus_{n}": av10.auroc(y[idx], a[idx]) - av10.auroc(y[idx], sig[f"evanyseg_{n}"][idx]) for n in nets})
        cell["t1l_minus_evanyseg_auroc"] = {n: {"point": cell["t1l_gbdt"]["auroc"] - cell[f"evanyseg_{n}"]["auroc"], "ci95": ci[f"t1l_minus_{n}"],
                                                "cluster": "image" if su == "KSDD2" else "category"} for n in nets}
        out[su] = cell
        print(f"[{model}/{su}] T1-L {cell['t1l_gbdt']['auroc']:.3f} | " + " | ".join(f"EvanySeg {n} {cell[f'evanyseg_{n}']['auroc']:.3f}" for n in nets), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--models", nargs="+", default=["hq", "sam"])
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--max-images", type=int, default=0, help="smoke tests only")
    ap.add_argument("--net-device", default=None, help="device of the EvanySeg networks only (SAM/HQ-SAM keep the GPU); "
                    "cpu was used after the machine reset three times with the networks on the GPU (2026-12-24)")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if a.selftest:
        r = selftest(dev)
        (a.out / "selftest.json").write_text(json.dumps(r, indent=1), encoding="utf-8")
        print(json.dumps(r, indent=1))
        return
    st = json.loads((a.out / "selftest.json").read_text(encoding="utf-8")) if (a.out / "selftest.json").is_file() else {}
    if not st.get("pass"):
        raise SystemExit("STOP: run --selftest first; it must pass")
    ndev = torch.device(a.net_device) if a.net_device else dev
    nets = {n: build(n, ndev) for n in CKPT}
    summ = {"weights_sha256": {n: CKPT[n][1] for n in CKPT}, "parameters": {n: int(sum(p.numel() for p in nets[n].parameters())) for n in nets},
            "source_commit": "f917be2824e0831aa49cc258c6fb516ae7de2f26", "torch": torch.__version__, "python": platform.python_version(),
            "note": "zero-shot; trained on medical images; descriptive only; weights not redistributed",
            "net_device": str(ndev), "net_threads": torch.get_num_threads(), "results": {}}
    for m in a.models:
        summ["results"][m] = summarize(m, run_model(m, nets, ndev, a.out, a.max_images), nets)
        (a.out / "summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
