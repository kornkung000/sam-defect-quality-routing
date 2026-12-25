"""V17 Experiment B1, step 2: learned quality network (crop + mask -> IoU) versus T1-L on the SAME folds.

Settings fixed in ANALYSIS_PLAN.md (B1); every hyperparameter below was fixed before any B1 result was seen.
  loco      : leave-one-category-out within each dataset, models sam (SAM 2.1-S) and hq (HQ-SAM): 32 folds per model
  transfer  : Table 6 plans per model: MVTec+MT -> VisA, MVTec -> VisA, MVTec+VisA -> MT, All 3 -> KSDD2
  xbb_samL  : trained on SAM 2.1-S masks of the other datasets -> tested on SAM 2.1-L masks (MVTec, VisA, MT, KSDD2)
  xbb_sam1  : trained on HQ-SAM masks of the other datasets -> tested on SAM 1 masks (MVTec, VisA, MT; All 3 -> KSDD2)
Quality network: ResNet-18 (ImageNet weights, models/resnet18-f37072fd.pth), first convolution widened to 4 input
channels (RGB weights copied, mask channel = mean of the RGB weights), head = 1 output, sigmoid, MSE to the true IoU.
AdamW lr 3e-4, weight decay 1e-4, batch 128, 12 epochs, constant lr, random flips + 90-degree rotations, seed 0.
Single allowed fallback: if the training loss is not finite or the last-epoch training loss is not below the first,
the fold is retrained once with lr 1e-4 (decided on training data only; recorded per fold).
Risk of the quality network = 1 - predicted IoU. T1-L (GBDT, V16 code av10.fit_predict) is trained on exactly the
same training rows and evaluated on the same test rows.

Inputs: results_v17/B/b1_masks/ (from v17_expB1_export.py), results_v10/tiers, results_v10/sam2l, results_v12/sam1_metaseg.
Outputs: results_v17/B/b1_qnet/
  preds_<setting>.csv   keys, label, true IoU, qn_iou, qn_risk, t1l_gbdt, t1l_lr, conf/stability risks
  folds.csv             per fold: rows, lr used, fallback flag, epoch losses, seconds
  summary.json          AUROC, AUPRC, escape@30, ECE (10 bins), Brier per signal; T1-L minus QN AUROC with
                        cluster-bootstrap 95% CI (category; KSDD2: image), 10,000 reps, seed 2026
  cost.json             parameters and median per-mask runtime (same GPU)
Usage (from bananafinisforjernal/, after Experiment A has finished):
  .venv/Scripts/python.exe scripts/v17_expB1_qnet.py
  .venv/Scripts/python.exe scripts/v17_expB1_qnet.py --only loco_hq_Magnetic_Tile --epochs 1 --out <scratch>   # smoke test
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import analyze_v10 as av10  # noqa: E402

MASKS = ROOT / "results_v17" / "B" / "b1_masks"
OUT = ROOT / "results_v17" / "B" / "b1_qnet"
WEIGHTS = ROOT / "models" / "resnet18-f37072fd.pth"
SUITES = ["MVTec_AD", "VisA", "Magnetic_Tile"]
T1L = ["fill_box", "inside_frac", "area_img_frac", "n_cc", "solidity", "conf", "stability"]
HP = dict(lr=3e-4, lr_fallback=1e-4, weight_decay=1e-4, batch=128, epochs=12, seed=0)
KEYS = ["id", "condition", "region"]
MEAN = torch.tensor([0.485, 0.456, 0.406, 0.5]).view(1, 4, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225, 0.5]).view(1, 4, 1, 1)


# ----------------------------------------------------------------------------- data
def feature_frame(model: str, part: str) -> pd.DataFrame:
    if model in ("sam", "hq"):
        d = pd.read_csv(ROOT / f"results_v10/tiers/tiers_{part}.csv")
    elif model == "samL":
        d = pd.read_csv(ROOT / "results_v10/sam2l/sam2l_tiers.csv")
        d = d[(d.suite == "KSDD2") == (part == "ksdd2")]
    else:
        d = pd.read_csv(ROOT / f"results_v12/sam1_metaseg/sam1_metaseg_{part}.csv")
    d = d.drop_duplicates(KEYS, keep="last").reset_index(drop=True)
    f = d[KEYS + ["suite", "category"]].copy()
    for c in T1L + ["iou_full"]:
        f[c] = d[f"{model}_{c}"].to_numpy(float)
    return f


class Pool:
    """Crops and features of one (model, part), aligned row by row."""

    def __init__(self, model: str, part: str, masks: Path = MASKS, partial: bool = False):
        idx = pd.read_csv(masks / f"{model}_{part}_index.csv")
        crops = np.load(masks / f"{model}_{part}_crops.npy", mmap_mode="r")
        assert len(idx) == len(crops)
        f = feature_frame(model, part)
        m = idx[KEYS + ["iou_full"]].rename(columns={"iou_full": "iou_export"}).reset_index().merge(f, on=KEYS, how="inner", validate="one_to_one")
        assert len(m) == len(idx) and (partial or len(m) == len(f)), f"{model}/{part}: rows do not align ({len(idx)} crops, {len(f)} features, {len(m)} joined)"
        assert float((m.iou_export - m.iou_full).abs().max()) < 1e-4, f"{model}/{part}: exported IoU differs from the feature table"
        self.df = m.sort_values("index").reset_index(drop=True)
        self.crops = crops
        self.model, self.part = model, part

    def rows(self, mask: np.ndarray):
        d = self.df[mask].reset_index(drop=True)
        return d, np.asarray(self.crops[d["index"].to_numpy()])


# ----------------------------------------------------------------------------- network
def make_net() -> nn.Module:
    net = torchvision.models.resnet18(weights=None)
    net.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
    w = net.conv1.weight.data
    conv = nn.Conv2d(4, 64, kernel_size=7, stride=2, padding=3, bias=False)
    conv.weight.data = torch.cat([w, w.mean(1, keepdim=True)], 1)
    net.conv1 = conv
    net.fc = nn.Linear(512, 1)
    return net


def to_input(x_uint8: torch.Tensor) -> torch.Tensor:
    """uint8 [N, H, W, 4] in B, G, R, mask order -> normalized float [N, 4, H, W] in R, G, B, mask order."""
    x = x_uint8.permute(0, 3, 1, 2).float() / 255.0
    x = x[:, [2, 1, 0, 3]]
    return (x - MEAN.to(x.device)) / STD.to(x.device)


def augment(x: torch.Tensor, g: torch.Generator) -> torch.Tensor:
    n = x.shape[0]
    k = torch.randint(0, 4, (n,), generator=g)
    fl = torch.randint(0, 2, (n,), generator=g).bool()
    out = x.clone()
    out[fl] = torch.flip(out[fl], dims=[3])
    for r in (1, 2, 3):
        s = k == r
        if s.any():
            out[s] = torch.rot90(out[s], r, dims=[2, 3])
    return out


def train_net(X: np.ndarray, y_iou: np.ndarray, dev, lr: float, epochs: int):
    torch.manual_seed(HP["seed"])
    g = torch.Generator().manual_seed(HP["seed"])
    net = make_net().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=HP["weight_decay"])
    Xt, yt = torch.from_numpy(X), torch.from_numpy(y_iou.astype(np.float32))
    losses = []
    for _ in range(epochs):
        net.train()
        perm = torch.randperm(len(Xt), generator=g)
        tot, n = 0.0, 0
        for i in range(0, len(perm), HP["batch"]):
            b = perm[i:i + HP["batch"]]
            xb = augment(to_input(Xt[b].to(dev)), g)
            pred = torch.sigmoid(net(xb).squeeze(1))
            loss = nn.functional.mse_loss(pred, yt[b].to(dev))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += float(loss) * len(b)
            n += len(b)
        losses.append(tot / n)
    return net, losses


@torch.no_grad()
def predict(net, X: np.ndarray, dev) -> np.ndarray:
    net.eval()
    out = []
    for i in range(0, len(X), 512):
        xb = to_input(torch.from_numpy(np.asarray(X[i:i + 512])).to(dev))
        out.append(torch.sigmoid(net(xb).squeeze(1)).float().cpu().numpy())
    return np.concatenate(out)


def fit_fold(Xtr, ytr_iou, Xte, dev, epochs):
    t0 = time.perf_counter()
    net, losses = train_net(Xtr, ytr_iou, dev, HP["lr"], epochs)
    fallback = (not np.all(np.isfinite(losses))) or (epochs > 1 and losses[-1] >= losses[0])
    if fallback:
        net, losses = train_net(Xtr, ytr_iou, dev, HP["lr_fallback"], epochs)
    p = predict(net, Xte, dev)
    return p, {"lr": HP["lr_fallback"] if fallback else HP["lr"], "fallback": bool(fallback),
               "losses": [round(v, 6) for v in losses], "sec": round(time.perf_counter() - t0, 1), "n_train": int(len(Xtr))}


# ----------------------------------------------------------------------------- settings
def settings() -> list[dict]:
    s = []
    for m in ("sam", "hq"):
        for su in SUITES:
            s.append({"name": f"loco_{m}_{su}", "kind": "loco", "train": (m, "main", [su]), "test": (m, "main", su)})
        for tr, te in ((["MVTec_AD", "Magnetic_Tile"], "VisA"), (["MVTec_AD"], "VisA"), (["MVTec_AD", "VisA"], "Magnetic_Tile"), (SUITES, "KSDD2")):
            s.append({"name": f"transfer_{m}_{'+'.join(tr)}_to_{te}", "kind": "transfer", "train": (m, "main", tr),
                      "test": (m, "ksdd2" if te == "KSDD2" else "main", te)})
    for src, dst in (("sam", "samL"), ("hq", "sam1")):
        for te in SUITES + ["KSDD2"]:
            tr = [x for x in SUITES if x != te]
            s.append({"name": f"xbb_{src}_to_{dst}_{te}", "kind": "xbb", "train": (src, "main", tr),
                      "test": (dst, "ksdd2" if te == "KSDD2" else "main", te)})
    return s


def ece(y, p, bins=10):
    p = np.clip(np.asarray(p, float), 0, 1)
    y = np.asarray(y, float)
    edges = np.linspace(0, 1, bins + 1)
    b = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    return float(sum(abs(y[b == k].mean() - p[b == k].mean()) * (b == k).mean() for k in range(bins) if (b == k).any()))


def metrics(y, s, prob: bool) -> dict:
    y, s = av10._fin(y, s)
    d = {"n": int(len(y)), "auroc": av10.auroc(y, s), "auprc": float(average_precision_score(y, s)), "escape@30": av10.escape(y, s, 0.3)}
    if prob:
        d["ece10"] = ece(y, s)
        d["brier"] = float(np.mean((np.clip(s, 0, 1) - y) ** 2))
    return d


def run_setting(st: dict, pools: dict, dev, epochs: int, out: Path, nboot: int):
    f_out = out / f"preds_{st['name']}.csv"
    if f_out.is_file():
        print(f"[skip] {st['name']}", flush=True)
        return pd.read_csv(f_out), []
    trm, trp, trs = st["train"]
    tem, tep, tes = st["test"]
    P_tr, P_te = pools[(trm, trp)], pools[(tem, tep)]
    te_mask = (P_te.df.suite == tes).to_numpy()
    te, Xte = P_te.rows(te_mask)
    qn = np.full(len(te), np.nan)
    t1 = np.full(len(te), np.nan)
    t1lr = np.full(len(te), np.nan)
    folds = []
    if st["kind"] == "loco":
        for c in sorted(te.category.unique()):
            tr_mask = ((P_tr.df.suite == tes) & (P_tr.df.category != c)).to_numpy()
            tr, Xtr = P_tr.rows(tr_mask)
            sel = (te.category == c).to_numpy()
            p, info = fit_fold(Xtr, tr.iou_full.to_numpy(), Xte[sel], dev, epochs)
            qn[sel] = p
            ytr = (tr.iou_full < 0.5).to_numpy()
            t1[sel], t1lr[sel], _, _, _ = av10.fit_predict(tr[T1L].to_numpy(float), ytr, te.loc[sel, T1L].to_numpy(float))
            folds.append({"setting": st["name"], "fold": c, **info})
            print(f"  {st['name']} / {c}: n_train {info['n_train']}, {info['sec']} s, lr {info['lr']}, last loss {info['losses'][-1]}", flush=True)
    else:
        tr_mask = P_tr.df.suite.isin(trs).to_numpy()
        tr, Xtr = P_tr.rows(tr_mask)
        p, info = fit_fold(Xtr, tr.iou_full.to_numpy(), Xte, dev, epochs)
        qn[:] = p
        t1[:], t1lr[:], _, _, _ = av10.fit_predict(tr[T1L].to_numpy(float), (tr.iou_full < 0.5).to_numpy(), te[T1L].to_numpy(float))
        folds.append({"setting": st["name"], "fold": "all", **info})
        print(f"  {st['name']}: n_train {info['n_train']}, {info['sec']} s, lr {info['lr']}, last loss {info['losses'][-1]}", flush=True)
    res = te[KEYS + ["suite", "category", "iou_full"]].copy()
    res["y"] = (res.iou_full < 0.5).astype(int)
    res["qn_iou"] = qn
    res["qn_risk"] = 1 - qn
    res["t1l_gbdt"], res["t1l_lr"] = t1, t1lr
    res["conf_risk"], res["stab_risk"] = -te["conf"].to_numpy(), -te["stability"].to_numpy()
    res.to_csv(f_out, index=False)
    return res, folds


def summarize(name: str, r: pd.DataFrame, nboot: int) -> dict:
    y = r.y.to_numpy()
    groups = r.id.to_numpy() if (r.suite == "KSDD2").all() else r.category.to_numpy()
    sig = {"qn": (r.qn_risk.to_numpy(), True), "t1l_gbdt": (r.t1l_gbdt.to_numpy(), True), "t1l_lr": (r.t1l_lr.to_numpy(), True),
           "conf": (r.conf_risk.to_numpy(), False), "stability": (r.stab_risk.to_numpy(), False)}
    out = {"n": int(len(r)), "error_rate": float(y.mean()), "signals": {k: metrics(y, s, p) for k, (s, p) in sig.items()}}
    a, b = sig["t1l_gbdt"][0], sig["qn"][0]
    ci = av10.cluster_boot(groups, lambda idx: {"t1l_minus_qn": av10.auroc(y[idx], a[idx]) - av10.auroc(y[idx], b[idx]),
                                                "qn_minus_conf": av10.auroc(y[idx], b[idx]) - av10.auroc(y[idx], sig["conf"][0][idx])},
                           nboot=nboot)
    out["t1l_minus_qn_auroc"] = {"point": out["signals"]["t1l_gbdt"]["auroc"] - out["signals"]["qn"]["auroc"], "ci95": ci["t1l_minus_qn"],
                                 "cluster": "image" if (r.suite == "KSDD2").all() else "category", "n_clusters": int(len(np.unique(groups)))}
    out["qn_minus_conf_auroc"] = {"point": out["signals"]["qn"]["auroc"] - out["signals"]["conf"]["auroc"], "ci95": ci["qn_minus_conf"]}
    return out


def cost(dev, pools) -> dict:
    net = make_net().to(dev).eval()
    n_par = int(sum(p.numel() for p in net.parameters()))
    P = next(iter(pools.values()))
    x = torch.from_numpy(np.asarray(P.crops[:1])).to(dev)
    with torch.no_grad():
        for _ in range(30):
            net(to_input(x))
        ts = []
        for _ in range(300):
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            net(to_input(x))
            if dev.type == "cuda":
                torch.cuda.synchronize()
            ts.append(time.perf_counter() - t0)
    d, _ = P.rows(np.ones(len(P.df), bool))
    from sklearn.ensemble import HistGradientBoostingClassifier
    gb = HistGradientBoostingClassifier(**dict(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=20,
                                               l2_regularization=1.0, random_state=0))
    X = np.nan_to_num(d[T1L].to_numpy(float))
    gb.fit(X, (d.iou_full < 0.5).to_numpy())
    tg = []
    for i in range(300):
        t0 = time.perf_counter()
        gb.predict_proba(X[i:i + 1])
        tg.append(time.perf_counter() - t0)
    nodes = int(sum(len(p[0].nodes) for p in gb._predictors))
    return {"qn_parameters": n_par, "qn_forward_ms_median_batch1": round(1000 * float(np.median(ts)), 3),
            "t1l_gbdt_nodes": nodes, "t1l_gbdt_trees": int(gb.n_iter_), "t1l_predict_ms_median_batch1_cpu": round(1000 * float(np.median(tg)), 3),
            "note": "QN time excludes cropping; T1-L time excludes feature extraction (see V16 latency table)",
            "device": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--epochs", type=int, default=HP["epochs"])
    ap.add_argument("--nboot", type=int, default=10000)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--masks", type=Path, default=MASKS)
    ap.add_argument("--partial", action="store_true", help="smoke tests only: crops exist for a subset of rows")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    todo = [s for s in settings() if a.only is None or s["name"] in a.only]
    need = sorted({s["train"][:2] for s in todo} | {s["test"][:2] for s in todo})
    pools = {k: Pool(*k, masks=a.masks, partial=a.partial) for k in need}
    summ_f = a.out / "summary.json"
    summ = json.loads(summ_f.read_text(encoding="utf-8")) if summ_f.is_file() else {}
    fold_f = a.out / "folds.csv"
    for st in todo:
        r, folds = run_setting(st, pools, dev, a.epochs, a.out, a.nboot)
        if folds:
            pd.DataFrame(folds).assign(losses=lambda x: x.losses.map(json.dumps)).to_csv(fold_f, mode="a", header=not fold_f.is_file(), index=False)
        summ[st["name"]] = summarize(st["name"], r, a.nboot)
        s = summ[st["name"]]
        print(f"[{st['name']}] AUROC T1-L {s['signals']['t1l_gbdt']['auroc']:.3f} | QN {s['signals']['qn']['auroc']:.3f} | "
              f"diff {s['t1l_minus_qn_auroc']['point']:+.3f} {np.round(s['t1l_minus_qn_auroc']['ci95'], 3)}", flush=True)
        summ_f.write_text(json.dumps(summ, indent=1), encoding="utf-8")
    meta = {"hp": HP, "epochs_run": a.epochs, "weights": str(WEIGHTS.relative_to(ROOT)), "torch": torch.__version__,
            "torchvision": torchvision.__version__, "python": platform.python_version(), "cost": cost(dev, pools)}
    (a.out / "cost.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
