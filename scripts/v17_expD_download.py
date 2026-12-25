"""V17 Experiment D: download the two new datasets (test data only). Network job; no model is run, no image is analysed.

MPDD (CC BY-NC-SA 4.0; github.com/stepanje/MPDD, official SharePoint folder of Brno University of Technology):
  lists the shared folder through the SharePoint REST API with the anonymous guest link and downloads only
  <category>/test/** and <category>/ground_truth/** to ../industrial_benchmark/MPDD/.
MVTec AD 2 (CC BY-NC-SA 4.0; mvtec.com/research-teaching/datasets/mvtec-ad-2/downloads, direct links, no form):
  streams each object archive and extracts only <object>/test_public/** to ../industrial_benchmark/mvtec_ad_2/
  (the archives themselves are not stored). Unsafe member paths are skipped. Stops if free disk space < 15 GB.
Writes results_v17/D/download_manifest_<dataset>.json (source URL, file list, sizes, SHA-256, date).
Usage (from bananafinisforjernal/):  .venv/Scripts/python.exe scripts/v17_expD_download.py --datasets MPDD MVTec_AD_2
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tarfile
import time
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from urllib.parse import quote

import requests

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT.parent / "industrial_benchmark"
OUT = ROOT / "results_v17" / "D"
MIN_FREE_GB = 15
MPDD_SHARE = "https://vutbr-my.sharepoint.com/:f:/g/personal/xjezek16_vutbr_cz/EhHS_ufVigxDo3MC6Lweau0BVMuoCmhMZj6ddamiQ7-FnA?e=oHKCxI"
MPDD_SITE = "https://vutbr-my.sharepoint.com/personal/xjezek16_vutbr_cz"
MPDD_DIR = "/personal/xjezek16_vutbr_cz/Documents/MPDD"
AD2_URL = "https://mvtec-datasets.com/datasets/mvtec_ad2/{}.tar.gz"
AD2_OBJECTS = ["can", "fabric", "fruit_jelly", "rice", "sheet_metal", "vial", "wallplugs", "walnuts"]


def free_gb() -> float:
    return shutil.disk_usage(BENCH).free / 1e9


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def mpdd():
    s = requests.Session()
    r = s.get(MPDD_SHARE, timeout=60)
    r.raise_for_status()
    hdr = {"Accept": "application/json;odata=nometadata"}

    def ls(folder, kind):
        u = f"{MPDD_SITE}/_api/web/GetFolderByServerRelativeUrl('{quote(folder)}')/{kind}"
        x = s.get(u, headers=hdr, timeout=60)
        x.raise_for_status()
        return x.json()["value"]

    dest, files = BENCH / "MPDD", []
    stack = [f["ServerRelativeUrl"] + "/" + sub for f in ls(MPDD_DIR, "Folders") for sub in ("test", "ground_truth")]
    while stack:
        folder = stack.pop()
        try:
            subs, fl = ls(folder, "Folders"), ls(folder, "Files")
        except requests.HTTPError:
            continue  # e.g. a category without that sub-folder
        stack += [f["ServerRelativeUrl"] for f in subs]
        for f in fl:
            rel = PurePosixPath(f["ServerRelativeUrl"]).relative_to(MPDD_DIR)
            p = dest / Path(*rel.parts)
            if not p.is_file() or p.stat().st_size != int(f["Length"]):
                p.parent.mkdir(parents=True, exist_ok=True)
                u = f"{MPDD_SITE}/_api/web/GetFileByServerRelativeUrl('{quote(f['ServerRelativeUrl'])}')/$value"
                with s.get(u, stream=True, timeout=120) as x:
                    x.raise_for_status()
                    with open(p, "wb") as fh:
                        for b in x.iter_content(1 << 20):
                            fh.write(b)
            files.append({"path": str(rel), "bytes": p.stat().st_size, "sha256": sha(p)})
        print(f"  MPDD {len(files)} files", flush=True)
    return {"source": MPDD_SHARE, "dest": str(dest), "n_files": len(files), "files": sorted(files, key=lambda f: f["path"])}


def ad2():
    dest, files, per = BENCH / "mvtec_ad_2", [], {}
    dest.mkdir(parents=True, exist_ok=True)
    for o in AD2_OBJECTS:
        if (dest / o / "test_public" / ".complete").is_file():
            print(f"[skip] {o}", flush=True)
        else:
            if free_gb() < MIN_FREE_GB:
                raise SystemExit(f"STOP: free disk space {free_gb():.1f} GB < {MIN_FREE_GB} GB before {o}")
            t0, n = time.perf_counter(), 0
            with requests.get(AD2_URL.format(o), stream=True, timeout=120) as r:
                r.raise_for_status()
                r.raw.decode_content = True
                with tarfile.open(fileobj=r.raw, mode="r|gz") as tf:
                    for m in tf:
                        parts = PurePosixPath(m.name).parts
                        if "test_public" not in parts or not m.isfile() or ".." in parts or PurePosixPath(m.name).is_absolute():
                            continue
                        rel = PurePosixPath(*parts[parts.index("test_public") - 1:])  # <object>/test_public/...
                        p = dest / Path(*rel.parts)
                        p.parent.mkdir(parents=True, exist_ok=True)
                        with tf.extractfile(m) as src, open(p, "wb") as fh:
                            shutil.copyfileobj(src, fh)
                        n += 1
                        if n % 500 == 0 and free_gb() < MIN_FREE_GB:
                            raise SystemExit(f"STOP: free disk space below {MIN_FREE_GB} GB while extracting {o}")
            (dest / o / "test_public" / ".complete").write_text(datetime.now(timezone.utc).isoformat(), encoding="utf-8")
            print(f"[ok] {o}: {n} files, {(time.perf_counter() - t0) / 60:.1f} min, free {free_gb():.1f} GB", flush=True)
        fl = [p for p in (dest / o / "test_public").rglob("*") if p.is_file() and p.name != ".complete"]
        per[o] = len(fl)
        files += [{"path": p.relative_to(dest).as_posix(), "bytes": p.stat().st_size, "sha256": sha(p)} for p in fl]
    return {"source": AD2_URL.format("<object>"), "dest": str(dest), "n_files": len(files), "per_object": per, "files": sorted(files, key=lambda f: f["path"])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["MPDD", "MVTec_AD_2"])
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    BENCH.mkdir(parents=True, exist_ok=True)
    for name in a.datasets:
        res = mpdd() if name == "MPDD" else ad2()
        res.update({"downloaded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "licence": "CC BY-NC-SA 4.0",
                    "note": "test data only; no image analysed by this script"})
        (OUT / f"download_manifest_{name}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
        print(f"[done] {name}: {res['n_files']} files -> {res['dest']}", flush=True)


if __name__ == "__main__":
    main()
