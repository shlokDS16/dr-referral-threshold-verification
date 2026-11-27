"""FR score bank: crop cache and perceptual hashes for every indexed image (CPU only).

Run:  python "<PROJECT_ROOT>/shared/scorebank/src/build_crop_cache.py" --workers 6
      add --limit 50 for a smoke run. Idempotent and resumable: an image whose cache file and manifest row exist is skipped.

Crop: the frozen npj crop module `<HOME>\\Downloads\\NRDI review paper\\analysis\\leakage\\fundus_crop.py` (red channel > 20,
largest component, holes filled, square zero-pad, Lanczos to 512; fallback centre square when the mask covers < 30 %),
imported by path (code reuse, file cited; no npj run result is used). The 512 crop is then resized to 448 (Lanczos) and saved
as JPEG quality 95 (disk is tight: about 60-90 KB per image).

Hashes on the 448 crop (grey, for the duplicate screen): 64-bit pHash (32x32 DCT, top-left 8x8 without DC, median) and
64-bit dHash (9x8 horizontal gradient). Stored as 16-hex strings.

Outputs:
  open sets        cache  shared/scorebank/cache/<dataset>/<key>.jpg          manifest shared/scorebank/cache/cache_manifest_open.csv
  BRSET / mBRSET   cache  shared/scorebank/data_restricted/cache/<dataset>/   manifest shared/scorebank/data_restricted/cache_manifest_restricted.csv
Both cache roots are git-ignored. Key = dataset + image_id with path separators replaced.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.fft import dctn

sys.stdout.reconfigure(encoding="utf-8")
SB = Path(__file__).resolve().parents[1]
CROP_PY = Path(r"<HOME>\Downloads\NRDI review paper\analysis\leakage\fundus_crop.py")
OUT_SIDE = 448
RESTRICTED = {"brset", "mbrset"}
MCOLS = ["dataset", "image_id", "cache_path", "orig_w", "orig_h", "mask_area", "fallback", "phash", "dhash", "mean_rgb", "ok", "err"]

_crop = None


def _load_crop():
    global _crop
    if _crop is None:
        spec = importlib.util.spec_from_file_location("fundus_crop_frozen", CROP_PY)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _crop = mod.fundus_crop
    return _crop


def key_of(ds, iid):
    return (ds + "__" + str(iid)).replace("/", "_").replace("\\", "_").replace(":", "_")


def cache_root(ds):
    return SB / ("data_restricted/cache" if ds in RESTRICTED else "cache") / ds


def phash(grey448):
    a = np.asarray(Image.fromarray(grey448).resize((32, 32), Image.LANCZOS), dtype=np.float64)
    d = dctn(a, norm="ortho")[:8, :8].ravel()
    bits = d[1:] > np.median(d[1:])
    bits = np.concatenate([[False], bits])
    return "%016x" % int("".join("1" if b else "0" for b in bits), 2)


def dhash(grey448):
    a = np.asarray(Image.fromarray(grey448).resize((9, 8), Image.LANCZOS), dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).ravel()
    return "%016x" % int("".join("1" if b else "0" for b in bits), 2)


def work(job):
    ds, iid, path = job
    out = cache_root(ds) / (key_of(ds, iid) + ".jpg")
    try:
        crop = _load_crop()
        im = Image.open(path)
        im.draft("RGB", (1024, 1024))  # JPEG fast path; PNG ignores it
        rgb = np.asarray(im.convert("RGB"))
        w, h = im.size
        c512, area, fb = crop(rgb)
        c = Image.fromarray(c512).resize((OUT_SIDE, OUT_SIDE), Image.LANCZOS)
        out.parent.mkdir(parents=True, exist_ok=True)
        c.save(out, quality=95)
        g = np.asarray(c.convert("L"))
        m = np.asarray(c, dtype=np.float32).reshape(-1, 3).mean(0)
        return dict(dataset=ds, image_id=iid, cache_path=str(out), orig_w=w, orig_h=h, mask_area=round(area, 4), fallback=int(fb),
                    phash=phash(g), dhash=dhash(g), mean_rgb="%.1f/%.1f/%.1f" % tuple(m), ok=1, err="")
    except Exception as e:  # noqa: BLE001  (recorded, never silently dropped)
        return dict(dataset=ds, image_id=iid, cache_path="", orig_w="", orig_h="", mask_area="", fallback="", phash="", dhash="",
                    mean_rgb="", ok=0, err=str(e)[:200])


def run(index_csv, manifest, workers, limit):
    idx = pd.read_csv(index_csv, dtype=str)
    done = set()
    if manifest.exists():
        m = pd.read_csv(manifest, dtype=str)
        if (m.ok != "1").any():  # failed rows (e.g. out-of-memory) are dropped and redone
            m = m[m.ok == "1"].drop_duplicates(["dataset", "image_id"], keep="last")
            m.to_csv(manifest, index=False)
        done = set(zip(m.dataset, m.image_id))
    jobs = [(r.dataset, r.image_id, r.path) for r in idx.itertuples(index=False) if (r.dataset, r.image_id) not in done]
    if limit:
        jobs = jobs[:limit]
    print(f"{index_csv.name}: {len(idx)} rows, {len(done)} cached, {len(jobs)} to do", flush=True)
    if not jobs:
        return
    new = not manifest.exists()
    t0, n, bad = time.time(), 0, 0
    with open(manifest, "a", newline="", encoding="utf-8") as fh, Pool(workers) as pool:
        wr = csv.DictWriter(fh, fieldnames=MCOLS)
        if new:
            wr.writeheader()
        for row in pool.imap_unordered(work, jobs, chunksize=8):
            wr.writerow(row)
            n += 1
            bad += 1 - int(row["ok"])
            if n % 500 == 0:
                fh.flush()
                print(f"  {n}/{len(jobs)} done, {bad} errors, {n / (time.time() - t0):.1f} img/s", flush=True)
    print(f"  finished {n} in {time.time() - t0:.0f} s, {bad} errors", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--only", choices=["open", "restricted", "both"], default="both")
    a = ap.parse_args()
    (SB / "cache").mkdir(exist_ok=True)
    (SB / "data_restricted").mkdir(exist_ok=True)
    if a.only in ("open", "both"):
        run(SB / "data_index.csv", SB / "cache" / "cache_manifest_open.csv", a.workers, a.limit)
    if a.only in ("restricted", "both"):
        run(SB / "data_restricted" / "data_index_restricted.csv", SB / "data_restricted" / "cache_manifest_restricted.csv",
            a.workers, a.limit)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
