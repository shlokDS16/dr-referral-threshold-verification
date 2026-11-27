"""FR score bank: duplicate screen across all cached crops, with an enforced source-side exclusion rule. SCOREBANK-SPEC s.8.

Run (CPU, before any training; about 15-30 min):
  python "<PROJECT_ROOT>/shared/scorebank/src/dup_screen.py" [--workers 6] [--limit 2000]
Stage 1: 64-bit DCT pHash of the 448 crop (grey, 32x32 DCT, 8x8 block without DC, median) for all 8 flip/rotation variants;
  candidate pair = min over variants of Hamming(pHash_i, pHash_variant_j) <= 8 (the npj v3b stage-1 threshold).
Stage 1.5: Pearson correlation of high-passed 64x64 grey thumbnails (matched variant) >= 0.90 (true twins in a 4,000-image timing run scored >= 0.979) (cheap filter; fundus hashes are crowded).
Stage 2: SSIM (skimage, grey 256x256, the matched variant applied) >= 0.95 confirms a DUPLICATE. Unconfirmed candidates are
  reported only.
Rule (red-team F2): a confirmed pair is CROSS-GROUP when the two images differ in dataset, or in official split, or carry
  different patient ids. Both images of every cross-group pair are marked `train_excluded`: they never enter the loss or any
  selection set in any design; they are still scored, and the flag is in every bank row so a lane can drop target twins.
  Same-group pairs (one patient's repeat captures, or twins inside one split) are reported, not excluded.
Outputs:
  data_restricted/train_exclusions.csv   (dataset, image_id, reason) read by sb_common.load_index (may hold BRSET ids; git-ignored)
  data_restricted/dup_pairs_restricted.csv   confirmed and candidate pairs touching BRSET or mBRSET (git-ignored)
  dup/dup_pairs_open.csv   pairs with both images in open sets (committed)
  dup/DUP_SUMMARY.md       aggregate counts (committed), with the sha256 of the exclusion file
"""
from __future__ import annotations

import argparse
import hashlib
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
RESTRICTED = {"brset", "mbrset"}
POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
T_HASH, T_CORR, T_SSIM = 8, 0.90, 0.95


def variants(a):
    """8 dihedral variants of a 2-D array, index v: rotate k = v % 4 quarter turns, then mirror if v >= 4."""
    out = []
    for v in range(8):
        b = np.rot90(a, v % 4)
        out.append(np.fliplr(b) if v >= 4 else b)
    return out


def phash_bits(g32):
    d = dctn(g32, norm="ortho")[:8, :8].ravel()
    bits = d[1:] > np.median(d[1:])
    return np.packbits(np.concatenate([[False], bits]))


def hash_one(path):
    im = Image.open(path).convert("L")
    g = np.asarray(im.resize((32, 32), Image.LANCZOS), dtype=np.float64)
    from scipy.ndimage import gaussian_filter
    t = np.asarray(im.resize((64, 64), Image.BILINEAR), dtype=np.float32)
    thumb = np.clip(t - gaussian_filter(t, 3.0) + 128.0, 0, 255).astype(np.uint8)  # high-pass: vessel pattern, not the disc
    return np.stack([phash_bits(v) for v in variants(g)]), thumb  # (8, 8) uint8 hashes, 64x64 thumbnail


def thumb_corr(T, cand):
    """Stage 1.5: Pearson correlation of 64x64 grey thumbnails, the matched variant applied to the second image."""
    out = np.zeros(len(cand), dtype=np.float32)
    for v in range(8):
        sel = np.nonzero(cand[:, 3] == v)[0]
        for s in range(0, len(sel), 20000):
            ix = sel[s:s + 20000]
            a = T[cand[ix, 0]].reshape(len(ix), -1).astype(np.float32)
            b = T[cand[ix, 1]]
            b = np.rot90(b, v % 4, axes=(1, 2))
            if v >= 4:
                b = b[:, :, ::-1]
            b = b.reshape(len(ix), -1).astype(np.float32)
            a -= a.mean(1, keepdims=True)
            b -= b.mean(1, keepdims=True)
            out[ix] = (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1) + 1e-6)
    return out


def ssim_one(job):
    from skimage.metrics import structural_similarity
    pa, pb, v = job
    a = np.asarray(Image.open(pa).convert("L").resize((256, 256), Image.BILINEAR), dtype=np.float32)
    b = np.asarray(Image.open(pb).convert("L").resize((256, 256), Image.BILINEAR), dtype=np.float32)
    return float(structural_similarity(a, np.ascontiguousarray(variants(b)[v]), data_range=255.0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0, help="timing run on the first N images (writes nothing)")
    a = ap.parse_args()
    t0 = time.time()
    idx = pd.concat([pd.read_csv(SB / "data_index.csv", dtype=str), pd.read_csv(SB / "data_restricted" / "data_index_restricted.csv", dtype=str)])
    man = pd.concat([pd.read_csv(SB / "cache" / "cache_manifest_open.csv", dtype=str),
                     pd.read_csv(SB / "data_restricted" / "cache_manifest_restricted.csv", dtype=str)])
    man = man[man.ok == "1"].drop_duplicates(["dataset", "image_id"], keep="last").merge(
        idx[["dataset", "image_id", "official_split", "patient_id"]], on=["dataset", "image_id"], how="left").reset_index(drop=True)
    if a.limit:
        man = man.sample(a.limit, random_state=0).reset_index(drop=True)
    with Pool(a.workers) as pool:
        res = pool.map(hash_one, man.cache_path.tolist(), chunksize=64)
    H = np.stack([r[0] for r in res])  # (n, 8 variants, 8 bytes)
    T = np.stack([r[1] for r in res])  # (n, 64, 64) uint8
    del res
    print(f"hashed {len(man)} in {time.time() - t0:.0f} s", flush=True)
    base = H[:, 0, :]
    cand = []
    for s in range(0, len(man), 256):
        a0 = base[s:s + 256]
        best = np.full((len(a0), len(man)), 255, dtype=np.uint16)
        bestv = np.zeros((len(a0), len(man)), dtype=np.uint8)
        for v in range(8):
            dv = POP[np.bitwise_xor(a0[:, None, :], H[None, :, v, :])].sum(2, dtype=np.uint16)
            m = dv < best
            best[m], bestv[m] = dv[m], v
        i, j = np.nonzero(best <= T_HASH)
        i = i + s
        k = i < j
        i, j = i[k], j[k]
        cand.append(np.stack([i, j, best[i - s, j], bestv[i - s, j]], 1))
    cand = np.concatenate(cand) if cand else np.zeros((0, 4), int)
    print(f"stage 1: {len(cand)} candidate pairs in {time.time() - t0:.0f} s", flush=True)
    rc = thumb_corr(T, cand)
    cand, rc = cand[rc >= T_CORR], rc[rc >= T_CORR]
    print(f"stage 1.5: {len(cand)} pairs with thumbnail correlation >= {T_CORR} in {time.time() - t0:.0f} s", flush=True)
    jobs = [(man.cache_path[i], man.cache_path[j], int(v)) for i, j, _, v in cand]
    with Pool(a.workers) as pool:
        ss = np.array(pool.map(ssim_one, jobs, chunksize=32)) if jobs else np.zeros(0)
    print(f"stage 2: SSIM on {len(jobs)} pairs, {int((ss >= T_SSIM).sum())} confirmed, {time.time() - t0:.0f} s", flush=True)
    if len(ss):
        print("thumb corr of confirmed pairs: min", float(rc[ss >= T_SSIM].min()) if (ss >= T_SSIM).any() else None,
              "| SSIM quantiles of all stage-2 pairs:", np.round(np.quantile(ss, [0.5, 0.9, 0.99, 1.0]), 3).tolist(), flush=True)
    if a.limit:
        print("timing run only: nothing written")
        return
    L, R = man.iloc[cand[:, 0]].reset_index(drop=True), man.iloc[cand[:, 1]].reset_index(drop=True)
    pairs = pd.DataFrame({"ds_a": L.dataset, "id_a": L.image_id, "split_a": L.official_split, "pid_a": L.patient_id,
                          "ds_b": R.dataset, "id_b": R.image_id, "split_b": R.official_split, "pid_b": R.patient_id,
                          "ham_phash": cand[:, 2], "variant": cand[:, 3], "thumb_corr": np.round(rc, 4), "ssim": np.round(ss, 4)})
    pairs["confirmed"] = pairs.ssim >= T_SSIM
    diffpat = pairs.pid_a.notna() & pairs.pid_b.notna() & (pairs.pid_a != pairs.pid_b)
    pairs["cross_group"] = (pairs.ds_a != pairs.ds_b) | (pairs.split_a.fillna("") != pairs.split_b.fillna("")) | diffpat
    restricted = pairs.ds_a.isin(RESTRICTED) | pairs.ds_b.isin(RESTRICTED)
    (SB / "dup").mkdir(exist_ok=True)
    pairs[~restricted].to_csv(SB / "dup" / "dup_pairs_open.csv", index=False)
    pairs[restricted].to_csv(SB / "data_restricted" / "dup_pairs_restricted.csv", index=False)
    ex = pairs[pairs.confirmed & pairs.cross_group]
    exc = pd.concat([pd.DataFrame({"dataset": ex.ds_a, "image_id": ex.id_a}), pd.DataFrame({"dataset": ex.ds_b, "image_id": ex.id_b})])
    exc = exc.drop_duplicates().assign(reason="confirmed cross-group duplicate (dup_screen.py)")
    exf = SB / "data_restricted" / "train_exclusions.csv"
    exc.to_csv(exf, index=False)
    ex_sha = hashlib.sha256(exf.read_bytes()).hexdigest()
    pairs["dsets"] = [" x ".join(sorted([x, y])) for x, y in zip(pairs.ds_a, pairs.ds_b)]
    pairs["relation"] = np.where(pairs.ds_a != pairs.ds_b, "cross-dataset",
                                 np.where(pairs.split_a.fillna("") != pairs.split_b.fillna(""), "within-dataset, cross-split",
                                          np.where(diffpat, "within-dataset, different patients", "within-dataset, same split/patient")))
    summ = pairs.groupby(["dsets", "relation", "confirmed"]).size().rename("pairs").reset_index()
    lines = ["# Duplicate screen summary (aggregates only)", "",
             f"Script `shared/scorebank/src/dup_screen.py`; {len(man)} cached crops; stage 1 pHash (8 flip/rotation variants) Hamming <= {T_HASH}; "
             f"stage 1.5 64 px thumbnail correlation >= {T_CORR}; stage 2 SSIM >= {T_SSIM} confirms. Run time {time.time() - t0:.0f} s.", "",
             f"Excluded from training and selection in every design (both images of each confirmed cross-group pair): {len(exc)} images; "
             f"by dataset: {exc.dataset.value_counts().to_dict()}. Exclusion file sha256 {ex_sha}.", "",
             "| datasets | relation | SSIM-confirmed | pairs |", "|---|---|---|---|"]
    lines += [f"| {r.dsets} | {r.relation} | {r.confirmed} | {r.pairs} |" for r in summ.itertuples()]
    (SB / "dup" / "DUP_SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
