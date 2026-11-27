"""FR score bank: score every cached image with one finished run (EMA fp16 best.safetensors, no augmentation, no TTA), then
assemble bank files, the run table and the manifest. SCOREBANK-SPEC s.5, 9.

Score one run:  python ".../shared/scorebank/src/score_bank.py" --run-id convnext_tiny__pooled_public__s0 [--embed]
Assemble:       python ".../shared/scorebank/src/score_bank.py" --assemble
Per-run outputs: runs/<run_id>/scores_open.parquet; data_restricted/runs/<run_id>/scores_restricted.parquet (git-ignored).
  D4 (cv) rule: from each fold model the held-out fold's BRSET rows (oof = True), the fold's BRSET select rows (source
  validation, split_role = select) and all non-BRSET rows are written; in-fold training rows are not.
--embed (seed-0 D2 runs): penultimate vector h (fp16) for every image, and a 64-dim PCA fitted on the design's TRAIN rows only
  (parameters saved): runs/<run_id>/emb_open.npz, data_restricted/runs/<run_id>/emb_restricted.npz, runs/<run_id>/pca64.npz.
Assembled: scores/<backbone>__<design>.parquet (open, committed) and data_restricted/scores/<backbone>__<design>.parquet;
  runs/RUN_TABLE.csv; BANK_MANIFEST.json (sha256 of every score file and checkpoint, for the lanes' preregistrations).
Columns: dataset, image_id, patient_id, eye, camera, country, icdr_grade, grade_native, gradable, has_label, laser_treated,
  official_split, train_excluded, design, split_role, fold, oof, backbone, seed, run_id, score, logit_k1..logit_k4, p0..p4, p_ref,
  ckpt_sha256.
Definitions: score s = w.h (the shared CORAL latent). logit_k = s + b_k = s - t_k is the logit of P(grade >= k), with learned
  cut-points t_1 < t_2 < t_3 < t_4 (stored per run in RUN_TABLE). p_ref = P(grade >= 2) = sigmoid(logit_k2).
  p0 = 1 - P(>=1), pk = P(>=k) - P(>=k+1), p4 = P(>=4). Nothing is fitted on any target.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sb_common as C  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
RESTRICTED = {"brset", "mbrset"}
KEEP = ["dataset", "image_id", "patient_id", "eye", "camera", "country", "icdr_grade", "grade_native", "gradable", "laser_treated",
        "official_split", "train_excluded"]


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


@torch.no_grad()
def score_run(run_id, embed=False, workers=4):
    cfg = C.load_cfg()
    rd = C.SB / "runs" / run_id
    done = json.loads((rd / "done.json").read_text(encoding="utf-8"))
    meta = json.loads((rd / "meta.json").read_text(encoding="utf-8"))
    bb, design, seed, fold = meta["backbone"], meta["design"], meta["seed"], meta["fold"]
    bcfg, dcfg = dict(cfg["backbones"][bb]), cfg["designs"][design]
    if sha256(rd / "best.safetensors") != done["best_sha256"]:
        raise RuntimeError("checkpoint hash differs from done.json")
    d = C.load_index()
    roles = C.assign_roles(d, dcfg, fold)
    d = d.assign(split_role=roles.values)
    d = d[d.ok == "1"].reset_index(drop=True)
    is_cv = "cv" in dcfg
    if is_cv:
        # held-out fold (oof) and the fold's source-validation patients (select; used for early stopping only, never for
        # gradients) are written; in-fold training rows are not (Lane A request 5, red-team M5)
        d = d[(d.dataset != dcfg["cv"]["dataset"]) | d.split_role.isin(["oof", "select"])].reset_index(drop=True)
    model, _ = C.build_grader(bcfg, [0.0] * 4, load_weights=False)
    sd = load_file(str(rd / "best.safetensors"))
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in sd.items()})
    dev = torch.device("cuda")
    model.to(dev).eval()
    b = model.head.biases().detach().cpu().numpy()
    dl = torch.utils.data.DataLoader(C.CacheDS(d, bcfg["img"], train=False), batch_size=bcfg.get("eval_batch", 64), shuffle=False,
                                     num_workers=workers, pin_memory=True)
    zs, hs = [], []
    for x, _, _ in dl:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = model.trunk(C.prep(x, dev))
        z = model.head.fc(h.float()).squeeze(1)
        zs.append(z.float().cpu())
        if embed:
            hs.append(h.float().cpu().half())
    z = torch.cat(zs)
    lg = z[:, None] + torch.tensor(b)[None, :]
    p = C.coral_probs(lg).numpy()
    out = d[KEEP + ["split_role"]].copy()
    out["has_label"] = out.icdr_grade.notna()
    out["design"], out["fold"], out["oof"] = design, (-1 if fold is None else fold), out.split_role.eq("oof")
    out["backbone"], out["seed"], out["run_id"] = bb, seed, run_id
    out["score"] = z.numpy()
    for k in range(4):
        out[f"logit_k{k + 1}"] = lg[:, k].numpy()
    for k in range(5):
        out[f"p{k}"] = p[:, k]
    out["p_ref"] = 1.0 / (1.0 + np.exp(-out["logit_k2"].to_numpy()))
    out["ckpt_sha256"] = done["best_sha256"]
    num = out[["score", "p_ref"] + [f"p{k}" for k in range(5)]].to_numpy()
    if not np.isfinite(num).all():
        raise RuntimeError("non-finite outputs")
    mo = ~out.dataset.isin(RESTRICTED)
    rr = C.SB / "data_restricted" / "runs" / run_id
    rr.mkdir(parents=True, exist_ok=True)
    out[mo].to_parquet(rd / "scores_open.parquet", index=False)
    out[~mo].to_parquet(rr / "scores_restricted.parquet", index=False)
    info = dict(run_id=run_id, n_open=int(mo.sum()), n_restricted=int((~mo).sum()), biases_b=[float(v) for v in b],
                cutpoints_t=[float(-v) for v in b], ckpt_sha256=done["best_sha256"],
                scores_open_sha256=sha256(rd / "scores_open.parquet"), scores_restricted_sha256=sha256(rr / "scores_restricted.parquet"))
    if embed:
        H = torch.cat(hs).float().numpy()
        trm = (out.split_role == "train").to_numpy() & ~out.train_excluded.to_numpy()
        mu = H[trm].mean(0)
        _, sv, vt = np.linalg.svd(H[trm] - mu, full_matrices=False)
        comp = vt[:64]
        P = (H - mu) @ comp.T
        np.savez(rd / "pca64.npz", mean=mu, components=comp, singular_values=sv[:64], fitted_on="design train rows only", n_fit=int(trm.sum()))
        keys = out[["dataset", "image_id"]].astype(str).to_numpy()
        np.savez_compressed(rd / "emb_open.npz", keys=keys[mo.to_numpy()], h=H[mo.to_numpy()].astype(np.float16), pca64=P[mo.to_numpy()].astype(np.float32))
        np.savez_compressed(rr / "emb_restricted.npz", keys=keys[~mo.to_numpy()], h=H[~mo.to_numpy()].astype(np.float16),
                            pca64=P[~mo.to_numpy()].astype(np.float32))
        info["embeddings"] = dict(dim=int(H.shape[1]), pca_fit_rows=int(trm.sum()))
    (rd / "scored.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(f"scored {run_id}: open {info['n_open']}, restricted {info['n_restricted']}", flush=True)


def assemble():
    groups, table = {}, []
    for sj in sorted((C.SB / "runs").glob("*/scored.json")):
        run_id = sj.parent.name
        info = json.loads(sj.read_text(encoding="utf-8"))
        meta = json.loads((sj.parent / "meta.json").read_text(encoding="utf-8"))
        done = json.loads((sj.parent / "done.json").read_text(encoding="utf-8"))
        groups.setdefault((meta["backbone"], meta["design"]), []).append(run_id)
        table.append(dict(run_id=run_id, design=meta["design"], backbone=meta["backbone"], seed=meta["seed"], fold=meta["fold"],
                          lr=meta["lr"], input_px=meta["img"], eff_batch=meta["eff_batch"], best_epoch=done["best_epoch"],
                          best_m_sel=done["best_m_sel"], peak_vram_gb=done.get("peak_vram_gb"),
                          **{f"t{k + 1}": info["cutpoints_t"][k] for k in range(4)},
                          **{f"pi_src_k{k + 1}": meta["pi_src"][k] for k in range(4)}, **{f"pi_eff_k{k + 1}": meta["pi_eff"][k] for k in range(4)},
                          ckpt_sha256=info["ckpt_sha256"], cfg_md5=meta["cfg_md5"], torch=meta["torch"], timm=meta.get("timm"), python=meta["python"]))
    (C.SB / "scores").mkdir(exist_ok=True)
    (C.SB / "data_restricted" / "scores").mkdir(parents=True, exist_ok=True)
    man = {"files": {}, "runs": {r["run_id"]: r["ckpt_sha256"] for r in table}}
    for (bb, design), runs in sorted(groups.items()):
        o = pd.concat([pd.read_parquet(C.SB / "runs" / r / "scores_open.parquet") for r in runs], ignore_index=True)
        rr = pd.concat([pd.read_parquet(C.SB / "data_restricted" / "runs" / r / "scores_restricted.parquet") for r in runs], ignore_index=True)
        fo, fr = C.SB / "scores" / f"{bb}__{design}.parquet", C.SB / "data_restricted" / "scores" / f"{bb}__{design}.parquet"
        o.to_parquet(fo, index=False)
        rr.to_parquet(fr, index=False)
        man["files"][f"scores/{fo.name}"] = sha256(fo)
        man["files"][f"data_restricted/scores/{fr.name}"] = sha256(fr)
        print(f"bank {bb}__{design}: runs {len(runs)}, open rows {len(o)}, restricted rows {len(rr)}")
    pd.DataFrame(table).to_csv(C.SB / "runs" / "RUN_TABLE.csv", index=False)
    man["run_table_sha256"] = sha256(C.SB / "runs" / "RUN_TABLE.csv")
    (C.SB / "BANK_MANIFEST.json").write_text(json.dumps(man, indent=1), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id")
    ap.add_argument("--embed", action="store_true")
    ap.add_argument("--assemble", action="store_true")
    a = ap.parse_args()
    if a.run_id:
        score_run(a.run_id, embed=a.embed)
    if a.assemble:
        assemble()


if __name__ == "__main__":
    main()
