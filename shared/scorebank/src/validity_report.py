"""FR score bank: validity report (aggregates only) for every assembled bank file.

Run:  python "<PROJECT_ROOT>/shared/scorebank/src/validity_report.py" [--B 1000]
Writes: shared/scorebank/validity/VALIDITY.md and validity/validity_metrics.csv (aggregates; safe to commit; credentialed sets
appear only as per-set aggregate metrics).

Metrics per backbone x design x dataset x split_role (gradable-or-not is ignored; rows need an ICDR grade 0-4):
  AUC  referable (ICDR >= 2) vs not, on the continuous score (threshold-free).
  QWK  5-grade quadratic weighted kappa at the source-fitted CORAL decision (grade = number of cumulative logits > 0).
  Seed aggregation: metric per seed, then the mean over seeds; 95 % CI of that seed-mean by bootstrap with the SAME resample
  for all seeds (patient-cluster bootstrap where patient ids exist: DeepDRiD, BRSET, mBRSET; image bootstrap otherwise).
Sanity checks (stop the report with FAIL lines): rows per seed equal to cached index rows; no NaN/inf; class probabilities
sum to 1 (abs err < 1e-4); cumulative logits non-increasing in k; one ckpt_sha256 per run; known-answer check = AUC on the
select rows equals the training log's best-step val_auc (abs diff < 2e-3).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sb_common as C  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")


def fast_auc(y, s):
    n1 = y.sum()
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = pd.Series(s).rank().to_numpy()
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


SOURCE_ROLES = {"select", "internal_test"}


def metrics(g, with_qwk):
    """AUC for boundaries k = 1..4 on the score; QWK at the model's own CORAL decision only for source-side roles."""
    y = g.icdr_grade.to_numpy().astype(int)
    s = g.score.to_numpy()
    out = [fast_auc(y >= k, s) for k in range(1, 5)]
    if with_qwk:
        pred = (g[[f"logit_k{k}" for k in range(1, 5)]].to_numpy() > 0).sum(1)
        out.append(C.qwk(y, pred))
    else:
        out.append(np.nan)
    return out


def boot(sub, B, rng):
    """sub: rows of one (bank, dataset, role) with all seeds. Returns seed-mean AUC/QWK and bootstrap CIs."""
    # model unit: one run (D1/D2 seed, D4 seed x fold); out-of-fold BRSET rows pool the 5 fold models of one seed (one row per image)
    sub = sub.assign(seed=(sub.seed.astype(str) if sub.split_role.iloc[0] == "oof" else sub.run_id.astype(str)))
    seeds = sorted(sub.seed.unique())
    cl = sub.patient_id.fillna(sub.image_id).astype(str) if sub.patient_id.notna().any() else sub.image_id.astype(str)
    sub = sub.assign(_cl=cl.values)
    base = sub[sub.seed == seeds[0]]
    clusters = base._cl.unique()
    per_seed = {s: sub[sub.seed == s].set_index("image_id") for s in seeds}
    ids_by_cl = base.groupby("_cl").image_id.apply(list).to_dict()
    wq = sub.split_role.iloc[0] in SOURCE_ROLES
    pt = np.array([metrics(per_seed[s], wq) for s in seeds])
    est = pt.mean(0)
    reps = []
    for _ in range(B):
        pick = rng.choice(clusters, size=len(clusters), replace=True)
        ids = [i for c in pick for i in ids_by_cl[c]]
        reps.append(np.mean([metrics(per_seed[s].loc[ids], wq) for s in seeds], axis=0))
    reps = np.array(reps)
    with np.errstate(all="ignore"):
        lo, hi = np.nanpercentile(reps, 2.5, axis=0), np.nanpercentile(reps, 97.5, axis=0)
    r = dict(n_images=len(base), n_clusters=len(clusters), n_seeds=len(seeds), cluster_unit="patient" if sub.patient_id.notna().any() else "image",
             prevalence_ge2=float((base.icdr_grade >= 2).mean()) if sub.split_role.iloc[0] in SOURCE_ROLES else float("nan"))
    for k in range(4):
        r.update({f"auc_k{k + 1}": est[k], f"auc_k{k + 1}_lo": lo[k], f"auc_k{k + 1}_hi": hi[k],
                  f"auc_k{k + 1}_seed_median": float(np.median(pt[:, k])), f"auc_k{k + 1}_seed_min": pt[:, k].min(), f"auc_k{k + 1}_seed_max": pt[:, k].max()})
    r.update(qwk=est[4], qwk_lo=lo[4], qwk_hi=hi[4])
    return r


def sanity(bank, name, n_cached):
    fails = []
    for rid, g in bank.groupby("run_id"):
        if g.fold.iloc[0] == -1 and len(g) != n_cached:
            fails.append(f"{rid}: {len(g)} rows, expected {n_cached}")
        if g.ckpt_sha256.nunique() != 1:
            fails.append(f"{rid}: several ckpt hashes")
        if g.duplicated(["dataset", "image_id"]).any():
            fails.append(f"{rid}: duplicate image rows")
    num = bank[["score"] + [f"logit_k{k}" for k in range(1, 5)] + [f"p{k}" for k in range(5)]].to_numpy()
    if not np.isfinite(num).all():
        fails.append(f"{name}: non-finite values")
    if (np.abs(bank[[f"p{k}" for k in range(5)]].sum(1) - 1) > 1e-4).any():
        fails.append(f"{name}: probabilities do not sum to 1")
    lg = bank[[f"logit_k{k}" for k in range(1, 5)]].to_numpy()
    if (np.diff(lg, axis=1) > 1e-6).any():
        fails.append(f"{name}: cumulative logits increase in k")
    return fails


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=2000)
    a = ap.parse_args()
    rng = np.random.default_rng(20261124)
    idx = C.load_index()
    n_cached = int((idx.ok == "1").sum())
    n_index = json.loads((C.SB / "data_index_summary.json").read_text(encoding="utf-8"))["_meta"]["total_images"]
    fails = [] if n_cached == n_index else [f"{n_index - n_cached} indexed images have no crop (cache failures)"]
    rows, known = [], []
    for f in sorted((C.SB / "scores").glob("*.parquet")):
        name = f.stem
        o = pd.read_parquet(f)
        r = pd.read_parquet(C.SB / "data_restricted" / "scores" / f.name)
        bank = pd.concat([o, r], ignore_index=True)
        fails += sanity(bank, name, n_cached)
        for run_id, g in bank.groupby("run_id"):
            m = pd.read_csv(C.SB / "runs" / run_id / "metrics.csv")
            v = float(m.loc[m.is_best == 1, "val_auc_k2"].iloc[-1])
            sel = g[(g.split_role == "select") & g.icdr_grade.notna() & ~g.train_excluded]
            got = fast_auc(sel.icdr_grade.to_numpy() >= 2, sel.score.to_numpy())
            known.append(dict(run_id=run_id, train_log_val_auc=v, bank_select_auc=got, abs_diff=abs(v - got)))
            if abs(v - got) > 2e-3:
                fails.append(f"{run_id}: known-answer check failed ({v:.4f} vs {got:.4f})")
        g2 = bank[bank.icdr_grade.notna()]
        for (ds, role), sub in g2.groupby(["dataset", "split_role"]):
            if role == "train" or (role == "select" and sub.fold.iloc[0] != -1):
                continue
            res = boot(sub, a.B, rng)
            bb, design = name.split("__")
            rows.append(dict(backbone=bb, design=design, dataset=ds, split_role=role, **res))
            print(f"{name} {ds} {role}: AUC(>=2) {res['auc_k2']:.3f} [{res['auc_k2_lo']:.3f}, {res['auc_k2_hi']:.3f}]", flush=True)
    out = C.SB / "validity"
    out.mkdir(exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "validity_metrics.csv", index=False, float_format="%.4f")
    pd.DataFrame(known).to_csv(out / "known_answer_check.csv", index=False, float_format="%.5f")
    lines = ["# Score-bank validity report", "", f"Written by `shared/scorebank/src/validity_report.py` (B = {a.B}, rng seed 20261124).",
             "AUC: ICDR >= 2 vs < 2 on the continuous score. QWK: 5 grades at the source-fitted CORAL decision. Mean over seeds;",
             "95 % CI by patient-cluster bootstrap (DeepDRiD, BRSET, mBRSET) or image bootstrap (other sets), same resample for all seeds.",
             "", "## Sanity checks", ""]
    lines += [f"- FAIL {x}" for x in fails] or ["- PASS: row counts, finite values, probabilities sum to 1, monotone cumulative logits, one hash per run, known-answer check."]
    lines += ["", "## Metrics", "", "QWK is shown only for source-side roles (select, internal_test); external and out-of-fold sets carry AUC only (SCOREBANK-SPEC s.1).", "",
              "| backbone | design | dataset | role | images | clusters | seeds | prev >=2 | AUC k1 | AUC k2 (referable) [95% CI] | AUC k3 | AUC k4 | QWK (source only) |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    f3 = lambda v: "n/a" if not np.isfinite(v) else f"{v:.3f}"
    for r in rows:
        q = f"{f3(r['qwk'])} [{f3(r['qwk_lo'])}, {f3(r['qwk_hi'])}]" if np.isfinite(r["qwk"]) else "not reported"
        lines.append(f"| {r['backbone']} | {r['design']} | {r['dataset']} | {r['split_role']} | {r['n_images']} | {r['n_clusters']} | {r['n_seeds']} | "
                     f"{f3(r['prevalence_ge2'])} | {f3(r['auc_k1'])} | {f3(r['auc_k2'])} [{f3(r['auc_k2_lo'])}, {f3(r['auc_k2_hi'])}] | {f3(r['auc_k3'])} | {f3(r['auc_k4'])} | {q} |")
    (out / "VALIDITY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("FAILS:", len(fails))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
