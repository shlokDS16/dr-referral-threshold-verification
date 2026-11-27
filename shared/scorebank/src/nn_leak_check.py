"""FR score bank: embedding nearest-neighbour leakage check (a sanity check after the duplicate screen, not a pipeline step).
For each evaluation set, the cosine similarity of every image's penultimate embedding to its nearest TRAINING image (design train
rows, train_excluded removed) under one embedded run. A set whose similarities sit far above the others would suggest hidden
near-duplicates that the pHash/SSIM screen missed. Open sets only (the restricted embeddings stay local).

Run: python ".../shared/scorebank/src/nn_leak_check.py" --run-id convnext_tiny__pooled_public__s0
Output: validity/nn_leak_check__<run_id>.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SB = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    a = ap.parse_args()
    # allow_pickle: the keys array is an object array written by this project's own score_bank.py (trusted local file)
    e = np.load(SB / "runs" / a.run_id / "emb_open.npz", allow_pickle=True)
    k = pd.DataFrame(e["keys"], columns=["dataset", "image_id"])
    H = e["h"].astype(np.float32)
    H /= np.linalg.norm(H, axis=1, keepdims=True)
    s = pd.read_parquet(SB / "runs" / a.run_id / "scores_open.parquet")[["dataset", "image_id", "split_role", "train_excluded"]]
    k = k.merge(s, on=["dataset", "image_id"], how="left")
    tr = ((k.split_role == "train") & ~k.train_excluded.astype(bool)).to_numpy()
    rows = []
    for (ds, role), g in k[~tr & k.split_role.isin(["select", "internal_test", "external"])].groupby(["dataset", "split_role"]):
        v = (H[g.index.to_numpy()] @ H[tr].T).max(1)
        q = np.quantile(v, [0.5, 0.9, 0.99, 1.0])
        rows.append(dict(run_id=a.run_id, dataset=ds, split_role=role, n=len(v), n_train_ref=int(tr.sum()), cos_p50=q[0], cos_p90=q[1],
                         cos_p99=q[2], cos_max=q[3], n_cos_ge_0_99=int((v >= 0.99).sum())))
    out = pd.DataFrame(rows).round(4)
    (SB / "validity").mkdir(exist_ok=True)
    out.to_csv(SB / "validity" / f"nn_leak_check__{a.run_id}.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
