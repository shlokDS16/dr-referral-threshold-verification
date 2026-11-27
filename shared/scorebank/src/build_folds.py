"""FR score bank: frozen patient-grouped 5-fold assignment for design D4 `brset_src_cv` (BRSET only; credentialed).

Run once:  python "<PROJECT_ROOT>/shared/scorebank/src/build_folds.py"
Rule (SCOREBANK-SPEC s.2): sklearn StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=20261124), groups = patient_id,
stratum = the patient's maximum ICDR grade (stamped on every image of that patient). Within each fold's training patients,
10 % of patients (RandomState(1000 + fold), patient level) form the `select` set; the rest are `train`.
Output (git-ignored): data_restricted/folds_brset_v1.csv (image_id, patient_id, fold, select_in_fold_0..4 flags not stored;
select membership is recomputed deterministically by sb_common.assign_roles). Prints aggregates and the file sha256 only.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

sys.stdout.reconfigure(encoding="utf-8")
SB = Path(__file__).resolve().parents[1]


def main():
    d = pd.read_csv(SB / "data_restricted" / "data_index_restricted.csv", dtype=str)
    d = d[d.dataset == "brset"].reset_index(drop=True)
    g = pd.to_numeric(d.icdr_grade)
    pmax = g.groupby(d.patient_id).transform("max")
    skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=20261124)
    fold = pd.Series(-1, index=d.index)
    for f, (_, te) in enumerate(skf.split(d, pmax.astype(int), groups=d.patient_id)):
        fold.iloc[te] = f
    out = pd.DataFrame({"image_id": d.image_id, "patient_id": d.patient_id, "fold": fold})
    p = SB / "data_restricted" / "folds_brset_v1.csv"
    out.to_csv(p, index=False)
    assert (out.fold >= 0).all() and out.groupby("patient_id").fold.nunique().max() == 1
    for f in range(5):
        m = out.fold == f
        print(f"fold {f}: images {int(m.sum())}, patients {out.patient_id[m].nunique()}, referable(>=2) {int((g[m] >= 2).sum())}")
    print("sha256", hashlib.sha256(p.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
