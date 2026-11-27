"""FR score bank: build the per-image data index (one row per colour fundus image) across the open and credentialed sets.

Run (Git Bash or PowerShell; pandas lives in the user site, so no -I):
    python "<PROJECT_ROOT>/shared/scorebank/src/build_data_index.py"

Outputs (all written by this script; nothing else writes them):
    shared/scorebank/data_index.csv                         open sets only (committed)
    shared/scorebank/data_restricted/data_index_restricted.csv   BRSET 1.0.2 + mBRSET 1.0 rows (git-ignored, local only, PhysioNet DUA)
    shared/scorebank/data_restricted/clinical_side_table.csv     BRSET/mBRSET clinical variables (git-ignored, local only)
    shared/scorebank/data_index_summary.json                aggregate counts only (committed; safe for conversation)

Rules (STATUS.md, npj boundary): ONE ICDR labelling per site. SDRG / AAO / multi-scheme columns are never read into the index.
Credentialed rows never printed; only aggregates go to stdout and the summary.

Grade conventions (from each source's own documentation, read 2026-11-24):
  DeepDRiD  left/right_eye_DR_Level 0-4, 5 = ungradable (Readme.docx); Overall quality 1 = good enough for diagnosis.
            Online-Challenge test labels: Challenge1_labels.xlsx (DR_Levels), quality from Challenge2_labels.xlsx.
  IDRiD     'Retinopathy grade' 0-4 (CSV col 2); no patient, eye or quality field.
  APTOS     'diagnosis' 0-4 (Kaggle mirror mariaherrerot/aptos2019, official re-split of that mirror).
  DDR       DR_grading/{train,valid,test}.txt '<file> <grade>', 0-4, 5 = ungradable (Li et al. 2019).
  SUSTech   drLabels.csv col 3 (ICDR 0-5, 5 = laser spots or scars); code-5 images take the ICDR value from
            c5_DR_reclassified.csv col 2 (same ICDR labelling, README), with laser_treated = 1.
  BRSET     DR_ICDR 0-4; quality Adequate/Inadequate; exam_eye 1/2 (1 = right, 2 = left per the PhysioNet page; recorded raw too).
  mBRSET    final_icdr 0-4 (missing = not graded); final_quality yes/no; laterality left/right.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

OPEN = Path(r"<HOME>\Downloads\Patent and research paper on diabetic retinopathy\results\data\raw\open")
RESTR = Path(r"<HOME>\Downloads\Patent and research paper on diabetic retinopathy\data_restricted")
OUT = Path(__file__).resolve().parents[1]
COLS = ["dataset", "image_id", "path", "patient_id", "eye", "icdr_grade", "grade_native", "gradable", "quality_raw",
        "camera", "country", "official_split", "laser_treated", "exists", "note"]


def frame(rows):
    d = pd.DataFrame(rows)
    for c in COLS:
        if c not in d:
            d[c] = pd.NA
    return d[COLS]


def deepdrid():
    base = OPEN / "deepdrid" / "regular_fundus_images"
    rows = []
    for split in ("training", "validation"):
        d = pd.read_csv(base / f"regular-fundus-{split}" / f"regular-fundus-{split}.csv", dtype=str)
        s = pd.read_csv(base / f"regular-fundus-{split}" / f"regular-fundus-source-{split}.csv", dtype=str)
        src = dict(zip(s.image_id, s.Source))
        for r in d.itertuples(index=False):
            iid = r.image_id
            eye_id = "L" if "_l" in iid else "R"
            # the label column the source filled is authoritative; 11 training ids name the other eye (recorded in note)
            eye = "L" if isinstance(r.left_eye_DR_Level, str) else "R"
            g = int(float(r.left_eye_DR_Level if eye == "L" else r.right_eye_DR_Level))
            note = pd.NA if eye == eye_id else f"image_id names eye {eye_id}; label in {eye} column"
            p = base / f"regular-fundus-{split}" / "Images" / str(r.patient_id) / f"{iid}.jpg"
            rows.append(dict(dataset="deepdrid", image_id=iid, path=str(p), patient_id=f"deepdrid_{r.patient_id}", eye=eye,
                             icdr_grade=g if g <= 4 else pd.NA, grade_native=g, gradable=(r[3] == "1") and g <= 4,
                             quality_raw=r[3], camera=f"source:{src.get(iid, 'NA')}", country="China",
                             official_split="train" if split == "training" else "valid", note=note))
    ev = base / "Online-Challenge1&2-Evaluation"
    lab = pd.read_excel(ev / "Challenge1_labels.xlsx", dtype=str)
    q = pd.read_excel(ev / "Challenge2_labels.xlsx", dtype=str)
    qd = dict(zip(q.image_id, q["Overall quality"]))
    for r in lab.itertuples(index=False):
        iid, g = r.image_id, int(float(r.DR_Levels))
        pid = iid.split("_")[0]
        eye = "L" if "_l" in iid else "R"
        p = ev / "Images" / pid / f"{iid}.jpg"
        rows.append(dict(dataset="deepdrid", image_id=iid, path=str(p), patient_id=f"deepdrid_{pid}", eye=eye,
                         icdr_grade=g if g <= 4 else pd.NA, grade_native=g, gradable=(qd.get(iid) == "1") and g <= 4,
                         quality_raw=qd.get(iid, pd.NA), camera="source:NA", country="China", official_split="test"))
    return rows


def idrid():
    base = OPEN / "idrid" / "B. Disease Grading"
    rows = []
    for split, csvn, folder in (("train", "a. IDRiD_Disease Grading_Training Labels.csv", "a. Training Set"),
                                ("test", "b. IDRiD_Disease Grading_Testing Labels.csv", "b. Testing Set")):
        d = pd.read_csv(base / "2. Groundtruths" / csvn, dtype=str).iloc[:, :2].dropna()
        d.columns = ["img", "g"]
        for r in d.itertuples(index=False):
            g = int(r.g)
            rows.append(dict(dataset="idrid", image_id=r.img if split == "train" else f"test_{r.img}", path=str(base / "1. Original Images" / folder / f"{r.img}.jpg"),
                             patient_id=pd.NA, eye=pd.NA, icdr_grade=g, grade_native=g, gradable=True, quality_raw=pd.NA,
                             camera="Kowa VX-10alpha (per IDRiD data paper)", country="India", official_split=split))
    return rows


def aptos():
    base = OPEN / "aptos2019"
    rows = []
    for split, csvn, folder in (("train", "train_1.csv", "train_images/train_images"), ("valid", "valid.csv", "val_images/val_images"),
                                ("test", "test.csv", "test_images/test_images")):
        d = pd.read_csv(base / csvn, dtype=str)
        for r in d.itertuples(index=False):
            g = int(r.diagnosis)
            rows.append(dict(dataset="aptos2019", image_id=r.id_code, path=str(base / folder / f"{r.id_code}.png"),
                             patient_id=pd.NA, eye=pd.NA, icdr_grade=g, grade_native=g, gradable=True, quality_raw=pd.NA,
                             camera="NA (multiple, undocumented)", country="India", official_split=split))
    return rows


def ddr():
    base = OPEN / "ddr" / "extracted" / "DDR-dataset" / "DR_grading"
    rows = []
    for split in ("train", "valid", "test"):
        for line in (base / f"{split}.txt").read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            f, g = line.split()
            g = int(g)
            rows.append(dict(dataset="ddr", image_id=f.rsplit(".", 1)[0], path=str(base / split / f), patient_id=pd.NA, eye=pd.NA,
                             icdr_grade=g if g <= 4 else pd.NA, grade_native=g, gradable=g <= 4, quality_raw=pd.NA,
                             camera="NA (multiple, undocumented per image)", country="China", official_split=split))
    return rows


def sustech():
    base = OPEN / "sustech_sysu" / "extracted" / "originalImages"
    d = pd.read_csv(base / "drLabels.csv", dtype=str).iloc[:, :3]  # file, eye, ICDR only: AAO/SDRG never read into the index
    d.columns = ["img", "eye", "icdr"]
    c5 = pd.read_csv(base / "c5_DR_reclassified.csv", dtype=str).iloc[:, :2]
    c5.columns = ["img", "icdr"]
    c5d = dict(zip(c5.img, c5.icdr))
    rows = []
    for r in d.itertuples(index=False):
        g0 = int(r.icdr)
        laser = g0 == 5
        g = int(c5d[r.img]) if laser else g0
        rows.append(dict(dataset="sustech_sysu", image_id=r.img.rsplit(".", 1)[0], path=str(base / r.img), patient_id=pd.NA,
                         eye="L" if r.eye == "0" else "R", icdr_grade=g, grade_native=g0, gradable=True, quality_raw=pd.NA,
                         camera="NA (not in label file)", country="China", official_split="none", laser_treated=int(laser)))
    return rows


def brset():
    base = RESTR / "brazilian-ophthalmological" / "1.0.2"
    d = pd.read_csv(base / "label_brset.csv", dtype=str)
    rows = []
    for r in d.itertuples(index=False):
        g = int(r.DR_ICDR)
        rows.append(dict(dataset="brset", image_id=r.image_id, path=str(base / "fundus_photos" / f"{r.image_id}.jpg"),
                         patient_id=f"brset_{r.patient_id}", eye={"1": "R", "2": "L"}.get(r.exam_eye, pd.NA), icdr_grade=g,
                         grade_native=g, gradable=r.quality == "Adequate", quality_raw=r.quality, camera=r.camera,
                         country=r.nationality, official_split="none"))
    side = d[["image_id", "patient_id", "patient_age", "patient_sex", "comorbidities", "diabetes_time_y", "insulin", "diabetes",
              "exam_eye", "macular_edema", "focus", "illumination", "image_field", "artifacts"]].copy()
    side.insert(0, "dataset", "brset")
    return rows, side


def mbrset():
    base = RESTR / "mbrset" / "1.0"
    d = pd.read_csv(base / "labels_mbrset.csv", dtype=str)
    rows = []
    for r in d.itertuples(index=False):
        g = pd.NA if pd.isna(r.final_icdr) else int(float(r.final_icdr))
        rows.append(dict(dataset="mbrset", image_id=r.file.rsplit(".", 1)[0], path=str(base / "images" / r.file),
                         patient_id=f"mbrset_{r.patient}", eye={"left": "L", "right": "R"}.get(r.laterality, pd.NA),
                         icdr_grade=g, grade_native=g, gradable=(r.final_quality == "yes") and not pd.isna(g),
                         quality_raw=r.final_quality, camera="portable (device not in labels)", country="Brazil",
                         official_split="none"))
    keep = [c for c in d.columns if c not in ("final_icdr", "final_quality", "laterality")]
    side = d[keep].rename(columns={"file": "image_id", "patient": "patient_id"}).copy()
    side["image_id"] = side["image_id"].str.rsplit(".", n=1).str[0]
    side.insert(0, "dataset", "mbrset")
    return rows, side


def summarise(d):
    out = {}
    for ds, g in d.groupby("dataset"):
        out[ds] = dict(
            images=int(len(g)), files_exist=int(g["exists"].sum()),
            patients=None if g.patient_id.isna().all() else int(g.patient_id.nunique()),
            icdr_counts={str(k): int(v) for k, v in g.icdr_grade.value_counts(dropna=False).sort_index().items()},
            referable_ge2=int((g.icdr_grade.astype("Float64") >= 2).sum()),
            gradable=int(g.gradable.fillna(False).astype(bool).sum()),
            eye={str(k): int(v) for k, v in g.eye.value_counts(dropna=False).items()},
            camera={str(k): int(v) for k, v in g.camera.value_counts(dropna=False).items()},
            official_split={str(k): int(v) for k, v in g.official_split.value_counts(dropna=False).items()},
            laser_treated=int(pd.to_numeric(g.laser_treated, errors="coerce").fillna(0).sum()),
            duplicate_image_ids=int(g.image_id.duplicated().sum()),
        )
    return out


def main():
    open_rows = deepdrid() + idrid() + aptos() + ddr() + sustech()
    b_rows, b_side = brset()
    m_rows, m_side = mbrset()
    do, dr = frame(open_rows), frame(b_rows + m_rows)
    for d in (do, dr):
        d["exists"] = [Path(p).is_file() for p in d.path]
        d["icdr_grade"] = d["icdr_grade"].astype("Int64")
        d["grade_native"] = d["grade_native"].astype("Int64")
        d["laser_treated"] = pd.to_numeric(d["laser_treated"], errors="coerce").fillna(0).astype(int)
    (OUT / "data_restricted").mkdir(exist_ok=True)
    do.to_csv(OUT / "data_index.csv", index=False)
    dr.to_csv(OUT / "data_restricted" / "data_index_restricted.csv", index=False)
    pd.concat([b_side, m_side], ignore_index=True).to_csv(OUT / "data_restricted" / "clinical_side_table.csv", index=False)
    summ = summarise(pd.concat([do, dr], ignore_index=True))
    summ["_meta"] = dict(script="shared/scorebank/src/build_data_index.py", total_images=int(len(do) + len(dr)),
                         open_images=int(len(do)), credentialed_images=int(len(dr)),
                         note="aggregate counts only; credentialed rows are in data_restricted/ (git-ignored)")
    (OUT / "data_index_summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    for ds, s in summ.items():
        if ds != "_meta":
            print(ds, "images", s["images"], "exist", s["files_exist"], "patients", s["patients"], "icdr", s["icdr_counts"],
                  "gradable", s["gradable"], "splits", s["official_split"], "dup_ids", s["duplicate_image_ids"])
    print(summ["_meta"])


if __name__ == "__main__":
    main()
