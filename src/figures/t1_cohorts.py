"""T1: cohort table from results/p4_shared/D2-effv2s-s0/table1_shared.csv and research/prereg/TABLE1_METADATA.json (no computed values)."""
from tabhelp import *
import json
t1 = pd.read_csv(ROOT / "results/p4_shared/D2-effv2s-s0/table1_shared.csv").set_index("stratum")
meta = json.load(open(ROOT / "research/prereg/TABLE1_METADATA.json", encoding="utf-8"))
order = {"DeepDRiD": "deepdrid", "BRSET-Canon": "brset_canon", "BRSET-Nikon": "brset_nikon", "mBRSET": "mbrset"}
H = ["Cohort", "Patients N", "Referable K", "Prevalence", "Images per patient", "Camera", "Country", "Grading scheme", "n* (graded patients)", "K5 criterion", "Leakage screen", "S(t0) [95% CI]"]
rows = []
for s in order:
    r = t1.loc[s]; m = meta[s]
    # S(t0): open stratum only. The shared file prints a value for mBRSET although the ledger withholds S(t0) of the primary cell (D-S10-1): withheld here, query to controller.
    s0 = ival(r.S_t0, r.S_t0_lo95, r.S_t0_hi95, 3) if s == "DeepDRiD" else WITHHELD
    rows.append([SLAB[order[s]], f"{int(r.N_patients):,}", f"{int(r.K_referable):,}", f"{r.prevalence:.3f}", f"{r.images_per_patient:.2f}", m["camera"], m["country"], m["grading_scheme"],
                 str(int(r.n_star)), "pass" if bool(r.K5_pass) else "fail", m["leakage_screen"], s0])
write_table("t1_cohorts", H, rows, align="lrrrrp{2.2cm}llrlp{3.6cm}p{2.2cm}",
            note="Source: results/p4_shared/D2-effv2s-s0/table1_shared.csv, research/prereg/TABLE1_METADATA.json. S(t0) shown for the open set only.")
