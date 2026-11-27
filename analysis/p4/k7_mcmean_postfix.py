r"""FR-A-S18, D-S18-1 (panel P7 finding F1): extra disclosure post-filter on tables\k7_benefit.csv, run AFTER joint_postfix.py.

Why: in BRSET-Canon, BRSET-Nikon and mBRSET the Certify (P1) and Certify (P2) rows give missed referable patients per 1,000 at
three programme prevalences. Divided by the prevalence and multiplied by the stratum's shown referable count, each implies the
Monte Carlo mean number of missed referable patients in the stratum, and that mean lies in the 1-10 band (checked locally,
flags only). Because P1 keeps t0 in most draws, the mean approaches the withheld t0 missed count (OI-017/OI-022). The Referred
cells at three prevalences are linear in prevalence and return the sensitivity, so they are withheld too (complementary
suppression). Rule: for those strata and rules, in every cell_id, the five value columns become 'withheld'.
Prints only row counts. Idempotent."""
import csv, pathlib

A = pathlib.Path(__file__).resolve().parents[2]
P = A / "tables" / "k7_benefit.csv"
CRED = {"BRSET-Canon", "BRSET-Nikon", "mBRSET"}
RULES = {"P1_exact", "P2_exact"}
COLS = ["missed_per1000", "referrals_per1000", "extra_vs_t0_per1000", "sensitivity", "specificity"]
FLAG = "withheld_D-S18-1_mcmean"

with open(P, newline="", encoding="utf-8") as f:
    rd = csv.DictReader(f)
    fields, rows = rd.fieldnames, list(rd)
n = 0
for r in rows:
    if r["stratum"] in CRED and r["rule"] in RULES:
        if any(r[c] != "withheld" for c in COLS):
            n += 1
        for c in COLS:
            r[c] = "withheld"
        fl = [x for x in (r.get("flag") or "").split(";") if x]
        if FLAG not in fl:
            fl.append(FLAG)
        r["flag"] = ";".join(fl)
with open(P, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    w.writerows(rows)
print("rows newly withheld:", n, "of", len(rows))
