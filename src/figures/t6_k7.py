"""T6: K7 decision table, primary cell D2-effv2s-s0, per stratum and rule, missed and referrals per 1,000 at programme prevalence 5, 10, 20 %. Reads tables/k7_benefit.csv only."""
from tabhelp import *
k = pd.read_csv(TAB / "k7_benefit.csv", dtype=str)
k = k[k.cell_id == PRIMARY_CELL]
assert not k.flag.fillna("").str.contains("not_evaluable").any(), "NE rows in the primary cell"
RULES = [("t0", "Keep t0"), ("P1_exact", "Certify (P1)"), ("P2_exact", "Certify (P2)"), ("youden", "Max-Youden"), ("default05", "Default 0.5"), ("oracle", "Oracle (non-deployable)")]
SN = {"DeepDRiD": "deepdrid", "BRSET-Canon": "brset_canon", "BRSET-Nikon": "brset_nikon", "mBRSET": "mbrset"}
PI = ["0.05", "0.1", "0.2"]
H = ["Cohort", "Rule"] + [f"{m} at {int(float(p) * 100)}%" for p in PI for m in ("missed", "referrals")] + ["Flags"]
rows = []
for sname, st in SN.items():
    for r, lab in RULES:
        c, flags = [], set()
        for pi in PI:
            row = k[(k.stratum == sname) & (k.rule == r) & (k.programme_prevalence.astype(float) == float(pi))]
            assert len(row) == 1, (sname, r, pi)
            row = row.iloc[0]
            for col in ("missed_per1000", "referrals_per1000"):
                v = row[col]; c.append(num(float(v), 1) if not isw(v) else WITHHELD)
            if isinstance(row.flag, str): flags.add(row.flag)
        rows.append([SLAB[st], lab] + c + [", ".join(sorted(flags)) if flags else ""])
write_table("t6_k7", H, rows, align="llrrrrrrl",
            note="Primary cell D2-effv2s-s0 at n*; unconditional over all draws (policy as deployed: a draw without a certificate declines and keeps t0, so Certify rows include those declines); per 1,000 screened at programme prevalence 5, 10, 20 %. The rows show a programme trade-off between missed referable patients and referrals; they are not a rule for when to certify. The 10 per 1,000 margin of the analysis plan is the authors' design choice. 'withheld' marks values suppressed by the disclosure rule (counts of 1 to 10 patients, including derived counts). extra-versus-t0 column of k7_benefit.csv is not tabulated (withheld in credentialed strata).")
