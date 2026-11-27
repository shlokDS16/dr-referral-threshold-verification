"""T7: worked deployment example for one clinic, using only shown values (DeepDRiD, primary cell D2-effv2s-s0, programme prevalence 10 %)."""
from tabhelp import *
L = Ledger(); fl = flagged_keys()
k = pd.read_csv(TAB / "k7_benefit.csv", dtype=str); k = k[(k.cell_id == PRIMARY_CELL) & (k.stratum == "DeepDRiD") & (k.programme_prevalence.astype(float) == 0.10)]
kk = lambda rule, col: k[k.rule == rule].iloc[0][col]
def led(q, suf="nstar"):
    key = "delta_p1.deepdrid.d2.effv2s.primary.nstar" if q == "delta_p1" else pkey(q, "deepdrid", suf)
    assert key not in fl; return ledger_row(L, key)
n = led("n_star", "cell"); pc = led("p_cert"); d1 = led("delta_p1"); d2 = led("delta_p2")
src = lambda s: s
rows = [
 ["1", "Graded patients to label at the clinic (n*)", num(n[0], 0), "ledger n_star, DeepDRiD, primary cell"],
 ["2", "Probability that the labels allow a certificate (p_cert)", num(pc[0], 3), "ledger p_cert, DeepDRiD, primary cell"],
 ["3", "Decision: certificate issued (k >= 29 referable patients among n*) means keep t0 if verified, else certify a lower threshold; otherwise decline and keep t0", "see Table 2", "PREREG s.2"],
 ["4", "Extra referrals per 1,000 screened, certify (P1) versus keep t0, 95% interval", ival(*d1, 1), "ledger delta_p1, DeepDRiD, primary cell"],
 ["5", "Referrals per 1,000 at programme prevalence 10%: keep t0", num(float(kk("t0", "referrals_per1000")), 1), "k7_benefit.csv, DeepDRiD, t0, 0.10"],
 ["6", "Referrals per 1,000 at programme prevalence 10%: certify (P1)", num(float(kk("P1_exact", "referrals_per1000")), 1), "k7_benefit.csv, DeepDRiD, P1_exact, 0.10"],
 ["7", "Missed referable per 1,000 at programme prevalence 10%: keep t0", num(float(kk("t0", "missed_per1000")), 1), "k7_benefit.csv, DeepDRiD, t0, 0.10"],
 ["8", "Missed referable per 1,000 at programme prevalence 10%: certify (P1)", num(float(kk("P1_exact", "missed_per1000")), 1), "k7_benefit.csv, DeepDRiD, P1_exact, 0.10"],
]
write_table("t7_worked", ["Step", "Quantity", "Value", "Source row"], rows, align="rp{8cm}rp{5cm}",
            note="DeepDRiD is the only stratum whose needed rows are all shown (credentialed rows are withheld under OI-017/OI-022). Illustrative clinic: values are those of the DeepDRiD cohort.")
