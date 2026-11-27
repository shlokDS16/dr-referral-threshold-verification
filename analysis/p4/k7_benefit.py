r"""K7 benefit table (PREREG s.9 line 75 and s.10 K7; FIGURE_PLAN_v0 item X1; FR-A-S09). Data seen: local engine files.

Reads runs/p4-<cell>/engine_<stratum>.csv (local, credentialed rows inside) at n = n* of that cell and stratum (ledger n_used
of delta_p1), aggregator max, for the rules t0, P1_exact, P2_exact, youden, default05, oracle, and writes the standardized
deployment units at programme prevalences 5, 10 and 20 %: missed referable, referrals and extra referrals versus t0 per 1,000
screened, with realized sensitivity S and specificity (unconditional: averaged over all draws, the policy as deployed).

Disclosure (OI-017; the D-S09-1 rule applied to a new table): a standardized missed rate equals 1,000 pi (1 - S), so it pins
FN = K (1 - S); referrals pin the specificity and so FP = (N - K)(1 - spec). For a credentialed stratum a row is shown only when
every count it pins (FN, TP, FP, TN) is 0 or at least 11; for Monte Carlo rules the counts are pinned only when K (1 - S) and
(N - K)(1 - spec) are exact integers (a degenerate policy). Otherwise the row's values are written "withheld". Rows of a
(cell, stratum) whose delta_p1 is flagged not_evaluable_few_certificates (D-S09-2) carry that flag for P1_exact and P2_exact.
Output: tables/k7_benefit.csv (shared). Imports nothing from analysis/p3.
"""
import csv, glob, math, os, sys

ROOT = r"<PROJECT_ROOT>\paperA"
RULES = ("t0", "P1_exact", "P2_exact", "youden", "default05", "oracle")
PIS = (("005", 0.05), ("010", 0.10), ("020", 0.20))
CRED = {"BRSET-Canon": "brset_canon", "BRSET-Nikon": "brset_nikon", "mBRSET": "mbrset", "DeepDRiD": "deepdrid"}
MC = ("P1_exact", "P2_exact")


def band(x):
    return 1 <= x <= 10


def main():
    nstar, flagged = {}, set()
    with open(os.path.join(ROOT, "tables", "summary.csv"), encoding="utf8") as fh:
        for r in csv.DictReader(fh):
            if r["key"].startswith("delta_p1.") and r["cell_id"] and r["n_used"]:
                nstar[(r["cell_id"], r["cohort"])] = int(float(r["n_used"]))
    for f in ("summary_secondary.csv",):
        with open(os.path.join(ROOT, "tables", f), encoding="utf8") as fh:
            for r in csv.DictReader(fh):
                if r["key"].startswith("delta_p1.") and r["cell_id"] and r["n_used"]:
                    nstar.setdefault((r["cell_id"], r["cohort"]), int(float(r["n_used"])))
    with open(os.path.join(ROOT, "tables", "ledger_flags.csv"), encoding="utf8") as fh:
        for r in csv.DictReader(fh):
            if r["key"].startswith("delta_p1.") and r["flag"] == "not_evaluable_few_certificates":
                p = r["key"].split(".")
                flagged.add((p[1], p[-2]))
    out, withheld = [], 0
    for d in sorted(glob.glob(os.path.join(ROOT, "runs", "p4-D[24]-*"))):
        cell = os.path.basename(d)[3:]
        if not os.path.isfile(os.path.join(d, "table1.csv")):
            continue
        with open(os.path.join(d, "table1.csv"), encoding="utf8") as fh:
            t1 = {r["stratum"]: r for r in csv.DictReader(fh)}
        for st, coh in CRED.items():
            n = nstar.get((cell, coh))
            p = os.path.join(d, f"engine_{st}.csv")
            if n is None or not os.path.isfile(p):
                continue
            N, K = int(t1[st]["N_patients"]), int(t1[st]["K_referable"])
            with open(p, encoding="utf8") as fh:
                rows = {r["rule"]: r for r in csv.DictReader(fh)
                        if r["aggregator"] == "max" and r["family"] == "primary" and int(r["n"]) == n}
            for rule in RULES:
                r = rows.get(rule)
                if r is None:
                    continue
                S, sp = float(r["S_uncond"]), float(r["specificity_uncond"])
                fn, fp = K * (1 - S), (N - K) * (1 - sp)
                hide = False
                if st != "DeepDRiD":
                    exact = lambda x: abs(x - round(x)) < 1e-6
                    for x, tot in ((fn, K), (fp, N - K)):
                        if (rule not in MC or exact(x)) and (band(round(x)) or band(tot - round(x))):
                            hide = True
                flag = "not_evaluable_few_certificates" if (rule in MC and (coh, cell.lower()) in
                                                            {(a, b) for a, b in flagged}) else ""
                for tag, pi in PIS:
                    row = dict(cell_id=cell, stratum=st, rule=rule, n=n, programme_prevalence=pi,
                               missed_per1000=r[f"missed_pi{tag}_uncond"], referrals_per1000=r[f"ref_pi{tag}_uncond"],
                               extra_vs_t0_per1000=r[f"extra_pi{tag}_uncond"], sensitivity=S, specificity=sp,
                               basis="unconditional over all draws (policy as deployed)", flag=flag)
                    if hide:
                        for k in ("missed_per1000", "referrals_per1000", "extra_vs_t0_per1000", "sensitivity", "specificity"):
                            row[k] = "withheld"
                        row["flag"] = (flag + ";" if flag else "") + "withheld_OI-017"
                        withheld += 1
                    out.append(row)
    # F-A1 (P4-fixcheck-2026-11-25): referrals minus extra_vs_t0 equals the t0 referral rate at each prevalence, and two
    # prevalences solve S(t0) and specificity(t0). So extra_vs_t0 is shown only where the t0 row of the same (cell, stratum)
    # is shown; otherwise it is withheld in every rule row (D-S09-6).
    t0_hidden = {(o["cell_id"], o["stratum"]) for o in out if o["rule"] == "t0" and o["missed_per1000"] == "withheld"}
    n_extra = 0
    for o in out:
        if (o["cell_id"], o["stratum"]) in t0_hidden and o["extra_vs_t0_per1000"] != "withheld":
            o["extra_vs_t0_per1000"] = "withheld"
            o["flag"] = (o["flag"] + ";" if o["flag"] else "") + "extra_withheld_t0_hidden_OI-017"
            n_extra += 1
    print("extra_vs_t0 withheld because the t0 row is withheld:", n_extra)
    path = os.path.join(ROOT, "tables", "k7_benefit.csv")
    with open(path, "w", encoding="utf8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(out)
    print(f"rows {len(out)}; withheld rows {withheld}; flagged rows {sum(1 for o in out if 'not_eval' in o['flag'])}")


if __name__ == "__main__":
    if "--force-superseded" not in sys.argv:
        sys.exit("superseded by analysis/p4/joint_postfix.py (FR-A-S10, D-S10-1); it writes the shared tables now")
    main()
