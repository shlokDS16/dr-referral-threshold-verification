r"""F3 cross-check (FR-A-S09; DEVIATIONS D-S09-3; gate audit P4-2026-11-25 finding F3).

The planning table is a binomial projection of P(certificate) = P(k >= 29) at stated planning prevalences; it is never
"validated by" the cohorts. This script adds the cross-check that PREREG s.9 line 76 promised, done at each cohort's own
prevalence: the engine's replicate p_cert against the exact hypergeometric value P(X >= 29), X ~ Hypergeom(N, K, n)
(n patients drawn without replacement from N, of whom K are referable).

Input: runs/p4-summary/summary_planning_check.csv (local), N and K from results/p4_shared/<cell>/table1_shared.csv.
Output: tables/planning_crosscheck.csv (p_cert is a probability over draws, exempt from D-S07-14 rule 4; N and K are the
already shared Table 1 values). Imports nothing from analysis/p3.
"""
import csv, math, os
from scipy.stats import hypergeom

ROOT = r"<PROJECT_ROOT>\paperA"
K_CERT = 29


def main():
    nk = {}
    sh = os.path.join(ROOT, "results", "p4_shared")
    for cell in os.listdir(sh):
        with open(os.path.join(sh, cell, "table1_shared.csv"), encoding="utf8") as fh:
            for r in csv.DictReader(fh):
                nk[(cell, r["stratum"])] = (int(r["N_patients"]), int(r["K_referable"]))
    out, n_in, n_out_exact, n_inf = [], 0, 0, 0
    with open(os.path.join(ROOT, "runs", "p4-summary", "summary_planning_check.csv"), encoding="utf8") as fh:
        for r in csv.DictReader(fh):
            N, K = nk[(r["cell_id"], r["stratum"])]
            n = int(r["n_used"])
            exact = float(hypergeom.sf(K_CERT - 1, N, K, n))
            rep = float(r["replicate_pcert"])
            b, se_b = float(r["binomial_pcert"]), float(r["se"])
            M = round(b * (1 - b) / se_b ** 2) if 0 < b < 1 and se_b > 0 else 10000
            se = math.sqrt(max(exact * (1 - exact), 1.0 / M) / M)   # floor keeps the test finite at p = 0 or 1
            z = (rep - exact) / se
            ok = abs(z) <= 3
            informative = 0.001 < exact < 0.999
            n_in += 1
            n_out_exact += (not ok)
            n_inf += informative
            out.append(dict(cell_id=r["cell_id"], stratum=r["stratum"], n_used=n, cohort_prevalence=round(K / N, 6),
                            planning_prevalence=r["plan_pi"], binomial_projection=b, replicate_pcert=rep,
                            exact_hypergeom_pcert=exact, replicate_M=M, z_replicate_vs_exact=round(z, 3),
                            within_3se_exact=ok, informative=informative,
                            label="projection (binomial at planning prevalence) vs exact at the cohort's own prevalence"))
    path = os.path.join(ROOT, "tables", "planning_crosscheck.csv")
    with open(path, "w", encoding="utf8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(out)
    inf_out = sum(1 for o in out if o["informative"] and not o["within_3se_exact"])
    print(f"rows {n_in}; replicate outside 3 SE of exact {n_out_exact}; informative rows {n_inf}, of which outside {inf_out}")
    worst = sorted(out, key=lambda o: -abs(o["z_replicate_vs_exact"]))[:5]
    for o in worst:
        print(o["cell_id"], o["stratum"], o["n_used"], round(o["replicate_pcert"], 5), round(o["exact_hypergeom_pcert"], 5),
              o["z_replicate_vs_exact"])


if __name__ == "__main__":
    main()
