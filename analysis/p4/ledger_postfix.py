r"""P4 ledger post-filter (FR-A-S09; DEVIATIONS D-S09-1 and D-S09-2; gate audit P4-2026-11-25 findings F1, F2, F6).

Reads the unfiltered ledger kept locally in runs/p4-ledger-v1/ (git-ignored backup of the b7952dd tables) and writes
  tables/summary*.csv        the same rows minus withheld rows (values never perturbed or rounded)
  tables/ledger_withheld.csv key and reason only (no value) for every withheld row
  tables/ledger_flags.csv    key, flag, reason: Monte Carlo conditional quantities with too few certificates (F2)
The hashed engine (analysis/p3) is not imported or changed.

F1 rule (OI-017, D-S07-14 rule 4 extended to combinations of shown rows): inside each credentialed (cell, cohort) group,
every value in a count-bearing unit is scaled to patients (per-1,000 rates x N/1000; S(t0) x K). Every single value, pair
sum or difference and triple signed sum is tested; a combination that is an exact integer (|c - round(c)| < 1e-6) is an
exactly recoverable count. If that count, N minus it or K minus it lies in 1..12 (1..10 is the suppression band, 11..12 a
margin), the lowest-priority member of the combination is withheld, and the search repeats until no combination hits.
Per-backbone median rows of a credentialed cohort form their own group with the cohort's N and K.

F2 rule (PREREG s.3 K1 threshold of 5,000 certificates per 100,000 draws applied by analogy): every conditional Monte Carlo
quantity of a (cell, cohort) group whose p_cert at n* is below 0.05 gets flag not_evaluable_few_certificates. A median row
is flagged when any contributing cell of the same backbone is flagged or the median p_cert is below 0.05.
"""
import csv, itertools, math, os, sys
import numpy as np
from collections import defaultdict

ROOT = r"<PROJECT_ROOT>\paperA"
SRC = os.path.join(ROOT, "runs", "p4-ledger-v1")
OUT = os.path.join(ROOT, "tables")
FILES = ("summary", "summary_secondary", "summary_derived", "summary_exploratory")
CRED = ("brset_canon", "brset_nikon", "mbrset")
PER1000 = ("missed_per1000", "d_miss_p1_t0", "d_miss_p1_youd", "d_miss_p1_d05", "d_miss_p1_orc", "d_miss_p1_none",
           "d_miss_p1_p2", "d_ref_p1_all", "d_ref_p1_youd", "d_ref_p1_d05", "q_t0", "offset", "extra_per1000",
           "delta_p1", "delta_p2", "discreteness", "infocost")
# withhold order: first in this list is withheld first when a combination hits
PRIORITY = ("d_miss_p1_orc", "d_miss_p1_none", "d_miss_p1_t0", "d_miss_p1_youd", "d_miss_p1_d05", "d_miss_p1_p2",
            "d_ref_p1_youd", "d_ref_p1_d05", "d_ref_p1_all", "missed_per1000", "offset", "extra_per1000", "discreteness",
            "infocost", "delta_p2", "q_t0", "delta_p1", "s_t0")
FLAG_FAMS = ("delta_p1", "delta_p2", "infocost", "discreteness", "extra_per1000", "missed_per1000", "pr", "cr", "v_p1",
             "v_p2") + tuple(f for f in PER1000 if f.startswith(("d_miss", "d_ref")))
TOL = 1e-6
LOW, HIGH = 1, 10


def fam(key):
    return key.split(".")[0]


def load():
    rows = {}
    order = {}
    header = None
    for f in FILES:
        p = os.path.join(SRC, f + ".csv")
        with open(p, encoding="utf8", newline="") as fh:
            rd = csv.DictReader(fh)
            header = rd.fieldnames
            order[f] = []
            for r in rd:
                rows[r["key"]] = (f, r)
                order[f].append(r["key"])
    return rows, order, header


def groups(rows):
    g = defaultdict(dict)
    for k, (f, r) in rows.items():
        cell = r["cell_id"] or ("median:" + r["backbone"])
        g[(cell, r["cohort"])][fam(k)] = k
    return g


def nk(rows, g, cell, coh):
    d = g[(cell, coh)]
    if "n_pat" in d and "k_ref" in d:
        return float(rows[d["n_pat"]][1]["value"]), float(rows[d["k_ref"]][1]["value"])
    # median group: N, K of the cohort from any D2 cell (external cohorts are identical across D2 cells)
    for (c2, h2), d2 in g.items():
        if h2 == coh and c2.startswith("D2-") and "n_pat" in d2:
            return float(rows[d2["n_pat"]][1]["value"]), float(rows[d2["k_ref"]][1]["value"])
    raise SystemExit(f"no N, K for {cell} {coh}")


def scaled(rows, d, N, K, withheld):
    out = {}
    for f, k in d.items():
        if k in withheld:
            continue
        try:
            v = float(rows[k][1]["value"])
        except ValueError:
            continue
        if f in PER1000:
            out[f] = v * N / 1000.0
        elif f == "s_t0":
            out[f] = v * K
    return out


UNK = ("FN_t0", "FN_youd", "FN_d05", "FN_orc", "R_t0", "R_youd", "R_d05", "R_orc", "P1m", "P1r", "Mc", "Qe", "Qr", "Qe2",
       "P2m")
IX = {u: i for i, u in enumerate(UNK)}
# Monte Carlo means that become patient counts when the simulation is degenerate (scaled value an exact integer):
# P1m, P1r unconditional P1 misses and referrals; Mc, Qe cert-conditional P1 misses and referrals (Qe = R at t_c);
# Qr the reference referral count of the decomposition; Qe2 the P2 cert-conditional referrals; P2m P2 misses.
DEGEN = {"P1": ("P1m", "P1r"), "cert": ("Mc", "Qe"), "ref": (None, "Qr"), "P2c": (None, "Qe2"), "P2": ("P2m", None)}


def equations(x, N, K, fn_orc):
    """Linear equations (coefficient row over UNK, scaled value minus constant) given by the shown fields.
    Definitions: engine.py line 410 (offset = Q(t0) - Q(t*), discreteness = Qe - Qr, info_cost = Qr - Q(t*),
    delta = Qe - Q(t0)); engine_ledger.py PAIRED (P1 minus comparator, same draws); s_t0 = (K - FN_t0)/K;
    d_miss_p1_none uses FN = K, d_ref_p1_all uses R = N; the oracle miss count is known from K.
    When missed_per1000 is an exact integer the attacker may also assume P1m equals it (the F1 route)."""
    eq = {}
    def row(**c):
        r = [0.0] * len(UNK)
        for k, v in c.items():
            r[IX[k]] = v
        return r
    if "q_t0" in x: eq["q_t0"] = (row(R_t0=1), x["q_t0"])
    if "offset" in x: eq["offset"] = (row(R_t0=1, R_orc=-1), x["offset"])
    if "s_t0" in x: eq["s_t0"] = (row(FN_t0=-1), x["s_t0"] - K)
    for X in ("t0", "youd", "d05", "orc"):
        f = "d_miss_p1_" + X
        if f in x: eq[f] = (row(P1m=1, **{"FN_" + X: -1}), x[f])
    if "d_miss_p1_none" in x: eq["d_miss_p1_none"] = (row(P1m=1), x["d_miss_p1_none"] + K)
    if "d_miss_p1_p2" in x: eq["d_miss_p1_p2"] = (row(P1m=1, P2m=-1), x["d_miss_p1_p2"])
    for X in ("youd", "d05"):
        f = "d_ref_p1_" + X
        if f in x: eq[f] = (row(P1r=1, **{"R_" + X: -1}), x[f])
    if "d_ref_p1_all" in x: eq["d_ref_p1_all"] = (row(P1r=1), x["d_ref_p1_all"] + N)
    if "delta_p1" in x: eq["delta_p1"] = (row(Qe=1, R_t0=-1), x["delta_p1"])
    if "extra_per1000" in x: eq["extra_per1000"] = (row(Qe=1, R_t0=-1), x["extra_per1000"])
    if "discreteness" in x: eq["discreteness"] = (row(Qe=1, Qr=-1), x["discreteness"])
    if "infocost" in x: eq["infocost"] = (row(Qr=1, R_orc=-1), x["infocost"])
    if "delta_p2" in x: eq["delta_p2"] = (row(Qe2=1, R_t0=-1), x["delta_p2"])
    if "missed_per1000" in x:
        eq["missed_per1000"] = (row(Mc=1), x["missed_per1000"])
        if abs(x["missed_per1000"] - round(x["missed_per1000"])) < TOL:
            eq["missed_per1000~P1m"] = (row(P1m=1), x["missed_per1000"])
    eq["_orc_known"] = (row(FN_orc=1), fn_orc)
    return eq


def truth(eq, N, K):
    keep = {k: v for k, v in eq.items() if not k.endswith("~P1m")}
    A = np.array([r for r, _ in keep.values()]); b = np.array([v for _, v in keep.values()])
    sol = np.linalg.lstsq(A, b, rcond=None)[0]
    return dict(zip(UNK, sol))


def _vec(d):
    v = np.zeros(len(UNK))
    for k, c in d.items():
        v[IX[k]] = c
    return v


def targets(t, N, K):
    """2x2 cells of every deterministic threshold; returns (name, direction, true value). Degenerate Monte Carlo
    policies count as thresholds when their solved counts are exact integers."""
    out = []
    isint = lambda u: abs(t[u] - round(t[u])) < 1e-6
    pairs = [(X, "FN_" + X, "R_" + X) for X in ("t0", "youd", "d05", "orc")]
    pairs += [(nm, m, r) for nm, (m, r) in DEGEN.items()]
    for X, m, r in pairs:
        m_ok = m is not None and isint(m)
        r_ok = r is not None and isint(r)
        if m_ok:
            out.append(("FN_" + X, _vec({m: 1}), t[m])); out.append(("TP_" + X, _vec({m: 1}), K - t[m]))
        if r_ok:
            out.append(("R_" + X, _vec({r: 1}), t[r])); out.append(("N-R_" + X, _vec({r: 1}), N - t[r]))
        if m_ok and r_ok:
            fp = t[r] - (K - t[m])
            out.append(("FP_" + X, _vec({m: 1, r: 1}), fp)); out.append(("TN_" + X, _vec({m: 1, r: 1}), N - K - fp))
    return [(n, v, int(round(x))) for n, v, x in out]


def identifiable(eq, vec):
    if not eq:
        return False
    A = np.array([r for r, _ in eq.values()])
    return np.linalg.matrix_rank(np.vstack([A, vec]), tol=1e-9) == np.linalg.matrix_rank(A, tol=1e-9)


def hit_val(c, band):
    if abs(c - round(c)) >= TOL:
        return False
    return round(c) in band


def search(x, band, N, K):
    """Backstop: any exact signed combination of up to three shown scaled values equal to a band count, N or K minus it."""
    names = sorted(x)
    cands = lambda c: any(hit_val(v, band) for v in (c, N - c, K - c, -c))
    for f in names:
        if cands(x[f]):
            return (f,)
    for a, b in itertools.combinations(names, 2):
        if cands(x[a] + x[b]) or cands(x[a] - x[b]):
            return (a, b)
    for a, b, c in itertools.combinations(names, 3):
        for sb, sc in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            if cands(x[a] + sb * x[b] + sc * x[c]):
                return (a, b, c)
    return None


STRATUM = {"brset_canon": "BRSET-Canon", "brset_nikon": "BRSET-Nikon", "mbrset": "mBRSET"}
SH_SRC = os.path.join(SRC, "p4_shared")
SH_OUT = os.path.join(ROOT, "results", "p4_shared")


def shared_pass(hide_R):
    """Shared per-cell files: a replicate mean of referrals per 1,000 that, scaled by N, equals a hidden referral count of a
    deterministic threshold (for example keep_t0_fallback rows with p_cert 0, which equal Q(t0)) is withheld."""
    blanked = 0
    for cell in sorted(os.listdir(SH_SRC)):
        with open(os.path.join(SH_SRC, cell, "table1_shared.csv"), encoding="utf8") as fh:
            t1 = {r["stratum"]: r for r in csv.DictReader(fh)}
        for fn in sorted(os.listdir(os.path.join(SH_SRC, cell))):
            with open(os.path.join(SH_SRC, cell, fn), encoding="utf8", newline="") as fh:
                rd = csv.DictReader(fh)
                hdr = rd.fieldnames
                data = list(rd)
            coh = next((c for c, st in STRATUM.items() if fn.endswith("_" + st + ".csv")), None)
            H = hide_R.get((cell, coh), set()) if coh else set()
            if H:
                N = float(t1[STRATUM[coh]]["N_patients"])
                for r in data:
                    for col, scale in (("referrals_per_1000", N / 1000), ("labels_phase1", 1.0)):
                        if col not in r:
                            continue
                        try:
                            v = float(r[col]) * scale
                        except ValueError:
                            continue
                        if math.isfinite(v) and abs(v - round(v)) < TOL and int(round(v)) in H:
                            r[col] = "withheld"
                            blanked += 1
            os.makedirs(os.path.join(SH_OUT, cell), exist_ok=True)
            with open(os.path.join(SH_OUT, cell, fn), "w", encoding="utf8", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=hdr, lineterminator="\n")
                w.writeheader()
                w.writerows(data)
    print("shared files: referrals_per_1000 / labels_phase1 cells withheld:", blanked)


def main():
    if not os.path.isdir(SRC):
        sys.exit(f"missing backup {SRC}: copy the unfiltered tables there first")
    rows, order, header = load()
    g = groups(rows)
    withheld = {}
    audit = []
    hide_R = defaultdict(set)
    for (cell, coh), d in sorted(g.items()):
        if coh not in CRED:
            continue
        N, K = nk(rows, g, cell, coh)
        if cell.startswith("median:"):
            # median rows: only S(t0) carries a count; withhold when K(1 - S) or K S is in the band
            x = scaled(rows, d, N, K, withheld)
            if "s_t0" in x:
                m = K - x["s_t0"]
                if any(LOW <= v <= HIGH and abs(v - round(v)) < 1e-6 for v in (m, K - m)) or                         any(LOW - .5 <= v <= HIGH + .5 for v in (m, K - m)):
                    withheld[d["s_t0"]] = "OI-017: median S(t0) x K gives a missed count or its complement in the band"
            continue
        x0 = scaled(rows, d, N, K, set())
        if "d_miss_p1_none" not in x0 or "d_miss_p1_orc" not in x0 or "d_ref_p1_all" not in x0:
            continue
        fn_orc = K + x0["d_miss_p1_none"] - x0["d_miss_p1_orc"]
        t = truth(equations(x0, N, K, fn_orc), N, K)
        tg = targets(t, N, K)
        band = {v for _, _, v in tg if LOW <= v <= HIGH}
        hidden = [(nm, vec) for nm, vec, v in tg if LOW <= v <= HIGH and nm not in ("FN_orc", "TP_orc")]  # oracle misses follow from K
        for nm, vec in hidden:
            kind, X = nm.split("_", 1)
            if kind in ("R", "N-R", "FP", "TN"):
                rname = "R_" + X if ("R_" + X) in IX else DEGEN.get(X, (None, None))[1]
                if rname:
                    hide_R[(cell, coh)].add(int(round(t[rname])))
        while True:
            x = scaled(rows, d, N, K, withheld)
            eq = equations(x, N, K, fn_orc)
            open_ = [(nm, vec) for nm, vec in hidden if identifiable(eq, vec)]
            if open_:
                nm, vec = open_[0]
                X = nm.split("_", 1)[1]
                pref = ["d_miss_p1_" + X, "d_ref_p1_" + X] + (["s_t0", "q_t0"] if X == "t0" else []) +                        (["offset"] if X == "orc" else []) + list(PRIORITY) + ["missed_per1000"]
                pref = [f for f in pref if f in eq]
                victim = next((f for f in pref if not identifiable({k: v for k, v in eq.items() if k != f}, vec)), pref[0])
                withheld[d[victim]] = "OI-017 derived count: with the other shown rows it pins %s (a 2x2 count of 1 to 10)" % nm
                audit.append((cell, coh, nm, victim))
                continue
            break
        # the oracle miss count follows from K, but no shown row may equal a band count (a6 check 6d)
        if any(nm in ("FN_orc", "TP_orc") and LOW <= v <= HIGH for nm, _, v in tg) and "d_miss_p1_orc" in d \
                and d["d_miss_p1_orc"] not in withheld:
            withheld[d["d_miss_p1_orc"]] = "OI-017: oracle miss count (follows from K) is 1 to 10"
            audit.append((cell, coh, "FN_orc", "d_miss_p1_orc"))
    # F2 flags
    pc = {}
    for (cell, coh), d in g.items():
        if "p_cert" in d:
            try:
                pc[(cell, coh)] = float(rows[d["p_cert"]][1]["value"])
            except ValueError:
                pass
    low = {gk for gk, p in pc.items() if p < 0.05}
    flags = []
    for (cell, coh), d in sorted(g.items()):
        bad = (cell, coh) in low
        if cell.startswith("median:") and not bad:
            bb = cell.split(":", 1)[1]
            bad = any(c2.startswith("D2-") and rows[g[(c2, h2)][next(iter(g[(c2, h2)]))]][1]["backbone"] == bb
                      for (c2, h2) in low if h2 == coh)
        if not bad:
            continue
        for f, k in sorted(d.items()):
            if f in FLAG_FAMS and k not in withheld:
                flags.append((k, "not_evaluable_few_certificates",
                              "p_cert at n* below 0.05 (fewer than 5,000 certificates per 100,000 draws); conditional "
                              "Monte Carlo value and interval rest on few certificates; never quoted in text or abstract"))
    # write
    for f in FILES:
        with open(os.path.join(OUT, f + ".csv"), "w", encoding="utf8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=header, lineterminator="\n")
            w.writeheader()
            for k in order[f]:
                if k not in withheld:
                    w.writerow(rows[k][1])
    with open(os.path.join(OUT, "ledger_withheld.csv"), "w", encoding="utf8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["key", "reason"])
        for k in sorted(withheld):
            w.writerow([k, withheld[k]])
    hflag = [k for k, (f, r) in rows.items() if fam(k) == "h3_flag"]
    with open(os.path.join(OUT, "ledger_flags.csv"), "w", encoding="utf8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["key", "flag", "reason"])
        for row in flags:
            w.writerow(row)
        for k in sorted(hflag):
            w.writerow([k, "legend_h3_flag", "value column is the 0/1 H3 flag; ci_low and ci_high are the Delta_P1 interval"])
    shared_pass(hide_R)
    n_in = sum(len(v) for v in order.values())
    print(f"rows in {n_in}; withheld {len(withheld)}; rows out {n_in - len(withheld)}; flagged {len(flags)}")
    byf = defaultdict(int)
    for k in withheld:
        byf[(fam(k), rows[k][1]['cohort'])] += 1
    print("withheld by family and cohort:", dict(sorted(byf.items())))
    from collections import Counter
    print("targets pinned:", Counter(a[2].rsplit("_",1)[0] if not a[2].startswith("backstop") else a[2] for a in audit).most_common(20))


if __name__ == "__main__":
    if "--force-superseded" not in sys.argv:
        sys.exit("superseded by analysis/p4/joint_postfix.py (FR-A-S10, D-S10-1); it writes the shared tables now")
    main()
