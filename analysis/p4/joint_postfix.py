r"""Joint disclosure post-filter for Paper A (FR-A-S10; OI-022, A-D023, D-S10-1). Supersedes, as the writer of the shared
outputs, analysis/p4/ledger_postfix.py (ledger) and analysis/p4/k7_benefit.py (K7 table); both stay as history and are
imported only for their loaders and their F2 flag rule.

Inputs (local only, git-ignored): runs/p4-ledger-v1/ (unfiltered ledger and p4_shared copies), runs/p4-<cell>/table1.csv and
engine_<stratum>.csv (for the K7 rows). Outputs (shared): tables/summary*.csv, tables/ledger_withheld.csv,
tables/ledger_flags.csv, tables/k7_benefit.csv, results/p4_shared/<cell>/*.csv. Local log: runs/p4-joint-filter/log.csv.

Model. One linear system per credentialed (cell, stratum) group (BRSET-Canon, BRSET-Nikon, mBRSET), over the patient counts
  FN_X, R_X   for the deterministic thresholds X = t0, youd (Youden), d05 (0.5 default), orc (oracle); FN_tR (bar11 median
              P1 threshold at n*);
  P1m, P1r    unconditional mean P1 misses and referrals; P2m, P2r the same for P2;
  Mc, Qe      certificate-conditional P1 misses and referrals; Qr the decomposition reference; Qe2 P2 conditional referrals.
Every shown value is a linear equation in these (ledger definitions as in ledger_postfix.equations; K7: FN = K (1 - S),
R - K + FN = (N - K)(1 - spec), missed and referrals per 1,000 at programme prevalence pi, extra = referrals(X) -
referrals(t0); bar11 n_missed = FN; a shared referral or miss value that scales to an exact integer equal to a policy count is
taken as that count). Targets: the 2x2 counts FN, TP, FP, TN and R, N - R of every threshold (and of every Monte Carlo policy
whose solved counts are exact integers, i.e. degenerate), AND every pairwise difference dFN, dR, dFP between two such
policies. A target whose value is 1..10 in absolute value must not be linearly identifiable (rank test) from the shown
values. Withholding is greedy, in the order PREF below (paired-difference ledger rows first; K7 comparator rows; shared
values; offset and infocost; s_t0, q_t0 and delta_p1 last), and repeats until no band target is identifiable. The oracle's
miss count follows from K by definition and is not a target, but no shown row may equal it when it is 1..10.
The withheld list gives one generic reason, so it does not say which count is small.
"""
import csv, glob, math, os, sys
from collections import defaultdict
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ledger_postfix as LP  # noqa: E402  (loaders, scaling and F2 flag families only)

ROOT = LP.ROOT
SRC = LP.SRC
OUT = LP.OUT
SH_SRC = os.path.join(SRC, "p4_shared")
SH_OUT = os.path.join(ROOT, "results", "p4_shared")
LOG = os.path.join(ROOT, "runs", "p4-joint-filter")
STRATUM = {"brset_canon": "BRSET-Canon", "brset_nikon": "BRSET-Nikon", "mbrset": "mBRSET"}
COH = {v: k for k, v in STRATUM.items()}
TOL = 1e-6
BAND = range(1, 11)
REASON = ("OI-017/OI-022: withheld; with other shown values it would let a reader derive a patient count or a "
          "between-threshold difference of 1 to 10 (or it is the complementary suppression for one)")

UNK = ("FN_t0", "FN_youd", "FN_d05", "FN_orc", "FN_tR", "R_t0", "R_youd", "R_d05", "R_orc", "P1m", "P1r", "P2m", "P2r",
       "Mc", "Qe", "Qr", "Qe2", "P1m_k", "P1r_k", "P2m_k", "P2r_k")
IX = {u: i for i, u in enumerate(UNK)}
# policy name -> (miss unknown, referral unknown); deterministic first
POL = {"t0": ("FN_t0", "R_t0"), "youd": ("FN_youd", "R_youd"), "d05": ("FN_d05", "R_d05"), "orc": ("FN_orc", "R_orc"),
       "tR": ("FN_tR", None), "P1": ("P1m", "P1r"), "P2": ("P2m", "P2r"), "cert": ("Mc", "Qe"), "ref": (None, "Qr"),
       "P2c": (None, "Qe2"), "P1k": ("P1m_k", "P1r_k"), "P2k": ("P2m_k", "P2r_k")}
# The K7 Monte Carlo rows (unconditional S and specificity of P1_exact, P2_exact at n*) are NOT the ledger's paired P1 means
# (checked FR-A-S10: residuals up to 51 patients), so they get their own unknowns P1m_k ... P2r_k.
DETERMINISTIC = ("t0", "youd", "d05", "orc", "tR")
K7RULE = {"t0": "t0", "youden": "youd", "default05": "d05", "oracle": "orc", "P1_exact": "P1k", "P2_exact": "P2k"}
K7_RULES = ("t0", "P1_exact", "P2_exact", "youden", "default05", "oracle")
PIS = (("005", 0.05), ("010", 0.10), ("020", 0.20))

# withhold order: earlier is withheld first
PREF = (["L:d_miss_p1_" + x for x in ("orc", "none", "youd", "d05", "t0", "p2")] +
        ["L:d_ref_p1_" + x for x in ("youd", "d05", "all")] +
        ["K7X:" + r for r in ("oracle", "default05", "youden", "P2_exact", "P1_exact")] +
        ["K7:" + r for r in ("oracle", "default05", "youden", "P2_exact", "P1_exact")] +
        ["SH:"] +
        ["L:offset", "L:infocost", "L:discreteness", "L:extra_per1000", "L:delta_p2", "L:missed_per1000", "BAR:tR", "K7:t0",
         "BAR:t0", "T1:S_t0", "L:pr", "L:cr", "L:s_t0", "L:q_t0", "L:delta_p1"])


def rank_key(unit):
    for i, p in enumerate(PREF):
        if unit.startswith(p) if p == "SH:" else unit == p:
            return i
    return len(PREF)


def vec(**c):
    v = np.zeros(len(UNK))
    for k, x in c.items():
        v[IX[k]] += x
    return v


# ---------------------------------------------------------------- K7 rows (unfiltered, from local engine files)
def k7_raw(nstar):
    out = []
    for d in sorted(glob.glob(os.path.join(ROOT, "runs", "p4-D[24]-*"))):
        if not os.path.isdir(d) or not os.path.isfile(os.path.join(d, "table1.csv")):
            continue
        cell = os.path.basename(d)[3:]
        with open(os.path.join(d, "table1.csv"), encoding="utf8") as fh:
            t1 = {r["stratum"]: r for r in csv.DictReader(fh)}
        for st in ("BRSET-Canon", "BRSET-Nikon", "mBRSET", "DeepDRiD"):
            coh = COH.get(st, "deepdrid")
            n = nstar.get((cell, coh))
            p = os.path.join(d, f"engine_{st}.csv")
            if n is None or not os.path.isfile(p):
                continue
            N, K = int(t1[st]["N_patients"]), int(t1[st]["K_referable"])
            with open(p, encoding="utf8") as fh:
                rows = {r["rule"]: r for r in csv.DictReader(fh)
                        if r["aggregator"] == "max" and r["family"] == "primary" and int(r["n"]) == n}
            for rule in K7_RULES:
                r = rows.get(rule)
                if r is None:
                    continue
                for tag, pi in PIS:
                    out.append(dict(cell_id=cell, stratum=st, rule=rule, n=n, programme_prevalence=pi,
                                    missed_per1000=r[f"missed_pi{tag}_uncond"], referrals_per1000=r[f"ref_pi{tag}_uncond"],
                                    extra_vs_t0_per1000=r[f"extra_pi{tag}_uncond"], sensitivity=float(r["S_uncond"]),
                                    specificity=float(r["specificity_uncond"]),
                                    basis="unconditional over all draws (policy as deployed)", flag="", _N=N, _K=K))
    return out


def k7_equations(rows, N, K):
    """unit -> list of (vector, value). K7:<rule> carries S, spec, missed and referrals; K7X:<rule> the extra column."""
    eqs = defaultdict(list)
    by = defaultdict(dict)
    for r in rows:
        by[r["rule"]][r["programme_prevalence"]] = r
    for rule, d in by.items():
        p = K7RULE[rule]
        m, rr = POL[p]
        any_r = next(iter(d.values()))
        S, sp = float(any_r["sensitivity"]), float(any_r["specificity"])
        eqs["K7:" + rule].append((vec(**{m: 1}), K * (1 - S)))
        eqs["K7:" + rule].append((vec(**{m: 1, rr: 1}), (N - K) * (1 - sp) + K))
        for pi, r in d.items():
            # missed = 1000 pi FN / K; referrals = 1000 [pi (K - FN)/K + (1 - pi)(R - K + FN)/(N - K)]
            eqs["K7:" + rule].append((vec(**{m: 1000 * pi / K}), float(r["missed_per1000"])))
            a = 1000 * (1 - pi) / (N - K)
            eqs["K7:" + rule].append((vec(**{m: -1000 * pi / K + a, rr: a}),
                                      float(r["referrals_per1000"]) - 1000 * pi + a * K))
            if rule != "t0":
                m0, r0 = POL["t0"]
                v = vec(**{m: -1000 * pi / K + a, rr: a}) - vec(**{m0: -1000 * pi / K + a, r0: a})
                eqs["K7X:" + rule].append((v, float(r["extra_vs_t0_per1000"])))
    return eqs


# ---------------------------------------------------------------- closed world (E9s10 M-A)
# Every numeric column of every shown file is either modelled (an equation) or declared here as carrying no patient count
# beyond N, K and n (shown by design). The run stops when a new column appears.
SHARED_MODELLED = {"bar11": {"n_missed", "miss_share", "lo95", "hi95"}, "c3d": {"referrals_per_1000", "labels_phase1", "miss_share"},
                   "c3e": {"referrals_per_1000", "miss_share_P1"}, "table1": {"S_t0", "S_t0_lo95", "S_t0_hi95", "S_t0_lower1"}}
SHARED_NONCOUNT = {"bar11": {"threshold", "grade", "n_referable"},
                   "c3d": {"panel", "B", "reps", "cohort", "p_cert", "n_used", "labels_audit"},
                   "c3e": {"arm", "n", "p_cert", "V", "images_per_referable_patient", "icc", "design_effect"},
                   "table1": {"stratum", "N_patients", "K_referable", "prevalence", "images_per_patient", "n_star",
                              "n_star_above_pool", "K5_pass", "ref_ties_at_t0", "camera", "country", "grading_scheme",
                              "leakage_screen", "ungradable", "both_camera_brset"}}
LEDGER_MODELLED = set(LP.PER1000) | {"s_t0", "pr", "cr", "n_pat", "k_ref", "k4_min_s_t0"}
# p_cert, V and their Monte Carlo SE are functions of N, K, n only (risk_exact.py lines 2-6, 60-66); k-test flags and shares
# are 0/1 or shares over cells (k4_share_below_090: E9s10 M1, a bound wider than one patient); n_star, n_used are label counts.
LEDGER_NONCOUNT = {"h3_flag", "k1_pass", "k1_n_fail", "k3_ratio", "k3_fires", "k4_share_below_090", "k4_state", "k5_pass",
                   "mcse", "n_star", "n_used", "p_cert", "v_p1", "v_p2"}


def closed_world(rows):
    fams = {LP.fam(k) for k, (f, r) in rows.items() if r["cohort"] in LP.CRED}
    bad = sorted(fams - LEDGER_MODELLED - LEDGER_NONCOUNT)
    for cell in os.listdir(SH_SRC):
        for fn in os.listdir(os.path.join(SH_SRC, cell)):
            kind = fn.split("_")[0]
            with open(os.path.join(SH_SRC, cell, fn), encoding="utf8") as fh:
                hdr = next(csv.reader(fh))
            bad += [f"{fn}:{c}" for c in hdr if c not in SHARED_MODELLED.get(kind, set()) | SHARED_NONCOUNT.get(kind, set())]
    if bad:
        sys.exit("closed-world check: unmodelled columns or families: " + ", ".join(sorted(set(bad))))


# ---------------------------------------------------------------- shared per-cell files
def shared_values(cell, st, N, K):
    """list of (unit, scaled value, kind) for numeric shared values of one credentialed stratum; kind 'R' or 'FN'."""
    out = []
    base = os.path.join(SH_SRC, cell)
    # table1_shared.csv: S(t0) and its Clopper-Pearson ends are functions of the t0 missed count (FR-A-S10, found by FSs10)
    with open(os.path.join(base, "table1_shared.csv"), encoding="utf8") as fh:
        for r in csv.DictReader(fh):
            if r["stratum"] == st and r["S_t0"] not in ("", "withheld"):
                out.append(("T1:S_t0", round(K * (1 - float(r["S_t0"]))), "FN_t0"))
    for fn in sorted(os.listdir(base)):
        if not fn.endswith("_" + st + ".csv"):
            continue
        with open(os.path.join(base, fn), encoding="utf8") as fh:
            data = list(csv.DictReader(fh))
        for i, r in enumerate(data):
            if fn.startswith("bar11"):
                if r["grade"] == "all" and r["n_missed"] not in ("suppressed", "<11", ""):
                    thr = "t0" if r["threshold"] == "t0" else "tR"
                    out.append(("BAR:" + thr, float(r["n_missed"]), "FN_" + thr))
                continue
            for col, scale, kind in (("referrals_per_1000", N / 1000, "R"), ("labels_phase1", 1.0, "R"),
                                     ("miss_share", K, "FN"), ("miss_share_P1", K, "FN")):
                if col not in r:
                    continue
                try:
                    v = float(r[col]) * scale
                except ValueError:
                    continue
                if math.isfinite(v) and abs(v - round(v)) < TOL:
                    out.append((f"SH:{fn}:{i}:{col}", float(round(v)), kind))
    return out


# ---------------------------------------------------------------- targets
def solve_truth(eqs):
    A = np.array([v for lst in eqs.values() for v, _ in lst]); b = np.array([x for lst in eqs.values() for _, x in lst])
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    resid = float(np.max(np.abs(A @ sol - b))) if len(b) else 0.0
    return sol, resid


def is_det(A, v):
    return np.linalg.matrix_rank(np.vstack([A, v]), tol=1e-7) == np.linalg.matrix_rank(A, tol=1e-7)


def build_targets(sol, A_all, N, K):
    """Return list of (name, vector, value): every 2x2 count and every pairwise difference whose |value| is 1..10, for
    policies whose miss and/or referral unknowns are determined by the full (unfiltered) system with integer values."""
    val = {}
    for u in UNK:
        v = vec(**{u: 1})
        if is_det(A_all, v):
            x = float(v @ sol)
            if abs(x - round(x)) < 1e-6:
                val[u] = int(round(x))
    pols = {}
    for p, (m, r) in POL.items():
        q = {}
        if m in val:
            q["FN"] = (vec(**{m: 1}), val[m])
        if r in val:
            q["R"] = (vec(**{r: 1}), val[r])
        if "FN" in q and "R" in q:
            q["FP"] = (vec(**{m: 1, r: 1}), val[r] - K + val[m])
        if q:
            pols[p] = q
    T = []
    for p, q in pols.items():
        for k, (v, x) in q.items():
            tot = {"FN": K, "R": N, "FP": N - K}[k]
            if p == "orc" and k == "FN":
                continue  # follows from K (definition of the oracle threshold)
            for nm, y in ((k, x), ({"FN": "TP", "R": "N-R", "FP": "TN"}[k], tot - x)):
                if y in BAND:
                    T.append((f"{nm}_{p}", v, y))
    names = list(pols)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            for k in ("FN", "R", "FP"):
                if k in pols[a] and k in pols[b]:
                    d = pols[a][k][1] - pols[b][k][1]
                    if abs(d) in BAND:
                        T.append((f"d{k}_{a}-{b}", pols[a][k][0] - pols[b][k][0], abs(d)))
    return T, val


# ---------------------------------------------------------------- main
def main():
    rows, order, header = LP.load()
    closed_world(rows)
    g = LP.groups(rows)
    nstar = {}
    for k, (f, r) in rows.items():
        if k.startswith("delta_p1.") and r["cell_id"] and r["n_used"] and f in ("summary", "summary_secondary"):
            if f == "summary" or (r["cell_id"], r["cohort"]) not in nstar:
                nstar[(r["cell_id"], r["cohort"])] = int(float(r["n_used"]))
    k7 = k7_raw(nstar)
    k7_by = defaultdict(list)
    for r in k7:
        k7_by[(r["cell_id"], r["stratum"])].append(r)

    allkeys = defaultdict(list)
    for k, (f, r) in rows.items():
        allkeys[((r["cell_id"] or "median:" + r["backbone"]), r["cohort"], LP.fam(k))].append(k)
    hidden_s = defaultdict(list)
    withheld = {}            # ledger key -> reason
    k7_hide, k7x_hide = set(), set()   # (cell, stratum, rule)
    sh_hide = set()          # (cell, fn, row index, col)
    log = []
    for (cell, coh), d in sorted(g.items()):
        if coh not in LP.CRED:
            continue
        N, K = LP.nk(rows, g, cell, coh)
        if cell.startswith("median:"):
            x = LP.scaled(rows, d, N, K, withheld)
            if "s_t0" in x:
                m = K - x["s_t0"]
                if any(LP.LOW - .5 <= v <= LP.HIGH + .5 for v in (m, K - m)):
                    withheld[d["s_t0"]] = REASON
            continue
        st = STRATUM[coh]
        x0 = LP.scaled(rows, d, N, K, set())
        # E9s10 F2: no group is skipped. Oracle miss count from the ledger, else the K7 oracle row, else floor(K/10)
        if "d_miss_p1_none" in x0 and "d_miss_p1_orc" in x0:
            fn_orc = K + x0["d_miss_p1_none"] - x0["d_miss_p1_orc"]
        else:
            ko = [r for r in k7_by.get((cell, st), []) if r["rule"] == "oracle"]
            fn_orc = round(K * (1 - float(ko[0]["sensitivity"]))) if ko else K // 10
            log.append((cell, coh, "fn_orc_source", "k7" if ko else "floor"))
        # ---- all equations by unit
        eqs = defaultdict(list)
        led = LP.equations(x0, N, K, fn_orc)
        assume = []   # attacker assumptions, not used to solve the truth (ledger_postfix F1 route)
        for f, (row, v) in led.items():
            v2 = np.zeros(len(UNK))
            for u, c in zip(LP.UNK, row):
                v2[IX[u]] += c
            unit = "C:orc" if f == "_orc_known" else ("L:" + f.split("~")[0])
            if "~" in f:
                assume.append((unit, v2, v))
            else:
                eqs[unit].append((v2, v))
        eqs.update(k7_equations(k7_by.get((cell, st), []), N, K))
        sol0, res0 = solve_truth(eqs)
        A0 = np.array([v for lst in eqs.values() for v, _ in lst])
        # shared values: attach only those equal to a determined integer policy count of their kind
        _, val0 = build_targets(sol0, A0, N, K)
        for unit, v, kind in shared_values(cell, st, N, K):
            if unit.startswith(("BAR:", "T1:")):
                eqs[unit].append((vec(**{kind: 1}), float(v)))
                continue
            hit = [u for u in UNK if u in val0 and val0[u] == int(v) and
                   (u.startswith(("R_", "P1r", "P2r", "Qe", "Qr")) if kind == "R" else u.startswith(("FN_", "P1m", "P2m", "Mc")))]

            for u in hit:
                eqs[unit].append((vec(**{u: 1}), v))
            if not hit and (int(v) in BAND or int(N - v) in BAND or int(K - v) in BAND):
                sh_hide.add((cell,) + tuple(unit[3:].split(":")))
                log.append((cell, coh, "shared_value_in_band", unit))
        sol, res = solve_truth(eqs)
        A_all = np.array([v for lst in eqs.values() for v, _ in lst])
        T, val = build_targets(sol, A_all, N, K)
        for unit, v2, v in assume:
            eqs[unit].append((v2, v))
        # pr (p_lower) and cr (p_keep) estimate risk_exact.risks(N, K, J, n)['PR'], ['CR'], pure functions of J = FN_t0 for
        # known N, K, n (risk_exact.py lines 2-4); inverting a 4-decimal value over J = 0..K recovers J (FR-A-S10 attack,
        # runs/p4-joint-filter/attack_risk.py). Each is therefore treated as an equation FN_t0 = J (D-S10-1).
        if "FN_t0" in val:
            for f in ("pr", "cr"):
                if f in d:
                    eqs["L:" + f].append((vec(FN_t0=1), float(val["FN_t0"])))
        log.append((cell, coh, "resid", f"{res:.2e}"))
        # ---- greedy withholding
        shown = {u for u in eqs if u != "C:orc"}
        def A_of(units):
            lst = [v for u in units | {"C:orc"} for v, _ in eqs[u]]
            return np.array(lst) if lst else np.zeros((0, len(UNK)))
        while True:
            A = A_of(shown)
            open_ = [(nm, v) for nm, v, _ in T if len(A) and is_det(A, v)]
            if not open_:
                break
            nm, v = open_[0]
            cand = sorted(shown, key=rank_key)
            victim = next((u for u in cand if not is_det(A_of(shown - {u}), v)), None)
            if victim is None:  # no single unit breaks it: drop the first unit in order that touches the target's support
                supp = set(np.nonzero(v)[0])
                victim = next((u for u in cand if any(set(np.nonzero(row)[0]) & supp for row, _ in eqs[u])), cand[0])
            shown.discard(victim)
            log.append((cell, coh, nm, victim))
        # oracle miss count 1..10: no shown row may equal it (it follows from K)
        if int(round(fn_orc)) in BAND and "L:d_miss_p1_orc" in shown:
            shown.discard("L:d_miss_p1_orc")
            log.append((cell, coh, "FN_orc_band", "L:d_miss_p1_orc"))
        for u in set(eqs) - shown - {"C:orc"}:
            if u.startswith("L:"):
                for k2 in allkeys[(cell, coh, u[2:])]:   # every key of the family in the group (e.g. .nstar and .primary.nstar)
                    withheld[k2] = REASON
            elif u.startswith("K7:"):
                k7_hide.add((cell, st, u[3:]))
            elif u.startswith("K7X:"):
                k7x_hide.add((cell, st, u[4:]))
            elif u.startswith("SH:"):
                fn, i, col = u[3:].split(":")
                sh_hide.add((cell, fn, i, col))
            elif u == "T1:S_t0":
                sh_hide.add((cell, "table1_shared.csv", st, "S_t0"))
            elif u.startswith("BAR:"):
                sh_hide.add((cell, "bar11_shared_%s.csv" % st, u[4:], "n_missed"))
        # final check on this group
        A = A_of(shown)
        assert not any(is_det(A, v) for _, v, _ in T), (cell, coh)
        # S(t0) values that stay hidden (aggregate rows must not print them; E9s10 M4 and the k4_min_s_t0 row)
        if "FN_t0" in val and not is_det(A, vec(FN_t0=1)):
            hidden_s[coh].append(1 - val["FN_t0"] / K)

    # ---- median rows (FR-A-S10): a per-backbone or all-cell median row prints min and max over cells as its interval and,
    # for an odd number of cells, a cell value as its median; it is withheld when its value or either end equals a withheld
    # cell value of the same family and cohort
    wv = defaultdict(list)
    for k in withheld:
        r = rows[k][1]
        if r["cell_id"]:
            try:
                wv[(LP.fam(k), r["cohort"])].append(float(r["value"]))
            except ValueError:
                pass
    for k, (f, r) in rows.items():
        if r["cell_id"] or r["cohort"] not in LP.CRED or k in withheld:
            continue
        for c in ("value", "ci_low", "ci_high"):
            try:
                x = float(r[c])
            except ValueError:
                continue
            pool = wv[(LP.fam(k), r["cohort"])] + (hidden_s[r["cohort"]] if LP.fam(k) in ("s_t0", "k4_min_s_t0") else [])
            if any(abs(x - y) < 1e-9 for y in pool):
                withheld[k] = REASON
                log.append(("median", r["cohort"], "median_equals_withheld_cell", k))
                break

    # ---- F2 flags (ledger_postfix rule, unchanged)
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
            if f in LP.FLAG_FAMS and k not in withheld:
                flags.append((k, "not_evaluable_few_certificates",
                              "p_cert at n* below 0.05 (fewer than 5,000 certificates per 100,000 draws); conditional "
                              "Monte Carlo value and interval rest on few certificates; never quoted in text or abstract"))

    # ---- interval ends (E9s10 fix-check m1): a bootstrap end of a shown credentialed per-1,000 row that scales to an exact
    # patient count of 1 to 10 (absolute) is written "withheld"; the value itself is unchanged
    n_ends = 0
    for (cell, coh), d in g.items():
        if coh not in LP.CRED or cell.startswith("median:") and False:
            continue
        try:
            N, K = LP.nk(rows, g, cell, coh)
        except SystemExit:
            continue
        for f, k in d.items():
            if f not in LP.PER1000 or k in withheld:
                continue
            for keys in allkeys[(cell, coh, f)]:
                r = rows[keys][1]
                for c in ("ci_low", "ci_high"):
                    try:
                        x = float(r[c]) * N / 1000.0
                    except ValueError:
                        continue
                    if abs(x - round(x)) < 1e-6 and abs(round(x)) in BAND:
                        r[c] = "withheld"; n_ends += 1
    print("interval ends written withheld:", n_ends)

    # ---- write ledger
    for f in LP.FILES:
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
    hflag = [k for k, (f, r) in rows.items() if LP.fam(k) == "h3_flag"]
    with open(os.path.join(OUT, "ledger_flags.csv"), "w", encoding="utf8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["key", "flag", "reason"])
        w.writerows(flags)
        for k in sorted(hflag):
            w.writerow([k, "legend_h3_flag", "value column is the 0/1 H3 flag; ci_low and ci_high are the Delta_P1 interval"])

    # ---- write K7
    fl = {(k.split(".")[1], k.split(".")[-2]) for k, *_ in flags if k.startswith("delta_p1.")}
    VALS = ("missed_per1000", "referrals_per1000", "extra_vs_t0_per1000", "sensitivity", "specificity")
    for r in k7:
        coh = COH.get(r["stratum"], "deepdrid")
        if r["rule"] in ("P1_exact", "P2_exact") and (coh, r["cell_id"].lower()) in fl:
            r["flag"] = "not_evaluable_few_certificates"
        key = (r["cell_id"], r["stratum"], r["rule"])
        if key in k7_hide:
            for c in VALS:
                r[c] = "withheld"
            r["flag"] = (r["flag"] + ";" if r["flag"] else "") + "withheld_OI-017_OI-022"
        elif key in k7x_hide or (r["rule"] != "t0" and (r["cell_id"], r["stratum"], "t0") in k7_hide
                                 and r["stratum"] in COH):
            # D-S09-6 kept as a backstop: extra is never shown when the t0 row is withheld
            r["extra_vs_t0_per1000"] = "withheld"
            r["flag"] = (r["flag"] + ";" if r["flag"] else "") + "extra_withheld_OI-017_OI-022"
        if r["rule"] == "t0":
            r["extra_vs_t0_per1000"] = r["extra_vs_t0_per1000"] if key not in k7_hide else "withheld"
    cols = [c for c in k7[0] if not c.startswith("_")]
    with open(os.path.join(OUT, "k7_benefit.csv"), "w", encoding="utf8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, lineterminator="\n", extrasaction="ignore")
        w.writeheader()
        w.writerows(k7)

    # ---- write shared files
    n_sh = 0
    for cell in sorted(os.listdir(SH_SRC)):
        for fn in sorted(os.listdir(os.path.join(SH_SRC, cell))):
            with open(os.path.join(SH_SRC, cell, fn), encoding="utf8", newline="") as fh:
                rd = csv.DictReader(fh)
                hdr = rd.fieldnames
                data = list(rd)
            for i, r in enumerate(data):
                for col in hdr:
                    if (cell, fn, str(i), col) in sh_hide:
                        r[col] = "withheld"; n_sh += 1
                if fn == "table1_shared.csv" and (cell, fn, r["stratum"], "S_t0") in sh_hide:
                    for c in ("S_t0", "S_t0_lo95", "S_t0_hi95", "S_t0_lower1"):
                        r[c] = "withheld"
                    n_sh += 1
                if fn.startswith("bar11"):
                    thr = "t0" if r["threshold"] == "t0" else "tR"
                    if (cell, fn, thr, "n_missed") in sh_hide:
                        for c in ("n_missed", "miss_share", "lo95", "hi95"):
                            r[c] = "withheld"
                        n_sh += 1
            os.makedirs(os.path.join(SH_OUT, cell), exist_ok=True)
            with open(os.path.join(SH_OUT, cell, fn), "w", encoding="utf8", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=hdr, lineterminator="\n")
                w.writeheader()
                w.writerows(data)

    os.makedirs(LOG, exist_ok=True)
    with open(os.path.join(LOG, "log.csv"), "w", encoding="utf8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["cell", "cohort", "target_or_note", "victim_or_value"])
        w.writerows(log)
    n_in = sum(len(v) for v in order.values())
    print(f"ledger rows in {n_in}; withheld {len(withheld)}; out {n_in - len(withheld)}; flagged {len(flags)}")
    full = sum(1 for r in k7 if r["missed_per1000"] == "withheld")
    xonly = sum(1 for r in k7 if r["missed_per1000"] != "withheld" and r["extra_vs_t0_per1000"] == "withheld")
    print(f"K7 output rows (rule x prevalence) fully withheld {full}; extra column only {xonly}; of {len(k7)} "
          f"(units: {len(k7_hide)} rule units, {len(k7x_hide)} extra units)")
    nsrc = nout = 0
    for cell in os.listdir(SH_SRC):
        for fn in os.listdir(os.path.join(SH_SRC, cell)):
            a_ = open(os.path.join(SH_SRC, cell, fn), encoding="utf8").read().count("withheld")
            b_ = open(os.path.join(SH_OUT, cell, fn), encoding="utf8").read().count("withheld")
            nsrc += a_; nout += b_
    print(f"shared files: cells written 'withheld' by this filter {nout - nsrc} (bar11 rows count 4 cells each)")
    res = [float(v) for c, h, t, v in log if t == "resid"]
    print(f"max residual of the joint system over groups: {max(res):.2e}")
    by = defaultdict(int)
    for c, h, t, v in log:
        if t not in ("resid",):
            by[v.split(":")[0] + ":" + (v.split(":")[1] if v.startswith(("L:", "K7")) else "")] += 1
    print("victims by unit type:", dict(sorted(by.items(), key=lambda z: -z[1])[:25]))


if __name__ == "__main__":
    main()
