"""T5: robustness. Per-backbone medians and seed ranges of Delta_P1, p_cert, S(t0) (D2, at n*), and D4 per-fold ranges. Rows with the NE flag go to t5_ne (supplement), never to the main table."""
from tabhelp import *
import re
allr = load_all(); fl = flagged_keys()
idx = allr.set_index("key")
dd = pd.read_csv(ROOT / "results/p4_open/deepdrid_s_t0.csv")
H = ["Cohort", "Backbone", "Delta_P1 per 1,000: median [seed range]", "p_cert: median [seed range]", "S(t0): median [seed range]"]
rows = []
for st in STRATA:
    for bb in BB:
        c = []
        for q, suf, d in [("delta_p1", "nstar", 1), ("p_cert", "nstar", 3), ("s_t0", "cell", 3)]:
            k = f"{q}.{st}.d2.{bb}.median.{suf}"
            assert k not in fl
            if k in idx.index:
                r = idx.loc[k]; c.append(ival(r.value, r.ci_low, r.ci_high, d))
            elif q == "s_t0" and st == "deepdrid":
                # open set: median and min-max of the D2 seed rows of results/p4_open/deepdrid_s_t0.csv (as in Fig 2)
                v = dd[dd.cell_id.str.startswith(f"D2-{bb}-")].S_t0
                c.append(ival(v.median(), v.min(), v.max(), d))
            else:
                c.append(WITHHELD)
        rows.append([SLAB[st], BBLAB[bb]] + c)
write_table("t5_robust", H, rows, align="llrrr", note="D2 median over seeds per backbone; bracket = min to max over seeds (ledger median rows). Absent rows were withheld (OI-017/OI-022).")

# D4: per-fold range of Delta_P1 and p_cert over the fold rows of each (stratum, backbone)
pat = re.compile(r"^(delta_p1|p_cert)\.([a-z_]+)\.d4\.([a-z0-9_]+)\.(d4-[^.]+)\.nstar$")
recs = {}
for k, r in idx.iterrows():
    m = pat.match(k)
    if m: recs.setdefault((m.group(2), m.group(3)), []).append((m.group(1), m.group(4), float(r.value), k in fl or ("delta_p1." + k.split(".", 1)[1] in fl)))
H4 = ["Cohort", "Backbone", "Folds with values", "Delta_P1 per 1,000: range over folds", "p_cert: range over folds"]
rows4, rowsNE = [], []
for st in STRATA:
    for bb in BB:
        rec = recs.get((st, bb), [])
        ne = {f for q, f, v, flag in rec if flag} | {f for q, f, v, flag in rec if q == "p_cert" and v < 0.05}
        ok = [x for x in rec if x[1] not in ne]
        folds = sorted({f for q, f, v, flag in ok})
        rng = lambda q: (lambda vs: f"{min(vs):.1f} to {max(vs):.1f}" if q == "delta_p1" else f"{min(vs):.3f} to {max(vs):.3f}")([v for qq, f, v, fg in ok if qq == q]) if any(qq == q for qq, *_ in ok) else WITHHELD
        if folds: rows4.append([SLAB[st], BBLAB[bb], str(len(folds)), rng("delta_p1"), rng("p_cert")])
        elif rec: pass
        if ne: rowsNE.append([SLAB[st], BBLAB[bb], "NE: not evaluable (few certificates)", str(len(ne))])
write_table("t5b_d4_folds", H4, rows4, align="llrrr", note="D4 secondary family; fold rows flagged not_evaluable_few_certificates are excluded and listed in t5c_ne.")
write_table("t5c_ne", ["Cohort", "Backbone", "Status", "Folds flagged"], rowsNE, align="llll", note="SUPPLEMENT ONLY: values and intervals of these rows are never quoted (D-S09-2).")
