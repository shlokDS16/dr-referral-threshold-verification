"""T3: main results, primary cell D2-effv2s-s0, per stratum. Values from ledger rows; absent (withheld) rows print withheld. V is not tabulated (n_cert is not in the shared files)."""
from tabhelp import *
L = Ledger(); fl = flagged_keys()
dd = pd.read_csv(ROOT / "results/p4_open/deepdrid_s_t0.csv").set_index("cell_id")
H = ["Cohort", "N patients", "K referable", "n*", "p_cert", "Delta_P1 per 1,000 [95% CI]", "Delta_P2 per 1,000 [95% CI]", "pr [95% CI]", "cr [95% CI]", "S(t0) [95% CI]"]
rows = []
for st in STRATA:
    def g(q, suf="nstar"):
        k = f"delta_p1.{st}.d2.effv2s.primary.nstar" if q == "delta_p1" else pkey(q, st, suf)
        assert k not in fl, "NE-flagged key in main table: " + k
        return ledger_row(L, k)
    sg = lambda q, d, suf="nstar": (lambda r: WITHHELD if r is None else ival(*r, d))(g(q, suf))
    pc = g("p_cert"); nstar = g("n_star", "cell"); npat = g("n_pat", "cell"); kref = g("k_ref", "cell")
    if st == "deepdrid":
        r = dd.loc[PRIMARY_CELL]; s0 = ival(r.S_t0, r.S_t0_lo95, r.S_t0_hi95, 3)
    else:
        s0 = sg("s_t0", 3, "cell")
    rows.append([SLAB[st], num(npat[0], 0) if npat else WITHHELD, num(kref[0], 0) if kref else WITHHELD, num(nstar[0], 0) if nstar else WITHHELD,
                 num(pc[0], 3) if pc else WITHHELD, sg("delta_p1", 1), sg("delta_p2", 1), sg("pr", 3), sg("cr", 3), s0])
write_table("t3_main", H, rows, align="lrrrrllllp{2.4cm}",
            note="Primary cell D2-effv2s-s0, B = 2,000 bootstrap, values at n*. pr, cr, S(t0) withheld under OI-017/OI-022 where absent from tables/summary*.csv. V (v_p1) not tabulated: n_cert is not in the shared files (F5).")
