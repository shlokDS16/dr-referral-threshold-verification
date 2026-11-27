"""X-27 (post hoc): sensitivity among referable patients NOT drawn for local grading. All D2 cells, 4 strata, n*, 20,000 explicit
uniform draws without replacement. Gate: share of certified draws with full-stratum S < 0.90 under P2 within 3 Monte Carlo SE of
the exact V; per draw, sample hits + complement hits = full hits. Credentialed: P2 shares only are printed or written."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s21common as C
import numpy as np
import engine as E

NAME = 's21-x27-excluded'
M = 20000


def simulate(st, t0, n, rng):
    N, K = st.N, st.K
    s = np.concatenate([st.sref, st.sneg])                # referable patients are indices 0..K-1, sorted by score
    k = np.empty(M, np.int64); tc = np.full(M, np.nan); picks = []
    for i in range(M):
        pick = rng.choice(N, size=n, replace=False, shuffle=False)
        ref = np.sort(pick[pick < K])
        k[i] = len(ref)
        if k[i] >= E.R.KMIN:
            tc[i] = st.sref[ref[E.rk_of(k[i]) - 1]]
        picks.append(ref)
    cert = ~np.isnan(tc)
    out = {}
    for rule, t in (('p2', tc), ('p1', np.minimum(t0, tc))):
        i = np.nonzero(cert)[0]
        full = st.cnt_ref_ge(t[i])
        hit = np.array([np.sum(st.sref[picks[j]] >= t[j]) for j in i])
        comp = np.empty(len(i), np.int64)
        for a, j in enumerate(i):                          # complement counted directly, not by subtraction
            mask = np.ones(K, bool); mask[picks[j]] = False
            comp[a] = np.sum(st.sref[mask] >= t[j])
        assert np.array_equal(hit + comp, full), 'sample hits + complement hits differ from full hits'
        left = K - k[i]
        use = left > 0
        out[rule] = dict(share_excl=float(np.mean(10 * comp[use] < 9 * left[use])), share_full=float(np.mean(10 * full < 9 * K)),
                         s_excl=float(np.mean(comp[use] / left[use])), s_full=float(np.mean(full / K)), all_used=bool(use.all()),
                         ncert=int(len(i)))
    return out


def main():
    run = C.Run(NAME)
    res, gate = {}, []
    for c in C.d2_cells():
        tables = C.target_tables(c)
        ci, t0 = int(c['run']['cell_index']), float(c['run']['t0'])
        for s in C.STRATA:
            st = E.Stratum(*tables[s])
            n = C.n_used(c['run'], s)
            rng = np.random.default_rng(np.random.SeedSequence([20261127, 27, E.STRATA.index(s), ci]))
            o = simulate(st, t0, n, rng)
            v = E.R.risks(st.N, st.K, st.J(t0), n, finite=True)['V']
            se = np.sqrt(v * (1 - v) / o['p2']['ncert'])
            gate.append(bool(abs(o['p2']['share_full'] - v) <= 3 * se + 1e-9))
            assert o['p2']['all_used'], 'a certified draw left no referable patient outside the sample'
            res[(c['cell_id'], s)] = (c['backbone'], o)
        run.log('cell %s done' % c['cell_id'])
    run.log('gate: full-stratum share within 3 MC SE of exact V in %d of %d cell-stratum pairs' % (sum(gate), len(gate)))
    if not (len(gate) == 56 and all(gate)):
        run.log('gate FAILED: nothing reported')
        run.close(__file__, passed=False)
        raise SystemExit(1)
    rows = []
    for s in C.STRATA:
        rules = ('p2', 'p1') if s == 'DeepDRiD' else ('p2',)
        fields = [('share_excl', 'share of certified draws below 0.90 on referable patients not drawn'),
                  ('share_full', 'share of certified draws below 0.90 on the full stratum')]
        if s == 'DeepDRiD':
            fields += [('s_excl', 'mean sensitivity on referable patients not drawn'), ('s_full', 'mean sensitivity on the full stratum')]
        for rule in rules:
            for field, what in fields:
                for bb in C.BACKBONES:
                    a = [o[rule][field] for (b, o), (cid, st_) in zip(res.values(), res.keys()) if st_ == s and b == bb]
                    rows.append(C.row('expl.s21.x27.%s.%s.%s.d2.%s' % (field, rule, C.SKEY[s], bb), float(np.median(a)), NAME, 'X-27',
                                      '%s, %s, seed median [range]' % (what, rule.upper()), 3, 'probability', cohort=C.COHORT[s],
                                      lo=min(a), hi=max(a), method='seed range [min, max]', backbone=bb, seed='median'))
                a = [o[rule][field] for (cid, st_), (b, o) in res.items() if st_ == s]
                for end, val in (('min', min(a)), ('max', max(a))):
                    rows.append(C.row('expl.s21.x27.%s.%s.%s.d2.all.%s' % (field, rule, C.SKEY[s], end), val, NAME, 'X-27',
                                      '%s, %s, %s over the D2 cells' % (what, rule.upper(), end), 3, 'probability', cohort=C.COHORT[s]))
    run.close(__file__, rows=rows)


if __name__ == '__main__':
    main()
