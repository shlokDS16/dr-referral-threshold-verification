"""L1: post hoc ledger rows from frozen engine outputs (no new draws). Credentialed strata: q_p1, p_decline, delta_uncond only."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s21common as C
import numpy as np

NAME = 's21-ledger'


def main():
    run = C.Run(NAME)
    prim = [c for c in C.d2_cells() if c['cell_id'] == C.PRIMARY][0]
    led = {}
    for f in ('summary.csv', 'summary_secondary.csv', 'summary_derived.csv'):
        led.update({r['key']: r for r in C.read_csv(os.path.join(C.TABLES, f))})
    blocked = {r['key'] for f in ('ledger_withheld.csv', 'ledger_flags.csv') for r in C.read_csv(os.path.join(C.TABLES, f))}
    rows, inputs = [], [os.path.join(C.RUNS, 'p4-' + C.PRIMARY, 'run.json')]
    tag = 'd2.effv2s.d2-effv2s-s0'
    for s in C.STRATA:
        k = C.SKEY[s]
        eng = C.engine_rows(C.PRIMARY, s)
        inputs.append(os.path.join(C.RUNS, 'p4-' + C.PRIMARY, 'engine_%s.csv' % s))
        n = C.n_used(prim['run'], s)
        p1 = C.one(eng, aggregator='max', family='primary', n=n, rule='P1_exact')
        p2 = C.one(eng, aggregator='max', family='primary', n=n, rule='P2_exact')
        t0 = C.one(eng, aggregator='max', family='primary', n=n, rule='t0')
        parents = ['delta_p1.%s.%s.nstar' % (k, tag), 'p_cert.%s.%s.nstar' % (k, tag), 'q_t0.%s.%s.cell' % (k, tag)]
        if any(x in blocked or x not in led for x in parents):
            run.log('%s: a parent row is withheld, flagged or absent; three derived rows withheld' % s)
            continue
        delta, qt0, pc = float(p1['delta']), float(t0['Q_cert']), float(p1['p_cert'])
        assert abs(delta - float(led[parents[0]]['value'])) <= 1e-9, 'delta differs from ledger'
        assert abs(qt0 - float(led[parents[2]]['value'])) <= 1e-6, 'q_t0 differs from ledger'
        assert abs(pc - float(led[parents[1]]['value'])) <= 1e-9, 'p_cert differs from ledger'
        assert abs(qt0 + delta - float(p1['Q_cert'])) <= 1e-9, 'q_p1 identity'
        com = dict(cohort=C.COHORT[s], cell_id=C.PRIMARY, backbone='effv2s', seed='0', n=n)
        rows.append(C.row('expl.s21.q_p1.%s' % k, qt0 + delta, NAME, 'L1', 'patients referred per 1,000 under P1, certified draws (q_t0 + delta_p1), primary cell at n*', 0, 'referrals per 1,000 screened', **com))
        rows.append(C.row('expl.s21.p_decline.%s' % k, 1.0 - pc, NAME, 'L1', 'share of draws in which P1 declined (1 - p_cert), primary cell at n*', 3, 'probability', **com))
        rows.append(C.row('expl.s21.delta_uncond.%s' % k, float(p1['delta_uncond']), NAME, 'L1', 'P1 increment over all draws, declined draws returning t0, primary cell at n*', 1, 'referrals per 1,000 screened', **com))
        if s == 'DeepDRiD':
            off, disc = float(p1['offset']), float(p1['discreteness'])
            i1, i2 = float(p1['info_cost']), float(p2['info_cost'])
            never, unsafe = i1 - i2, float(p1['miss_all'])
            gap = -off + disc + i2 + never - delta
            assert abs(gap) <= 1e-9, 'split check failed: %r' % gap
            rgap = -round(off, 1) + round(disc, 1) + round(i2, 1) + round(never, 1) - round(delta, 1)
            assert abs(rgap) <= 0.2 + 1e-9, 'split check failed on rounded values: %r' % rgap
            run.log('DeepDRiD split check passed: exact gap %.1e, gap of displayed values %.1f' % (gap, rgap))
            rows.append(C.row('expl.s21.residual_p2.deepdrid', i2, NAME, 'L1', 'residual term of P2 (engine info_cost on the P2 row)', 1, 'referrals per 1,000 screened', **com))
            rows.append(C.row('expl.s21.neverraise.deepdrid', never, NAME, 'L1', 'never-raise term: info_cost P1 minus info_cost P2', 1, 'referrals per 1,000 screened', **com))
            rows.append(C.row('expl.s21.unsafe_all.p1.deepdrid', unsafe, NAME, 'L1', 'share of all draws in which P1 returned a threshold below the 0.90 target on the full stratum (engine miss_all)', 3, 'probability', **com))
    # aggregator rows, DeepDRiD, all D2 cells: seed median and range per backbone
    vals = {}
    for c in C.d2_cells():
        p = os.path.join(C.RUNS, 'p4-' + c['cell_id'], 'engine_DeepDRiD.csv')
        if p not in inputs:
            inputs.append(p)
        eng = C.engine_rows(c['cell_id'], 'DeepDRiD')
        for agg in ('mean', 'one_image'):
            t = [r for r in eng if r['aggregator'] == agg and r['rule'] == 't0']
            assert t and len({(r['S_cert'], r['Q_cert']) for r in t}) == 1, 'aggregator t0 row not constant'
            vals.setdefault((agg, c['backbone']), []).append((float(t[0]['S_cert']), float(t[0]['Q_cert'])))
    for (agg, bb), v in vals.items():
        for j, (stem, rnd, unit, what) in enumerate((('s_t0', 3, 'probability', 'patient sensitivity at t0'),
                                                     ('q_t0', 0, 'referrals per 1,000 screened', 'patients referred per 1,000 at t0'))):
            x = [a[j] for a in v]
            rows.append(C.row('expl.s21.%s.%s.deepdrid.d2.%s' % (stem, agg, bb), float(np.median(x)), NAME, 'L1',
                              '%s, %s aggregator, seed median [range]' % (what, agg), rnd, unit, lo=min(x), hi=max(x),
                              method='seed range [min, max]', backbone=bb, seed='median', aggregator=agg))
    run.close(__file__, inputs, rows=rows)


if __name__ == '__main__':
    main()
