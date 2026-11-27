"""X-25 (post hoc): t0 recomputed by the frozen formula on the source internal_test referable images.
Gate: with the frozen t0 every D2 cell and stratum reproduces the frozen P1 delta to 1e-9, else nothing is reported.
Credentialed strata leave this script only as 'above' / 'not above' 10 per 1,000 (per-backbone seed median); their values are
neither printed nor written."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s21common as C
import numpy as np
import engine as E, engine_boot as EB, make_t0 as MT
import expl_mlaudit as X

NAME = 's21-x25-srccal'
SRC = ('ddr', 'aptos2019', 'idrid')
NSPLIT, B, MINNER, MARGIN = 200, 2000, 1000, 10.0


def main():
    run = C.Run(NAME)
    assert EB.H3_LIMIT == MARGIN
    res, src, ids0, gate, prim, inputs = {}, {}, None, [], None, []
    cells = C.d2_cells()
    cache = {}
    rng = np.random.default_rng(np.random.SeedSequence([20261127, 25]))
    masks = None
    for c in cells:
        bb = c['backbone']
        if bb not in cache:
            cache = {bb: X.load(bb)}
            inputs.append(os.path.join(C.SB, 'scores', bb + '__pooled_public.parquet'))
        g = cache[bb][cache[bb]['run_id'] == c['rid']]
        it = X.src_rows(g, 'internal_test', SRC)
        ref = it[it['icdr_grade'] >= 2].sort_values(['dataset', 'image_id'], kind='mergesort')
        x = ref['logit_k2'].to_numpy(dtype='float64')
        t0 = float(c['run']['t0'])
        sel = X.src_rows(g, 'select', ('ddr', 'aptos2019'))
        assert X.t0_of(sel) == t0, 'frozen t0 not reproduced from the select rows'
        tcal = MT.t0_from_values(x)[0]
        # (b) random halves of the referable source test images, stratified by dataset; same splits for every cell
        ids = list(zip(ref['dataset'], ref['image_id']))
        if ids0 is None:
            ids0 = ids
            ds = ref['dataset'].to_numpy()
            masks = np.zeros((NSPLIT, len(ids)), bool)
            for i in range(NSPLIT):
                for name in sorted(set(ds)):
                    idx = np.nonzero(ds == name)[0]
                    masks[i, rng.permutation(idx)[:len(idx) // 2]] = True
        assert ids == ids0, 'referable source test images differ between cells'
        sens = np.array([np.mean(x[~m] >= MT.t0_from_values(x[m])[0]) for m in masks])
        src[c['cell_id']] = (bb, float(np.median(sens)), float(np.percentile(sens, 2.5)), float(np.percentile(sens, 97.5)))
        # (a) increment on the frozen seeds and draws
        tables = C.target_tables(c)
        ci = int(c['run']['cell_index'])
        for s in C.STRATA:
            score, rf = tables[s]
            st = E.Stratum(score, rf)
            seeder = E.Seeder(E.STRATA.index(s), ci)
            n = C.n_used(c['run'], s)
            rep, Mp, Md, _, _ = E.replicate_set(st, t0, n, seeder)
            frozen = {r['rule']: r for r in E.rep_rows(st, t0, rep, n, Mp, Md)}['P1_exact']
            stored = C.one(C.engine_rows(c['cell_id'], s), aggregator='max', family='primary', n=n, rule='P1_exact')
            ok = abs(frozen['delta'] - float(stored['delta'])) <= 1e-9
            gate.append(ok)
            new = {r['rule']: r for r in E.rep_rows(st, tcal, rep, n, Mp, Md)}['P1_exact']
            res[(c['cell_id'], s)] = dict(bb=bb, delta=new['delta'], delta_frozen=frozen['delta'], p_cert=new['p_cert'],
                                          s=float(st.S(tcal)), q=float(st.Q(tcal)), q_p1=new['Q_cert'])
            if c['cell_id'] == C.PRIMARY and s == 'DeepDRiD':
                boot = {k: np.full(B, np.nan) for k in ('delta_p1', 'offset', 's_t0cal', 'q_t0cal')}
                N = len(score)
                for b in range(B):
                    idx = seeder.rng(EB._BOOT_SEED_N, 1000 + b, 9).integers(0, N, N)
                    stb = E.Stratum(score[idx], rf[idx])
                    if stb.K < 2 or stb.Nn < 2:
                        continue
                    boot['delta_p1'][b] = EB.resample_stats(stb, tcal, n, seeder, b, MINNER)['delta_p1']
                    boot['offset'][b] = stb.Q(tcal) - stb.Q(stb.oracle())
                    boot['s_t0cal'][b] = stb.S(tcal)
                    boot['q_t0cal'][b] = stb.Q(tcal)
                prim = dict(n=n, point=dict(delta_p1=new['delta'], p_cert=new['p_cert'], offset=float(st.Q(tcal) - st.Q(st.oracle())),
                                            s_t0cal=float(st.S(tcal)), q_t0cal=float(st.Q(tcal)), q_p1=new['Q_cert']),
                            ci={k: EB.percentile_interval(v) for k, v in boot.items()})
        run.log('cell %s done' % c['cell_id'])
    run.log('gate: frozen delta_p1 reproduced in %d of %d cell-stratum pairs' % (sum(gate), len(gate)))
    if not (len(gate) == 56 and all(gate)):
        run.log('gate FAILED: nothing reported')
        run.close(__file__, inputs, passed=False)
        raise SystemExit(1)
    rows, open_cells = [], []
    pm = '95% percentile, patient bootstrap B=2000, M=1000'
    com = dict(cell_id=C.PRIMARY, backbone='effv2s', seed='0', n=prim['n'])
    for key, rnd, unit, what in (('delta_p1', 1, 'referrals per 1,000 screened', 'P1 increment over source-test t0'),
                                 ('p_cert', 3, 'probability', 'certificate probability'),
                                 ('offset', 1, 'referrals per 1,000 screened', 'offset of source-test t0 above the oracle'),
                                 ('s_t0cal', 3, 'probability', 'patient sensitivity at source-test t0'),
                                 ('q_t0cal', 0, 'referrals per 1,000 screened', 'patients referred at source-test t0'),
                                 ('q_p1', 0, 'referrals per 1,000 screened', 'patients referred under P1, certified draws, source-test t0')):
        ci = prim['ci'].get(key)
        rows.append(C.row('expl.s21.x25.%s.deepdrid.primary' % key, prim['point'][key], NAME, 'X-25', what + ', DeepDRiD primary cell at n*',
                          rnd, unit, lo=ci[0] if ci else '', hi=ci[1] if ci else '', method=pm if ci else '', **com))
    for bb in C.BACKBONES:
        for s in C.STRATA:
            v = [r for (cid, st_), r in res.items() if st_ == s and r['bb'] == bb]
            if s == 'DeepDRiD':
                for field, stem, rnd, unit, what in (
                        ('delta', 'delta_p1', 1, 'referrals per 1,000 screened', 'P1 increment over source-test t0'),
                        ('delta_frozen', 'delta_p1_frozen', 1, 'referrals per 1,000 screened', 'P1 increment over frozen t0'),
                        ('p_cert', 'p_cert', 3, 'probability', 'certificate probability'),
                        ('s', 's_t0cal', 3, 'probability', 'patient sensitivity at source-test t0'),
                        ('q', 'q_t0cal', 0, 'referrals per 1,000 screened', 'patients referred at source-test t0')):
                    a = [r[field] for r in v]
                    rows.append(C.row('expl.s21.x25.%s.deepdrid.d2.%s' % (stem, bb), float(np.median(a)), NAME, 'X-25',
                                      what + ', seed median [range]', rnd, unit, lo=min(a), hi=max(a),
                                      method='seed range [min, max]', backbone=bb, seed='median'))
            else:
                med = float(np.median([r['delta'] for r in v]))
                assert med == med, 'median not defined'
                reading = 'above' if med > MARGIN else 'not above'
                rows.append(C.row('expl.s21.x25.margin.%s.d2.%s' % (C.SKEY[s], bb), None, NAME, 'X-25',
                                  'reading only (OI-017/OI-022): ' + reading, '', 'reading', cohort=C.COHORT[s], backbone=bb,
                                  seed='median'))
                run.log('margin reading %s %s: %s' % (s, bb, reading))
        a = [v for v in src.values() if v[0] == bb]
        m, lo, hi = (float(np.median([v[i] for v in a])) for i in (1, 2, 3))
        rows.append(C.row('expl.s21.x25.src_half_s.d2.%s' % bb, m, NAME, 'X-25',
                          'held-out source-half image sensitivity: seed median of the split median and of the 2.5 and 97.5 split percentiles',
                          3, 'probability', cohort='source', lo=lo, hi=hi, method='split variability 2.5-97.5 percentile, not a confidence interval',
                          backbone=bb, seed='median', aggregator='image'))
    meds = [v[1] for v in src.values()]
    for key, val, what in (('med_min', min(meds), 'smallest'), ('med_max', max(meds), 'largest'),
                           ('p025_min', min(v[2] for v in src.values()), 'smallest 2.5 percentile'),
                           ('p975_max', max(v[3] for v in src.values()), 'largest 97.5 percentile')):
        rows.append(C.row('expl.s21.x25.src_half_s.d2.all.%s' % key, val, NAME, 'X-25',
                          'held-out source-half image sensitivity, %s over the 14 cells (split median unless stated)' % what, 3,
                          'probability', cohort='source', aggregator='image'))
    for key, val, unit, what in (('margin_per1000', MARGIN, 'referrals per 1,000 screened', 'plan margin (design constant)'),
                                 ('n_splits', NSPLIT, 'splits', 'number of random halves (design constant)'),
                                 ('boot_b', B, 'resamples', 'bootstrap resamples (design constant)')):
        rows.append(C.row('expl.s21.x25.%s' % key, val, NAME, 'X-25', what, 0, unit))
    import csv
    with open(os.path.join(run.dir, 'open_cells.csv'), 'w', newline='') as fh:
        w = csv.writer(fh, lineterminator='\n')
        w.writerow(['cell_id', 'stratum', 'delta_p1_t0cal', 'delta_p1_frozen', 'p_cert', 'S_t0cal', 'Q_t0cal', 'src_half_med', 'src_half_p025', 'src_half_p975'])
        for (cid, s), r in res.items():
            if s == 'DeepDRiD':
                w.writerow([cid, s, r['delta'], r['delta_frozen'], r['p_cert'], r['s'], r['q'], *src[cid][1:]])
    run.close(__file__, inputs, rows=rows)


if __name__ == '__main__':
    main()
