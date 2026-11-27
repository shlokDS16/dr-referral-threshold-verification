"""X-26 (post hoc): DeepDRiD operating characteristics with patient-bootstrap intervals, primary cell at n*, frozen resample seeds.
Policies keep (t0), P1, P2, Youden, default (logit 0), oracle; unconditional basis (a declined draw keeps t0); cohort prevalence.
Gate: delta_p1, info_p1, info_p2 intervals equal bootstrap_DeepDRiD.csv; point sensitivity and specificity equal k7_benefit.csv."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s21common as C
import numpy as np
import engine as E, engine_boot as EB, engine_io

NAME = 's21-x26-operating'
B, MINNER = 2000, 1000
POL = (('keep', 't0'), ('p1', 'P1_exact'), ('p2', 'P2_exact'), ('youden', 'youden'), ('default', 'default05'), ('oracle', 'oracle'))
QTY = (('sens', 3, 'probability'), ('spec', 3, 'probability'), ('ppv', 3, 'probability'),
       ('missed', 1, 'referrals per 1,000 screened'), ('ref', 0, 'referrals per 1,000 screened'))


def op(pi, S, F):
    tp, fp = pi * S, (1 - pi) * F
    return dict(sens=S, spec=1 - F, ppv=tp / (tp + fp) if tp + fp > 0 else float('nan'), missed=1000 * pi * (1 - S),
                ref=1000 * (tp + fp))


def main():
    run = C.Run(NAME)
    c = [q for q in C.d2_cells() if q['cell_id'] == C.PRIMARY][0]
    d = os.path.join(C.RUNS, 'p4-' + C.PRIMARY)
    fixed_path = d + '.fixed.json'
    fixed = engine_io.read_fixed_json(fixed_path)['DeepDRiD']
    score, rf = C.target_tables(c)['DeepDRiD']
    t0, ci, si = float(c['run']['t0']), int(c['run']['cell_index']), E.STRATA.index('DeepDRiD')
    n = C.n_used(c['run'], 'DeepDRiD')
    st = E.Stratum(score, rf)
    seeder = E.Seeder(si, ci)
    rep, Mp, Md, _, _ = E.replicate_set(st, t0, n, seeder)
    er = {r['rule']: r for r in E.rep_rows(st, t0, rep, n, Mp, Md, fixed)}
    pi = st.K / st.N
    point = {p: op(pi, er[rule]['S_uncond'], er[rule]['F_uncond']) for p, rule in POL}
    # gate 1: point values against the shared benefit table
    k7 = [r for r in C.read_csv(os.path.join(C.TABLES, 'k7_benefit.csv'))
          if r['cell_id'] == C.PRIMARY and r['stratum'] == 'DeepDRiD' and int(r['n']) == n]
    npt, ok_pt = 0, True
    for p, rule in POL:
        m = [r for r in k7 if r['rule'] == rule]
        ok_pt &= len(m) > 0
        for r in m:
            npt += 1
            ok_pt &= abs(float(r['sensitivity']) - point[p]['sens']) <= 1e-9 and abs(float(r['specificity']) - point[p]['spec']) <= 1e-9
    run.log('gate point values: %s (%d k7 rows compared)' % ('pass' if ok_pt else 'FAIL', npt))
    pinfo = {'info_p1': er['P1_exact']['info_cost'], 'info_p2': er['P2_exact']['info_cost']}
    arr = {(p, q): np.full(B, np.nan) for p, _ in POL for q, _, _ in QTY}
    froz = {k: np.full(B, np.nan) for k in ('delta_p1', 'info_p1', 'info_p2')}
    N = len(score)
    for b in range(B):
        idx = seeder.rng(EB._BOOT_SEED_N, 1000 + b, 9).integers(0, N, N)
        stb = E.Stratum(score[idx], rf[idx])
        if stb.K < 2 or stb.Nn < 2:
            continue
        r = EB.resample_stats(stb, t0, n, seeder, b, MINNER, fixed)
        for k in froz:
            froz[k][b] = r[k]
        rb = E.draw_reps(stb, n, MINNER, seeder, 1000 + b)
        thr, fx = E.thresholds_for_rules(stb, t0, rb, fixed)
        pib = stb.K / stb.N
        for p, rule in POL:
            t = thr[rule] if rule in thr else fx[rule]
            v = op(pib, float(np.mean(stb.S(t))), float(np.mean(stb.F(t))))
            for q, _, _ in QTY:
                arr[(p, q)][b] = v[q]
    stored = {r['stat']: r for r in C.read_csv(os.path.join(d, 'bootstrap_DeepDRiD.csv')) if int(r['n']) == n and r['stat'] in froz}
    ok_ci = len(stored) == 3
    for k, a in froz.items():
        lo, hi, nv = EB.percentile_interval(a)
        ok_ci &= abs(lo - float(stored[k]['lo95'])) <= 1e-9 and abs(hi - float(stored[k]['hi95'])) <= 1e-9 and nv == int(stored[k]['n_valid'])
    run.log('gate frozen intervals (delta_p1, info_p1, info_p2): %s' % ('pass' if ok_ci else 'FAIL'))
    if not (ok_pt and ok_ci):
        run.log('gate FAILED: nothing reported')
        run.close(__file__, [fixed_path], passed=False)
        raise SystemExit(1)
    rows = []
    pm = '95% percentile, patient bootstrap B=2000, M=1000'
    com = dict(cell_id=C.PRIMARY, backbone='effv2s', seed='0', n=n)
    for p, _ in POL:
        for q, rnd, unit in QTY:
            lo, hi, nv = EB.percentile_interval(arr[(p, q)])
            assert nv > 0
            rows.append(C.row('expl.s21.x26.%s.%s.deepdrid' % (p, q), point[p][q], NAME, 'X-26',
                              '%s under policy %s, unconditional, cohort prevalence, primary cell at n*' % (q, p), rnd, unit,
                              lo=lo, hi=hi, method=pm, **com))
    for key, val, a, what in (('residual_p2', pinfo['info_p2'], froz['info_p2'], 'residual term of P2 given a certificate'),
                              ('neverraise', pinfo['info_p1'] - pinfo['info_p2'], froz['info_p1'] - froz['info_p2'],
                               'never-raise term given a certificate')):
        lo, hi, nv = EB.percentile_interval(a)
        rows.append(C.row('expl.s21.x26.%s.deepdrid' % key, val, NAME, 'X-26', what, 1, 'referrals per 1,000 screened', lo=lo, hi=hi,
                          method=pm, **com))
    l1 = {r['key']: float(r['value']) for r in C.read_csv(C.LEDGER) if r['key'] in ('expl.s21.residual_p2.deepdrid', 'expl.s21.neverraise.deepdrid')}
    assert abs(l1['expl.s21.residual_p2.deepdrid'] - pinfo['info_p2']) <= 1e-9
    assert abs(l1['expl.s21.neverraise.deepdrid'] - (pinfo['info_p1'] - pinfo['info_p2'])) <= 1e-9
    run.close(__file__, [os.path.join(d, 'bootstrap_DeepDRiD.csv'), os.path.join(C.TABLES, 'k7_benefit.csv'), fixed_path], rows=rows)


if __name__ == '__main__':
    main()
