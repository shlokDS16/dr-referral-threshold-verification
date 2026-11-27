"""P4 analysis engine, part 8: transcription of engine and summary outputs into the project ledger tables (PREREG_P3_ADDENDUM_A1.md s.5,
ledger specification; FC2-03). CPU only; python -I. TRANSCRIPTION ONLY: every value is copied from a run output (engine_<stratum>.csv,
bootstrap_<stratum>.csv, run.json, summary_backbones.csv logic) and no estimate is computed here. A value that is NaN or absent is
not written (no row), so a placeholder for it fails `fill_ledger.py --strict` instead of carrying a made-up number.

Files (spec order; a key may appear in one file only): tables\\summary.csv (label confirmatory), summary_secondary.csv (label secondary),
summary_derived.csv (label descriptive: counts, benefit arithmetic, baselines), summary_exploratory.csv (header only here: no
sensitivity or exploratory aggregator is summarized by the engine). UTF-8, LF. Append only; a duplicate key (in the batch or in any
of the four files) refuses the whole write before any file changes.

Key grammar: <quantity>.<cohort>.<design>.<backbone|all>.<cell-or-summary>.<n>, lower case, no `{ } | :`. cohort codes deepdrid,
brset_canon, brset_nikon, mbrset; design d2 or d4; the cell token is the lower-cased cell id (or `primary`, or `median` for the
per-backbone median over seeds); the n token is `nstar` (n*_s, or floor(N/2) when below n*_s, flagged in n_star_flag), `all`, or `cell`.
"""
import sys, os, csv, json, math
sys.path.append(r"<HOME>\AppData\Roaming\Python\Python314\site-packages")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import engine as E
import engine_boot as EB
import engine_summary as SM
import engine_tables as ET
import engine_disclose as DS

COLUMNS = ['key', 'value', 'ci_low', 'ci_high', 'interval_method', 'status', 'label', 'family_id', 'hypothesis_id', 'cohort', 'cell_id',
           'design', 'backbone', 'seed', 'fold', 'aggregator', 'n_used', 'n_star_flag', 'unit', 'p_raw', 'p_holm', 'n_sites',
           'n_buildings', 'n_events', 'source_file', 'run_id', 'estimand_version', 'data_year', 'freeze_hash', 'support_rule',
           'description', 'rounding']
FILES = {'confirmatory': 'summary.csv', 'secondary': 'summary_secondary.csv', 'descriptive': 'summary_derived.csv',
         'exploratory': 'summary_exploratory.csv', 'sensitivity': 'summary_exploratory.csv'}
COHORT = {'DeepDRiD': 'deepdrid', 'BRSET-Canon': 'brset_canon', 'BRSET-Nikon': 'brset_nikon', 'mBRSET': 'mbrset'}
BOOT_METHOD = 'outer patient-cluster bootstrap, 95% percentile'
CP_METHOD = 'exact Clopper-Pearson, 95% two-sided'
DESCRIPTIVE = ('withheld', 'q_t0', 'missed_per1000', 'extra_per1000', 'n_star', 'n_used', 'k_ref', 'n_pat', 'mcse', 'k4_share_below_090',
               'k4_min_s_t0', 'planning_outside_3se', 's4_departures')
K4_CODE = {'NOT_EVALUABLE': 0, 'FIRST_SENTENCE_HOLDS': 1, 'PRODUCERS_RISK_ONLY': 2, 'NEITHER_SENTENCE_HOLDS': 3}
PAIRED_SECONDARY = ('d_miss_p1_t0', 'd_miss_p1_p2')
HYP = {'delta_p1': 'H2', 'p_cert': 'H2', 'v_p1': 'H1', 'v_p2': 'H1', 'pr': 'RISK', 'cr': 'RISK', 'offset': 'DEC', 'discreteness': 'DEC',
       'infocost': 'DEC', 's_t0': 'K4', 'k5_pass': 'K5', 'k1_pass': 'K1', 'k3_ratio': 'K3', 'h3_flag': 'H3', 'delta_p2': 'H2',
       'k4_state': 'K4', 'k4_share_below_090': 'K4', 'k4_min_s_t0': 'K4', 'k1_n_fail': 'K1', 'k3_fires': 'K3'}
UNIT_REF, UNIT_P = 'referrals per 1,000 screened', 'probability'
K_DERIVED = ('k_ref', 'n_star', 'missed_per1000', 'extra_per1000')     # withheld when K is withheld (D-S07-14)
S_DERIVED = ('s_t0',)                                                   # withheld when S(t0) is withheld
Q_DERIVED = ('q_t0',)                                                   # withheld when the flagged count at t0 or its complement is 1 to 10
BAD = set('{}|:')


def _fmt(x):
    return repr(float(x)) if isinstance(x, float) or hasattr(x, 'dtype') else str(x)


def _ok(x):
    return x is not None and x != '' and not (isinstance(x, float) and math.isnan(x))


def classify(q, design):
    """(label, status, family_id) per the ledger spec (s.5 Status and label)."""
    if q in DESCRIPTIVE:
        return 'descriptive', 'secondary', 'F-DESC'
    if q.startswith('d_'):
        return (('secondary', 'secondary', 'F-SEC-PAIRED') if q in PAIRED_SECONDARY else ('descriptive', 'secondary', 'F-DESC'))
    if design == 'brset_src_cv':
        return 'secondary', 'secondary', 'F-SEC-D4'
    if q in ('delta_p2', 'v_p2'):
        return 'secondary', 'secondary', 'F-SEC-P2'
    return 'confirmatory', 'confirmatory', 'F-CONF'


def _boot(cell, stratum, n, stat):
    for b in cell['boot'].get(stratum, []):
        if int(b['n']) == int(n) and b['stat'] == stat:
            return SM._f(b['point']), SM._f(b['lo95']), SM._f(b['hi95'])
    return None, None, None


class _Builder:
    def __init__(self, estimand_version):
        self.rows, self.skipped, self.ev = [], [], estimand_version

    def add(self, q, cohort, decl, bb, ctoken, ntoken, value, ci=None, method='', unit='', desc='', rnd='3', src='', run_id='',
            freeze='', n_used='', flag='', seed='', fold='', cell_id='', n_sites='', support='', dtok=None):
        key = '.'.join([q, cohort, dtok or ('d2' if decl == 'pooled_public' else 'd4'), bb, ctoken, ntoken])
        if not _ok(value):
            self.skipped.append(key)
            return
        if BAD & set(key) or len(key.split('.')) != 6:
            raise ValueError('illegal ledger key: %r' % key)
        label, status, fam = classify(q, decl)
        lo, hi = (ci if ci and _ok(ci[0]) and _ok(ci[1]) else ('', ''))
        row = dict.fromkeys(COLUMNS, '')
        row.update(key=key, value=_fmt(value), ci_low='' if lo == '' else _fmt(lo), ci_high='' if hi == '' else _fmt(hi),
                   interval_method=method if lo != '' else '', status=status, label=label, family_id=fam,
                   hypothesis_id=HYP.get(q, 'RISK' if q.startswith('d_') else ''), cohort=cohort, cell_id=cell_id, design=decl,
                   backbone=bb if bb != 'all' else '', seed=seed, fold=fold, aggregator='max', n_used=n_used, n_star_flag=flag,
                   unit=unit, n_sites=n_sites, source_file=src, run_id=run_id, estimand_version=self.ev, data_year='confirmatory',
                   freeze_hash=freeze, support_rule=support, description=desc, rounding=rnd)
        row['_file'] = FILES[label]
        self.rows.append(row)


def build_rows(root, runs_dir, primary_cell=None, estimand_version=''):
    """All ledger rows for the analysed cells under runs_dir (no estimate computed). Returns (rows, skipped keys)."""
    root = os.path.abspath(root)
    with open(os.path.join(root, 'research', 'prereg', 'CELLS_DECLARED.csv'), newline='') as fh:
        decl = {r['cell_id']: r for r in csv.DictReader(fh)}
    B = _Builder(estimand_version)
    cells = {}
    for cid, dr in decl.items():
        d = os.path.join(runs_dir, 'p4-' + cid)
        if os.path.exists(os.path.join(d, 'run.json')):
            cells[cid] = SM.read_cell(d)
            cells[cid]['run']['backbone'] = dr['backbone']
    s_wh_strata, s_wh_member, s_whole = set(), {}, set()
    for cid, c in cells.items():
        dr = decl[cid]
        rid = os.path.basename(dr['source_run_dir'].replace(chr(92), '/'))
        fz = c['run']['manifest_sha256']
        tok = cid.lower()
        for s, p in SM.pops(c).items():
            co = COHORT[s]
            n = SM.n_report(p)
            half = int(p['N']) // 2
            flag = 'below_nstar' if p['below_nstar'] else ''
            common = dict(run_id=rid, freeze=fz, seed=dr['seed'], fold=dr['fold'], cell_id=cid)
            fct = DS.facts_from_cell(c, s)                       # D-S07-14: one disclosure rule for every shared writer
            if fct.s_withheld:
                s_wh_strata.add(s)
            s_wh_member[(dr['backbone'], s)] = s_wh_member.get((dr['backbone'], s), False) or fct.s_withheld
            if fct.k_withheld:                                   # D-S07-16: no value row of a withheld stratum, only the label row
                flag = ''
                s_whole.add(s)
                B.add('withheld', co, dr['design'], dr['backbone'], tok, 'cell', DS.LABEL, None, '', 'text',
                      'Whole stratum withheld for disclosure (OI-017)', '0', 'runs/p4-%s/run.json' % cid, **common)
                continue
            eng = 'runs/p4-%s/engine_%s.csv' % (cid, s)
            run = 'runs/p4-%s/run.json' % cid

            def add(q, v, ci=None, method='', unit='', desc='', rnd='3', src='', ntok='nstar', **kw):
                if DS.ledger_withheld(q, fct) or (q == 'n_pat' and fct.n_hidden):
                    B.skipped.append('%s (D-S07-14 withheld)' % q)
                    return
                if q in ('k_ref', 'n_pat') and DS.hid(v):
                    B.skipped.append('%s (OI-017 count 1 to 10)' % q)
                    return
                B.add(q, co, dr['design'], dr['backbone'], tok, ntok, v, ci, method, unit, desc, rnd, src,
                      n_used=(n if ntok == 'nstar' and not fct.k_withheld else ''),
                      flag=(flag if ntok == 'nstar' else ''), **common, **kw)
            # n-independent quantities from run.json populations
            add('s_t0', float(p['S_t0']), (float(p['S_t0_cp_lo']), float(p['S_t0_cp_hi'])), CP_METHOD, UNIT_P,
                'Full-stratum sensitivity of t0', '3', run + '#populations.S_t0', 'cell')
            add('q_t0', float(p['Q_t0']), unit=UNIT_REF, desc='Referrals per 1,000 at t0', rnd='1', src=run + '#populations.Q_t0', ntok='cell')
            add('n_star', int(p['n_star']) if p['n_star'] not in (None, '') else None, unit='patients', rnd='0', src=run + '#populations.n_star', ntok='cell')
            add('k_ref', int(p['K']), unit='patients', rnd='0', src=run + '#populations.K', ntok='cell')
            add('n_pat', int(p['N']), unit='patients', rnd='0', src=run + '#populations.N', ntok='cell')
            if dr['design'] == 'pooled_public':
                add('k5_pass', int(float(p['K']) * half / int(p['N']) >= SM.K5_MIN), unit='indicator', rnd='0',
                    desc='K5: K_s x floor(N_s/2)/N_s at least 60', src=run + '#populations', ntok='cell')
            if n is None:
                continue
            r1, r2 = SM.row_at(c, s, 'P1_exact', n), SM.row_at(c, s, 'P2_exact', n)
            if r1 is None or r2 is None:
                continue
            add('n_used', n, unit='patients', rnd='0', src=eng + '#n')

            def bt(stat):
                pt, lo, hi = _boot(c, s, n, stat)
                return (lo, hi)
            add('delta_p1', SM._f(r1['delta']), bt('delta_p1'), BOOT_METHOD, UNIT_REF, 'Certification increment, conditional on a certificate',
                '1', eng + '#delta')
            add('delta_p2', SM._f(r2['delta']), bt('delta_p2'), BOOT_METHOD, UNIT_REF, 'Certify-always increment, conditional on a certificate',
                '1', eng + '#delta')
            add('p_cert', SM._f(r1['p_cert']), bt('p_cert'), BOOT_METHOD, UNIT_P, 'P(k >= 29), printed beside Delta', '3', eng + '#p_cert')
            add('mcse', SM._f(r1['p_cert_se']), unit=UNIT_P, desc='Monte Carlo SE of p_cert', rnd='4', src=eng + '#p_cert_se')
            add('v_p1', SM._f(r1['V']), unit=UNIT_P, desc='Validity of P1_exact given a certificate', rnd='3', src=eng + '#V')
            add('v_p2', SM._f(r2['V']), bt('V'), BOOT_METHOD, UNIT_P, 'Validity of P2_exact given a certificate', '3', eng + '#V')
            add('pr', SM._f(r2['p_lower']), bt('PR'), BOOT_METHOD, UNIT_P, "Producer's risk P(certificate and t_c < t0), P2_exact", '3', eng + '#p_lower')
            add('cr', SM._f(r2['p_keep']), bt('CR'), BOOT_METHOD, UNIT_P, 'P(certificate and t0 <= t_c), P2_exact', '3', eng + '#p_keep')
            add('offset', SM._f(r1['offset']), bt('offset_p1'), BOOT_METHOD, UNIT_REF, 'Offset term, P1', '1', eng + '#offset')
            add('discreteness', SM._f(r1['discreteness']), bt('disc_p1'), BOOT_METHOD, UNIT_REF, 'Discreteness term, P1', '1', eng + '#discreteness')
            add('infocost', SM._f(r1['info_cost']), bt('info_p1'), BOOT_METHOD, UNIT_REF, 'Information cost term, P1', '1', eng + '#info_cost')
            add('missed_per1000', SM._f(r1['missed_cohort_cond']), unit='missed referable per 1,000 screened',
                desc='Cohort prevalence, conditional on a certificate', rnd='1', src=eng + '#missed_cohort_cond')
            add('extra_per1000', SM._f(r1['extra_cohort_cond']), unit=UNIT_REF, desc='Extra referrals versus t0, conditional on a certificate',
                rnd='1', src=eng + '#extra_cohort_cond')
            for stat in EB.PAIRED:
                pt, lo, hi = _boot(c, s, n, stat)
                add(stat, pt, (lo, hi), BOOT_METHOD, UNIT_REF if stat.startswith('d_ref') else 'missed referable per 1,000 screened',
                    'Paired difference, P1 minus comparator, same draws', '1', 'runs/p4-%s/bootstrap_%s.csv#point' % (cid, s))
            rows_k1 = [r for r in c['eng'][s] if r['rule'] in E.K1_RULES and r['k1_evaluable'] == 'True']
            if rows_k1:
                add('k1_pass', int(all(r['k1_pass'] == 'True' for r in rows_k1)), unit='indicator', rnd='0',
                    desc='K1 real: every evaluable n passes on P1_exact and P2_exact', src=eng + '#k1_pass', ntok='all')
    # per-backbone medians over seeds (s.1 a), D2 only, and primary-cell rows
    d2 = {cid for cid in cells if decl[cid]['design'] == 'pooled_public'}
    cr = [r for cid, c in cells.items() for r in SM.cell_rows(cid, c, decl[cid])]
    def ids(cid_list):
        """Aggregate rows: contributing run ids and their manifest hashes in the same order (FC3-03); the cells are named in
        support_rule. Each (run_id, freeze_hash) pair is testable against the DECISIONS.md line of that run."""
        cl = sorted(cid_list)
        rids = [os.path.basename(decl[x]['source_run_dir'].replace(chr(92), '/')) for x in cl]
        return ';'.join(rids), ';'.join(cells[x]['run']['manifest_sha256'] for x in cl), 'aggregate of cells: ' + ';'.join(cl)
    d2c = {cid: c for cid, c in cells.items() if cid in d2}

    def agg_rows(rowsets, bbname):
        for r in rowsets:
            if r['stratum'] in s_whole:                          # D-S07-16: a withheld member withholds the aggregate
                B.skipped.append('aggregates for %s (D-S07-16 withheld)' % r['stratum'])
                continue
            co = COHORT[r['stratum']]
            members = [x['cell_id'] for x in cr if x['cell_id'] in d2 and x['stratum'] == r['stratum'] and 'delta_p1' in x
                       and (bbname == 'all' or x['backbone'] == r['backbone'])]
            rid, fz, sup = ids(members)
            wh = (r['stratum'] in s_wh_strata) if bbname == 'all' else s_wh_member.get((r['backbone'], r['stratum']), False)
            for q, v, lo, hi, unit, rnd in (('delta_p1', r['delta_p1_median'], r['delta_p1_min'], r['delta_p1_max'], UNIT_REF, '1'),
                                            ('p_cert', r['p_cert_median'], r['p_cert_min'], r['p_cert_max'], UNIT_P, '3'),
                                            ('s_t0', r['S_t0_median'], r['S_t0_min'], r['S_t0_max'], UNIT_P, '3')):
                if q == 's_t0' and wh:       # a contributing cell with a withheld S(t0): median, min and max would reveal it
                    B.skipped.append('s_t0 aggregate for %s (D-S07-14 withheld)' % r['stratum'])
                    continue
                B.add(q, co, 'pooled_public', r['backbone'], 'median', 'cell' if q == 's_t0' else 'nstar', v, (lo, hi),
                      'range over seeds (min-max)' if bbname != 'all' else 'range over D2 cells (min-max)', unit,
                      'Median over seeds within backbone' if bbname != 'all' else 'Median over all analysed D2 cells', rnd,
                      'runs/summary_backbones.csv', run_id=rid, freeze=fz, n_sites=str(r['n_seeds']), support=sup)
    agg_rows(SM.backbone_rows(cr, d2), 'bb')
    agg_rows(SM.backbone_rows([dict(r, backbone='all') for r in cr], d2), 'all')
    # verdicts and readings (K1 both families, K4, K5 on D2): the numbers the paper quotes, one key each (FC3-01)
    allids = ids(list(cells))
    d2ids = ids(list(d2c)) if d2c else ('', '', '')
    all_strata = {s_ for c in cells.values() for s_ in SM.pops(c)}
    note = (' [%d of %d strata withheld for disclosure (OI-017)]' % (len(s_whole), len(all_strata))) if s_whole else ''   # D-S07-17
    k1 = SM.k1_verdict(cells)
    if k1['verdict'] != 'NOT_EVALUABLE':
        B.add('k1_pass', 'all', 'pooled_public', 'all', 'summary', 'all', int(k1['verdict'] == 'PASS'), None, '', 'indicator',
              'K1 real: every evaluable cell, stratum and n passes on P1_exact and P2_exact (both families)' + note, '0',
              'summary_verdicts.json#K1', run_id=allids[0], freeze=allids[1], support=allids[2], dtok='all')
        B.add('k1_n_fail', 'all', 'pooled_public', 'all', 'summary', 'all', k1['n_fail'], None, '', 'count',
              'Number of evaluable (cell, stratum, n, rule) failures of K1' + note, '0', 'summary_verdicts.json#K1', run_id=allids[0],
              freeze=allids[1], support=allids[2], dtok='all')
    if d2c:
        k4, k5 = SM.k4_reading(d2c), SM.k5_verdict(d2c)         # D-S07-17: verdicts from ALL strata, no per-stratum number
        B.add('k4_state', 'all', 'pooled_public', 'all', 'summary', 'all', K4_CODE[k4['state']], None, '', 'code',
              'K4 state: 0 not evaluable, 1 first sentence holds, 2 producers risk only, 3 neither sentence holds' + note,
              '0', 'summary_verdicts.json#K4', run_id=d2ids[0], freeze=d2ids[1], support=d2ids[2])
        for s_, v in k4['share_cells_below_090'].items():
            if s_ in s_whole:
                continue
            B.add('k4_share_below_090', COHORT[s_], 'pooled_public', 'all', 'summary', 'all', v, None, '', UNIT_P,
                  'Share of D2 cells with S_s(t0) below 0.90', '3', 'summary_verdicts.json#K4', run_id=d2ids[0], freeze=d2ids[1],
                  support=d2ids[2])
        for s_, v in k4['any_cell_min_S_t0'].items():
            if s_ in s_wh_strata or s_ in s_whole:
                continue
            B.add('k4_min_s_t0', COHORT[s_], 'pooled_public', 'all', 'summary', 'all', v, None, '', UNIT_P,
                  'Any-cell minimum of S_s(t0) over D2 cells', '3', 'summary_verdicts.json#K4', run_id=d2ids[0], freeze=d2ids[1],
                  support=d2ids[2])
        if k5['verdict'] != 'NOT_EVALUABLE':
            B.add('k5_pass', 'all', 'pooled_public', 'all', 'summary', 'all', int(k5['verdict'] == 'PASS'), None, '', 'indicator',
                  'K5: every analysed D2 cell keeps the referable minimum in DeepDRiD, mBRSET and one BRSET camera' + note, '0',
                  'summary_verdicts.json#K5', run_id=d2ids[0], freeze=d2ids[1], support=d2ids[2])
        plan = SM.planning_rows(d2c)
        B.add('planning_outside_3se', 'all', 'pooled_public', 'all', 'summary', 'all', sum(1 for x in plan if not x['within_3se']), None,
              '', 'count', 'Planning P(k >= 29) rows outside 3 MC SE of the replicate p_cert (descriptive)', '0',
              'summary_planning_check.csv', run_id=d2ids[0], freeze=d2ids[1], support=d2ids[2])
    dep = SM.s4_departures(cells)
    B.add('s4_departures', 'all', 'pooled_public', 'all', 'summary', 'all', dep['n_departures'], None, '', 'count',
          'Replicate p_cert, V, PR or CR outside 3 MC SE of the exact value (P2_exact rows)', '0', 'summary_verdicts.json#s4_departures',
          run_id=allids[0], freeze=allids[1], support=allids[2], dtok='all')
    if primary_cell:
        if primary_cell not in d2:
            raise ValueError('primary cell must be an analysed D2 cell: %s' % primary_cell)
        c, dr = cells[primary_cell], decl[primary_cell]
        rid = os.path.basename(dr['source_run_dir'].replace(chr(92), '/'))
        fz = c['run']['manifest_sha256']
        k3, h3 = SM.k3_reading(c), SM.h3_reading(c)
        B.add('k3_fires', 'all', dr['design'], dr['backbone'], 'primary', 'nstar', int(k3['fires']), None, '', 'indicator',
              'K3 fires: ratio above 0.5 in both BRSET cameras at the primary cell' + note, '0',
              'runs/p4-%s/engine_*.csv' % primary_cell, run_id=rid, freeze=fz, seed=dr['seed'], fold=dr['fold'],
              cell_id=primary_cell)                                  # D-S07-17: a verdict, shown even if a stratum is withheld
        for s, p in SM.pops(c).items():
            if s in s_whole:
                continue
            co, n = COHORT[s], SM.n_report(p)
            r1 = SM.row_at(c, s, 'P1_exact', n) if n else None
            common = dict(run_id=rid, freeze=fz, seed=dr['seed'], fold=dr['fold'], cell_id=primary_cell, n_used=n,
                          flag='below_nstar' if p['below_nstar'] else '')
            if r1:
                pt, lo, hi = _boot(c, s, n, 'delta_p1')
                B.add('delta_p1', co, dr['design'], dr['backbone'], 'primary', 'nstar', SM._f(r1['delta']), (lo, hi), BOOT_METHOD, UNIT_REF,
                      'Primary cell', '1', 'runs/p4-%s/engine_%s.csv#delta' % (primary_cell, s), **common)
            if s in k3['strata'] and 'lo95' in k3['strata'][s]:
                kk = k3['strata'][s]
                B.add('k3_ratio', co, dr['design'], dr['backbone'], 'primary', 'nstar', kk['point'], (kk['lo95'], kk['hi95']), BOOT_METHOD, 'ratio',
                      'Discreteness over Delta_P1, primary cell', '3', 'runs/p4-%s/bootstrap_%s.csv#k3_ratio_p1' % (primary_cell, s), **common)
            elif s in k3['strata']:
                B.add('k3_ratio', co, dr['design'], dr['backbone'], 'primary', 'nstar', k3['strata'][s]['point'], None, '', 'ratio',
                      'Discreteness over Delta_P1, primary cell', '3', 'runs/p4-%s/engine_%s.csv' % (primary_cell, s), **common)
            if h3.get('status') == 'read' and s in h3['strata']:
                hh = h3['strata'][s]
                B.add('h3_flag', co, dr['design'], dr['backbone'], 'primary', 'nstar', int(hh['h3']), (hh['lo95'], hh['hi95']), BOOT_METHOD, 'indicator',
                      'Lower limit of the Delta_P1 interval above 10 per 1,000', '0', 'runs/p4-%s/bootstrap_%s.csv#delta_p1' % (primary_cell, s), **common)
    return B.rows, B.skipped


def _existing_keys(tables_dir):
    keys = set()
    for f in sorted(set(FILES.values())):
        p = os.path.join(tables_dir, f)
        if os.path.exists(p):
            with open(p, newline='', encoding='utf-8') as fh:
                keys |= {r['key'] for r in csv.DictReader(fh)}
    return keys


def _norm(r):
    return {k: ('' if r.get(k) is None else str(r.get(k))) for k in COLUMNS}


def _existing_rows(tables_dir):
    out = {}
    for f in sorted(set(FILES.values())):
        p = os.path.join(tables_dir, f)
        if os.path.exists(p):
            with open(p, newline='', encoding='utf-8') as fh:
                for r in csv.DictReader(fh):
                    out[r['key']] = (f, r)
    return out


def append_rows(tables_dir, rows):
    """Append rows (dicts with COLUMNS plus `_file`) to the ledger files. IDEMPOTENT: a row identical in every column to the row already
    stored under its key is skipped; a key stored with ANY different column (a differing value), a key stored in another of the four
    files, or a key repeated in the batch refuses the whole write before any file is touched. Existing bytes are kept; files are
    replaced atomically. Returns (files written, n_new, n_skipped)."""
    os.makedirs(tables_dir, exist_ok=True)
    have = _existing_rows(tables_dir)
    seen, conflicts, new_rows, skipped = set(), [], [], 0
    for r in rows:
        k = r['key']
        if k in seen:
            conflicts.append('%s (repeated in the batch)' % k)
        seen.add(k)
        if k in have:
            f, old = have[k]
            if f == r['_file'] and _norm(old) == _norm(r):
                skipped += 1
            else:
                conflicts.append('%s (stored value differs or stored in another file)' % k)
        else:
            new_rows.append(r)
    if conflicts:
        raise FileExistsError('ledger conflict(s), nothing written: %s' % conflicts[:5])
    if not new_rows and all(os.path.exists(os.path.join(tables_dir, f)) for f in set(FILES.values())):
        return [], 0, skipped
    new = {}
    for f in sorted(set(FILES.values())):
        p = os.path.join(tables_dir, f)
        head = b'' if os.path.exists(p) else (','.join(COLUMNS) + '\n').encode('utf-8')
        body = b''
        for r in new_rows:
            if r['_file'] == f:
                import io
                buf = io.StringIO()
                csv.DictWriter(buf, fieldnames=COLUMNS, lineterminator='\n').writerow({k: r[k] for k in COLUMNS})
                body += buf.getvalue().encode('utf-8')
        old = open(p, 'rb').read() if os.path.exists(p) else b''
        new[p] = old + head + body
    for p, data in new.items():
        with open(p + '.part', 'wb') as fh:
            fh.write(data)
        os.replace(p + '.part', p)
    return sorted(new), len(new_rows), skipped


def transcribe(root, runs_dir, tables_dir, primary_cell=None, estimand_version=''):
    rows, skipped = build_rows(root, runs_dir, primary_cell, estimand_version)
    files, n_new, n_skip = append_rows(tables_dir, rows)
    return dict(n_rows=len(rows), n_new=n_new, n_identical_skipped=n_skip, skipped_keys=skipped, files=files)


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--runs-dir', required=True)
    ap.add_argument('--tables-dir', required=True)
    ap.add_argument('--primary-cell')
    ap.add_argument('--estimand-version', required=True)
    a = ap.parse_args(argv)
    print(json.dumps(transcribe(a.root, a.runs_dir, a.tables_dir, a.primary_cell, a.estimand_version), indent=1))


if __name__ == '__main__':
    main()
