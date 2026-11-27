"""P4 analysis engine, part 6: readers from the engine CSVs to the frozen verdicts (PREREG_P3.md s.1 cell summary, s.3 K1 real, s.5 K3,
s.6 K5, s.9 H3, s.10 K1, K4, K5 and the branch inputs; FC-04). CPU only; python -I. Reads only the aggregate outputs of the engine
(engine_<stratum>.csv, bootstrap_<stratum>.csv, run.json); no score or label file.

Verdict rules are the PREREG s.10 text; where the text leaves a case open the reader says so instead of choosing (K4 'neither'
state, the branch label itself, the planning-table cross-check): see ENGINE_FIX_LEs7.md, Round 2, questions.
  K1  : every evaluable cell, stratum and n on P1_exact and P2_exact (D-S07-2) must have k1_pass True (one-sided 95% Clopper-Pearson
        upper bound of V at most 0.055). Any evaluable failure fails K1; no evaluable row means 'not evaluable'.
  K4  : D2 cells only. First sentence (operational reading): for some stratum, the median over seeds of S_s(t0) within at least one D2
        backbone is below 0.90. Second sentence: every D2 cell and stratum has a one-sided 95% exact lower bound of S_s(t0) at least 0.95.
  K5  : D2 strata, K_s x floor(N_s/2) / N_s >= 60; DeepDRiD and mBRSET by their stratum, BRSET if at least one camera stratum passes.
  K3  : primary cell, n*_s, ratio (ii)/Delta_P1 (5 per 1,000 floor) above 0.5 in BOTH BRSET cameras.
  H3  : lower limit of the two-sided 95% outer-bootstrap interval of Delta_P1 above 10 (primary cell, B = 2,000).
"""
import sys, os, csv, json, statistics
sys.path.append(r"<HOME>\AppData\Roaming\Python\Python314\site-packages")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import engine as E
import engine_boot as EB
import engine_drivers as ED
import engine_tables as ET
import engine_disclose as DS

K4_BELOW, K4_LB, K5_MIN, DELTA_MIN = 0.90, 0.95, 60.0, 10.0


def _f(x):
    return float(x) if x not in ('', None) else float('nan')


def _bool(x):
    return {'True': True, 'False': False}.get(x)


def read_cell(run_dir):
    """run.json, engine rows per stratum and (if present) bootstrap rows per stratum of one engine run directory."""
    with open(os.path.join(run_dir, 'run.json')) as fh:
        run = json.load(fh)
    eng, boot = {}, {}
    for s in E.STRATA:
        p = os.path.join(run_dir, 'engine_%s.csv' % s)
        if os.path.exists(p):
            with open(p, newline='') as fh:
                eng[s] = [r for r in csv.DictReader(fh) if r['aggregator'] == 'max']
        b = os.path.join(run_dir, 'bootstrap_%s.csv' % s)
        if os.path.exists(b):
            with open(b, newline='') as fh:
                boot[s] = list(csv.DictReader(fh))
    return dict(run=run, eng=eng, boot=boot, dir=run_dir)


def pops(cell):
    return {p['stratum']: p for p in cell['run']['populations'] if p['aggregator'] == 'max'}


def n_report(pop):
    """n*_s, or floor(N/2) when n*_s is above the cap (flagged below_nstar)."""
    return None if pop['n_star'] in (None, '') else min(int(pop['n_star']), int(pop['N']) // 2)


def row_at(cell, stratum, rule, n):
    hit = [r for r in cell['eng'].get(stratum, []) if r['rule'] == rule and int(r['n']) == int(n)]
    return hit[0] if len(hit) == 1 else None


# ---------------------------------------------------------------------------------------------------------------- verdicts
def k1_verdict(cells):
    """K1 real (PREREG s.3, s.10; D-S07-2). cells: dict cell_id -> read_cell. Both families. Returns a dict."""
    ev, fails, flags = 0, [], 0
    evaluable_strata, all_strata = set(), set()
    for cid, c in cells.items():
        for s, rows in c['eng'].items():
            all_strata.add(s)
            for r in rows:
                if r['rule'] not in E.K1_RULES:
                    continue
                if r['flag_pcert_3se'] == 'True' or r['flag_V_3se'] == 'True':
                    flags += 1
                if r['k1_evaluable'] == 'True':
                    ev += 1
                    evaluable_strata.add(s)
                    if _bool(r['k1_pass']) is False:
                        fails.append(dict(cell_id=cid, stratum=s, n=int(r['n']), rule=r['rule'], k1_ub95=_f(r['k1_ub95'])))
    verdict = 'FAIL' if fails else ('PASS' if ev else 'NOT_EVALUABLE')
    return dict(verdict=verdict, n_evaluable=ev, n_fail=len(fails), failures=fails,
                strata_without_evaluable_cells=sorted(all_strata - evaluable_strata), engine_check_3se_flags=flags)


def s4_departures(cells):
    """PREREG s.4 last paragraph (and s.3 K1 real (i)): every P2_exact row where the replicate p_cert, V, PR (p_lower) or CR (p_keep) lies
    outside 3 Monte Carlo SE of its exact value is listed with BOTH numbers (an observed departure is reported, not hidden)."""
    pairs = (('flag_pcert_3se', 'p_cert', 'p_cert_exact'), ('flag_V_3se', 'V', 'V_exact'), ('flag_PR_3se', 'p_lower', 'PR_exact'),
             ('flag_CR_3se', 'p_keep', 'CR_exact'))
    out, checked = [], 0
    for cid, c in cells.items():
        for s_, rows in c['eng'].items():
            for r in rows:
                if r['rule'] != 'P2_exact':
                    continue
                for flag, rcol, xcol in pairs:
                    if r.get(flag, '') == '':
                        continue
                    checked += 1
                    if r[flag] == 'True':
                        out.append(dict(cell_id=cid, stratum=s_, n=int(r['n']), quantity=rcol, replicate=_f(r[rcol]), exact=_f(r[xcol])))
    return dict(n_checked=checked, n_departures=len(out), departures=out)


def planning_rows(cells):
    """D-S07-11 (2): P(k >= 29) planning columns only, per cell, stratum and n_used (P1_exact rows share p_cert with every rule)."""
    out = []
    for cid, c in cells.items():
        for s_, p in pops(c).items():
            for r in c['eng'].get(s_, []):
                if r['rule'] != 'P1_exact':
                    continue
                chk = ET.check_pcert_against_planning(int(r['n']), float(p['prevalence']), _f(r['p_cert']), int(r['M_prob']))
                out.append(dict(cell_id=cid, stratum=s_, prevalence=p['prevalence'], **chk))
    return out


def k5_verdict(d2cells):
    """K5 (PREREG s.6, s.10): per analysed D2 cell; BRSET passes if at least one camera stratum passes."""
    per, fails = {}, []
    for cid, c in d2cells.items():
        ok = {s: float(p['K']) * (int(p['N']) // 2) / int(p['N']) >= K5_MIN for s, p in pops(c).items()}
        coh = {'DeepDRiD': ok.get('DeepDRiD', False), 'mBRSET': ok.get('mBRSET', False),
               'BRSET': bool(ok.get('BRSET-Canon', False) or ok.get('BRSET-Nikon', False))}
        per[cid] = dict(strata=ok, cohorts=coh)
        if not all(coh.values()):
            fails.append(cid)
    return dict(verdict=('NOT_EVALUABLE' if not d2cells else ('PASS' if not fails else 'FAIL')), cells_failing=fails, per_cell=per)


def k4_reading(d2cells):
    """K4 (PREREG s.10 operational reading). Returns the first-sentence and second-sentence booleans, the state, and the
    descriptive numbers the text asks for (share of D2 cells with S_s(t0) below 0.90, any-cell minimum)."""
    by = {}                      # stratum -> backbone -> list of S_t0
    lbs, allS = [], {}
    meta = {}
    for cid, c in d2cells.items():
        meta[cid] = cid
        for s, p in pops(c).items():
            bb = c['run'].get('backbone')
            by.setdefault(s, {}).setdefault(bb, []).append(float(p['S_t0']))
            lbs.append(float(p['S_t0_cp_lower1']))
            allS.setdefault(s, []).append(float(p['S_t0']))
    med = {s: {bb: statistics.median(v) for bb, v in d.items()} for s, d in by.items()}
    below = {s: sorted(bb for bb, m in d.items() if m < K4_BELOW) for s, d in med.items()}
    first = any(below.values())
    second = bool(lbs) and all(x >= K4_LB for x in lbs)
    state = ('NOT_EVALUABLE' if not lbs else 'FIRST_SENTENCE_HOLDS' if first else
             'PRODUCERS_RISK_ONLY' if second else 'NEITHER_SENTENCE_HOLDS')
    return dict(state=state, first_sentence_holds=first, all_lower_bounds_ge_095=second, strata_with_backbone_median_below_090=below,
                backbone_median_S_t0=med,
                share_cells_below_090={s: float(np.mean([x < K4_BELOW for x in v])) for s, v in allS.items()},
                any_cell_min_S_t0={s: float(min(v)) for s, v in allS.items()})


def k3_reading(cell):
    """K3 at the primary cell (must be D2) and n*_s: point ratio from the engine CSV, interval from the per-resample bootstrap
    ratio when the bootstrap exists; fires only if the point ratio exceeds 0.5 in BOTH BRSET cameras."""
    out, pts = {}, {}
    for s in ('BRSET-Canon', 'BRSET-Nikon'):
        p = pops(cell).get(s)
        n = None if p is None else n_report(p)
        r = None if n is None else row_at(cell, s, 'P1_exact', n)
        if r is None:
            out[s] = dict(n=n, point=float('nan'))
            pts[s] = float('nan')
            continue
        point = EB.k3_ratio(_f(r['discreteness']), _f(r['delta']))
        d = dict(n=n, point=point, delta_p1=_f(r['delta']))
        hit = [b for b in cell['boot'].get(s, []) if int(b['n']) == n and b['stat'] == 'k3_ratio_p1']
        if hit:
            d.update(lo95=_f(hit[0]['lo95']), hi95=_f(hit[0]['hi95']), n_valid=int(hit[0]['n_valid']))
        out[s], pts[s] = d, point
    return dict(fires=EB.k3_fires(pts['BRSET-Canon'], pts['BRSET-Nikon']), strata=out)


def h3_reading(cell):
    """H3 per stratum at the primary cell: needs bootstrap_run.json with primary and B = 2,000, else 'not_available'."""
    p = os.path.join(cell['dir'], 'bootstrap_run.json')
    if not os.path.exists(p):
        return dict(status='not_available', reason='no bootstrap_run.json')
    with open(p) as fh:
        br = json.load(fh)
    if not (br.get('primary') and br.get('B') == EB.PRIMARY_B):
        return dict(status='not_available', reason='bootstrap not run as primary cell at B = %d' % EB.PRIMARY_B)
    out = {}
    for s, pp in pops(cell).items():
        n = n_report(pp)
        hit = [b for b in cell['boot'].get(s, []) if n is not None and int(b['n']) == n and b['stat'] == 'delta_p1']
        if hit:
            lo, hi = _f(hit[0]['lo95']), _f(hit[0]['hi95'])
            out[s] = dict(n=n, lo95=lo, hi95=hi, h3=EB.h3_flag((lo, hi)))
    return dict(status='read', strata=out)


# ---------------------------------------------------------------------------------------------------------------- tables
def cell_rows(cid, c, decl):
    """One row per cell x stratum at n*_s (or floor(N/2)): the s.1 estimand with p_cert beside it, S_s(t0) with its exact interval,
    validity and K1 state of the two exact rules. `decl`: the CELLS_DECLARED row."""
    out = []
    for s, p in pops(c).items():
        n = n_report(p)
        r1 = None if n is None else row_at(c, s, 'P1_exact', n)
        r2 = None if n is None else row_at(c, s, 'P2_exact', n)
        half = int(p['N']) // 2
        row = dict(cell_id=cid, design=decl['design'], backbone=decl['backbone'], seed=decl['seed'], fold=decl['fold'], stratum=s,
                   N=p['N'], K=p['K'], prevalence=p['prevalence'], n_star=p['n_star'], n_report=n,
                   below_nstar=bool(p['below_nstar']), K5_pass=float(p['K']) * half / int(p['N']) >= K5_MIN, S_t0=p['S_t0'],
                   S_t0_cp_lo=p['S_t0_cp_lo'], S_t0_cp_hi=p['S_t0_cp_hi'], S_t0_cp_lower1=p['S_t0_cp_lower1'], t_star=p['t_star'])
        if r1 and r2:
            row.update(p_cert=_f(r1['p_cert']), delta_p1=_f(r1['delta']), delta_p1_uncond=_f(r1['delta_uncond']),
                       delta_p2=_f(r2['delta']), V_p1=_f(r1['V']), V_p2=_f(r2['V']), V_exact_p2=_f(r2['V_exact']),
                       k1_pass_p1=r1['k1_pass'], k1_pass_p2=r2['k1_pass'], k1_evaluable_p2=r2['k1_evaluable'])
        out.append(row)
    return out


def backbone_rows(rows, d2_ids):
    """s.1 (a): per D2 backbone and stratum, the median over seeds with the min-max range of Delta_P1 and p_cert at n*_s.
    Seeds are analysed separately, never the best seed, no ensemble, no ranking."""
    g = {}
    for r in rows:
        if r['cell_id'] in d2_ids and 'delta_p1' in r:
            g.setdefault((r['backbone'], r['stratum']), []).append(r)
    out = []
    for (bb, s), v in sorted(g.items()):
        d = [x['delta_p1'] for x in v]
        pc = [x['p_cert'] for x in v]
        out.append(dict(backbone=bb, stratum=s, n_seeds=len(v), delta_p1_median=statistics.median(d), delta_p1_min=min(d),
                        delta_p1_max=max(d), p_cert_median=statistics.median(pc), p_cert_min=min(pc), p_cert_max=max(pc),
                        S_t0_median=statistics.median([float(x['S_t0']) for x in v]), S_t0_min=min(float(x['S_t0']) for x in v),
                        S_t0_max=max(float(x['S_t0']) for x in v)))
    return out


def summarize(root, runs_dir, out_dir, primary_cell=None):
    """Read every analysed cell under runs_dir (p4-<cell_id> with run.json), check that all of them ran on the engine files now on
    disk (PermissionError otherwise), and write summary_cells.csv, summary_backbones.csv and summary_verdicts.json into out_dir
    (refuses to overwrite). Declared cells without a run directory are listed as missing (PREREG s.8)."""
    root = os.path.abspath(root)
    with open(os.path.join(root, 'research', 'prereg', 'CELLS_DECLARED.csv'), newline='') as fh:
        decl = {r['cell_id']: r for r in csv.DictReader(fh)}
    cells, missing = {}, []
    for cid in decl:
        d = os.path.join(runs_dir, 'p4-' + cid)
        if os.path.exists(os.path.join(d, 'run.json')):
            cells[cid] = read_cell(d)
            cells[cid]['run']['backbone'] = decl[cid]['backbone']
        else:
            missing.append(cid)
    if not cells:
        raise FileNotFoundError('no analysed cell under %s' % runs_dir)
    disk = {rel: E.SC.sha_file(os.path.join(root, rel)) for rel in E.engine_files(root)}
    for cid, c in cells.items():
        if c['run']['engine_files'] != disk:
            raise PermissionError('cell %s was run on different engine files than the ones on disk' % cid)
    d2 = {cid: c for cid, c in cells.items() if decl[cid]['design'] == 'pooled_public'}
    rows = [r for cid, c in cells.items() for r in cell_rows(cid, c, decl[cid])]
    verdicts = dict(n_declared=len(decl), n_analysed=len(cells), n_analysed_d2=len(d2), missing_cells=missing,
                    K1=k1_verdict(cells), K4=k4_reading(d2), K5=k5_verdict(d2), primary_cell=primary_cell,
                    s4_departures=s4_departures(cells),
                    note='branch label not chosen here (PREREG s.10 branch table, D-S07-11 (1)); planning cross-check covers the '
                         'P(k >= 29) columns only, P(keep) columns are not cross-checked (D-S07-11 (2))')
    facts = {(cid, s_): DS.facts_from_cell(c, s_) for cid, c in cells.items() for s_ in pops(c)}
    plan = planning_rows(cells)
    verdicts['planning_pcert_check'] = dict(status='descriptive', n_rows=len(plan), n_outside_3se=sum(1 for r in plan if not r['within_3se']))
    if primary_cell:
        if primary_cell not in d2:
            raise ValueError('primary cell must be an analysed D2 cell: %s' % primary_cell)
        verdicts['K3'] = k3_reading(d2[primary_cell])
        verdicts['H3'] = h3_reading(d2[primary_cell])
    delta_ge10 = {}
    for r in rows:
        if r['cell_id'] in d2 and 'delta_p1' in r:
            delta_ge10.setdefault(r['stratum'], []).append(r['delta_p1'] >= DELTA_MIN)
    verdicts['delta_p1_ge_10_share_of_d2_cells_at_nstar'] = {s: float(np.mean(v)) for s, v in delta_ge10.items()}
    bb = backbone_rows(rows, set(d2))
    wh = {}
    for r in rows:
        if r['cell_id'] in d2 and 'delta_p1' in r:
            k = (r['backbone'], r['stratum'])
            wh[k] = wh.get(k, False) or facts[(r['cell_id'], r['stratum'])].s_withheld
    wh_strata = {s_ for (cid, s_), f in facts.items() if cid in d2 and f.s_withheld}
    whole_strata = {s_ for (cid, s_), f in facts.items() if f.k_withheld}
    whole_member = {}
    for r in rows:
        if r['cell_id'] in d2 and 'delta_p1' in r:
            kk = (r['backbone'], r['stratum'])
            whole_member[kk] = whole_member.get(kk, False) or facts[(r['cell_id'], r['stratum'])].k_withheld
    verdicts['K4'] = DS.k4_shared(verdicts['K4'], wh_strata)
    verdicts = DS.verdicts_shared(verdicts, whole_strata, len({s_ for (_, s_) in facts}))
    verdicts['disclosure'] = 'D-S07-14: counts 0 or >= 11, allowlisted fields, withheld totals and rates (engine_disclose.py)'
    os.makedirs(out_dir, exist_ok=True)
    paths = {k: os.path.join(out_dir, k) for k in ('summary_cells.csv', 'summary_backbones.csv', 'summary_planning_check.csv',
                                                   'summary_verdicts.json')}
    for p in paths.values():
        if os.path.exists(p):
            raise FileExistsError(p)
    ET.write_csv(paths['summary_cells.csv'], [DS.cell_row_shared(r, facts[(r['cell_id'], r['stratum'])]) for r in rows])
    ET.write_csv(paths['summary_backbones.csv'], DS.backbone_shared(bb, wh, whole_member))
    if plan:
        ET.write_csv(paths['summary_planning_check.csv'],
                     [x for x in (DS.planning_row_shared(r, facts[(r['cell_id'], r['stratum'])]) for r in plan) if x is not None]
                     + [dict(cell_id=c_, stratum=s_, disclosure=DS.LABEL) for (c_, s_), f in sorted(facts.items()) if f.k_withheld])
    with open(paths['summary_verdicts.json'] + '.part', 'w') as fh:
        json.dump(verdicts, fh, indent=1, default=str)
    os.replace(paths['summary_verdicts.json'] + '.part', paths['summary_verdicts.json'])
    return verdicts


def publish_cell(run_dir, out_dir):
    """Shared versions of the per-cell extras (D-S07-14): table1_shared.csv, bar11_shared_<stratum>.csv, c3d_shared_<stratum>.csv,
    c3e_shared_<stratum>.csv in out_dir, from the EXACT files of the run directory through engine_disclose (allowlist, counts 0 or at
    least 11, withheld totals and rates). Refuses to overwrite; a raw file that is absent is skipped."""
    cell = read_cell(run_dir)
    os.makedirs(out_dir, exist_ok=True)
    facts = {s: DS.facts_from_cell(cell, s) for s in pops(cell)}
    written = []

    def rows_of(name):
        p = os.path.join(run_dir, name)
        if not os.path.exists(p):
            return None
        with open(p, newline='') as fh:
            return list(csv.DictReader(fh))

    def out(name, rows):
        p = os.path.join(out_dir, name)
        if os.path.exists(p):
            raise FileExistsError(p)
        ET.write_csv(p, rows)
        written.append(p)
    t1 = rows_of('table1.csv')
    if t1 is not None:
        out('table1_shared.csv', [DS.table1_shared(r, facts[r['stratum']]) for r in t1])
    for s, f in facts.items():
        b = rows_of('bar11_%s.csv' % s)
        if b is not None:
            raw = [dict(r, n_referable=int(r['n_referable']), n_missed=int(r['n_missed'])) for r in b]
            out('bar11_shared_%s.csv' % s, DS.bar11_shared(raw, f.N)[0])
        d = rows_of('c3d_%s.csv' % s)
        if d is not None:
            out('c3d_shared_%s.csv' % s, [x for x in (DS.c3d_shared(r, f) for r in d) if x is not None]
                or [dict(disclosure=DS.LABEL)])
        e = rows_of('c3e_%s.csv' % s)
        if e is not None:
            out('c3e_shared_%s.csv' % s, [x for x in (DS.c3e_shared(r, f) for r in e) if x is not None]
                or [dict(disclosure=DS.LABEL)])
    return written
