"""P4 analysis engine, part 9: the ONE disclosure function behind every shared output of a credentialed stratum (DEVIATIONS D-S07-14;
OWNER_INSTRUCTIONS OI-017). CPU only; python -I. Raw outputs under runs\\p4-<cell>\\ stay exact (git-ignored, never shared); every shared
writer (Table 1, BAR-11, C3d, C3e, summary_cells, summary_backbones, summary_planning_check, summary_verdicts, the ledger) calls the
functions below.

Rules (D-S07-14):
 (1) ALLOWLIST: a shared row carries only the fields of ALLOW[<output>], in that order; unknown fields are dropped.
 (2) Every count shown is 0 or at least 11. A count of 1 to 10 prints '<11'.
 (3) WITHHOLD-THE-TOTAL: if any cell of a group is hidden, the group total and every shown cell that, with the remaining shown values,
     would pin a hidden cell are withheld ('suppressed'; no perturbation, no rounding). Groups: the referable grade cells (total K, which
     is also the Table 1 K and so is withheld in every output), the missed-by-grade cells at each threshold (total missed; and the
     sensitivity S(t0), which implies the t0 missed total, so it is withheld too), N and K (N - K).
 (4) DERIVED COUNTS: a shown rate with a derivable denominator (S(t0) with K; sensitivity within a grade with the grade count; referrals per
     1,000 at t0 with N; prevalence with N) implies a numerator and a complement; if either is 1 to 10 the rate is withheld. Probabilities
     over calibration draws (p_cert, V, PR, CR and their bootstrap intervals) and expectations over draws (Delta, paired differences,
     decomposition terms, benefit means) are not patient counts and are exempt.
Open strata (DeepDRiD) follow the same code path; the rule only bites when a count lies in 1..10.
"""
import sys, os, csv, math
sys.path.append(r"<HOME>\AppData\Roaming\Python\Python314\site-packages")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import engine as E

SMALL = 11
LOW, SUPP = '<11', 'suppressed'
GRADES = ('2', '3', '4')
ALLOW = {
    'table1': ['stratum', 'N_patients', 'K_referable', 'prevalence', 'images_per_patient', 'n_star', 'n_star_above_pool', 'K5_pass',
               'S_t0', 'S_t0_lo95', 'S_t0_hi95', 'S_t0_lower1', 'ref_ties_at_t0', 'camera', 'country', 'grading_scheme',
               'leakage_screen', 'ungradable', 'both_camera_brset'],
    'bar11': ['threshold', 'grade', 'n_referable', 'n_missed', 'miss_share', 'lo95', 'hi95'],
    'c3d': ['panel', 'B', 'reps', 'cohort', 'p_cert', 'n_used', 'miss_share', 'referrals_per_1000', 'labels_audit', 'labels_phase1'],
    'c3e': ['arm', 'n', 'p_cert', 'V', 'miss_share_P1', 'referrals_per_1000', 'images_per_referable_patient', 'icc', 'design_effect'],
    'summary_cells': ['cell_id', 'design', 'backbone', 'seed', 'fold', 'stratum', 'N', 'K', 'prevalence', 'n_star', 'n_report',
                      'below_nstar', 'K5_pass', 'S_t0', 'S_t0_cp_lo', 'S_t0_cp_hi', 'S_t0_cp_lower1', 'p_cert', 'delta_p1',
                      'delta_p1_uncond', 'delta_p2', 'V_p1', 'V_p2', 'V_exact_p2', 'k1_pass_p1', 'k1_pass_p2', 'k1_evaluable_p2'],
    'summary_backbones': ['backbone', 'stratum', 'n_seeds', 'delta_p1_median', 'delta_p1_min', 'delta_p1_max', 'p_cert_median',
                          'p_cert_min', 'p_cert_max', 'S_t0_median', 'S_t0_min', 'S_t0_max'],
    'planning_check': ['cell_id', 'stratum', 'prevalence', 'plan_pi', 'n_used', 'binomial_pcert', 'replicate_pcert', 'se', 'within_3se',
                       'status'],
}
LABEL = 'withheld for disclosure (OI-017)'
for _k in ALLOW:                                    # D-S07-16: the label column of a withheld stratum
    ALLOW[_k] = ALLOW[_k] + ['disclosure']
IDS = {'table1': ['stratum', 'camera', 'country', 'grading_scheme', 'leakage_screen'],
       'summary_cells': ['cell_id', 'design', 'backbone', 'seed', 'fold', 'stratum'],
       'summary_backbones': ['backbone', 'stratum'], 'planning_check': ['cell_id', 'stratum'], 'bar11': ['threshold', 'grade'],
       'c3d': [], 'c3e': []}
S_FIELDS = ('S_t0', 'S_t0_lo95', 'S_t0_hi95', 'S_t0_lower1', 'S_t0_cp_lo', 'S_t0_cp_hi', 'S_t0_cp_lower1')
# every field that is a function of K_s or N_s (D-S07-15 b): withheld whenever K_s or N_s is withheld, in every shared writer
K_FIELDS = ('prevalence', 'n_star', 'n_report', 'below_nstar', 'n_star_above_pool', 'K5_pass', 'V_exact_p2')
LEDGER_K_QUANTITIES = ('k_ref', 'n_star', 'n_used', 'k5_pass', 'missed_per1000', 'extra_per1000')   # plus d_miss_*
LEDGER_S_QUANTITIES = ('s_t0',)
LEDGER_Q_QUANTITIES = ('q_t0',)


def hid(v):
    """A patient count in 1..10."""
    try:
        return float(v) == int(float(v)) and 0 < int(float(v)) < SMALL and not isinstance(v, bool)
    except (TypeError, ValueError):
        return False


def allow(output, row):
    """Rule (1): keep only the allowlisted fields, in order; fields absent from the row are not invented."""
    return {k: row[k] for k in ALLOW[output] if k in row}


def whole(output, row):
    """D-S07-16 WHOLE-STRATUM RULE: identifiers plus the label only (every value field withheld)."""
    out = {k: row[k] for k in IDS[output] if k in row}
    out['disclosure'] = LABEL
    return out


def count(v, withheld=False):
    """Rules (2), (3) for one count cell."""
    if withheld:
        return LOW if hid(v) else SUPP
    return LOW if hid(v) else v


# ---------------------------------------------------------------------------------------------------------------- BAR-11
def _grade(g):
    return str(int(float(g))) if str(g) not in ('all',) else 'all'


def _merge_groups(n_g, x_g, thresholds):
    """D-S07-15 (a), COLLAPSE FIRST: a grade group with a hidden cell (n, missed x at any threshold, or caught n - x in 1..10) is merged with
    its adjacent referable grade group (grade 4 with 3, grade 3 with 4, grade 2 with 3); repeated while a hidden group and a partner
    remain. Returns a list of grade lists."""
    groups = [[2], [3], [4]]

    def bad(gr):
        n = sum(n_g[g] for g in gr)
        if hid(n):
            return True
        return any(hid(sum(x_g[t][g] for g in gr)) or hid(n - sum(x_g[t][g] for g in gr)) for t in thresholds)
    for _ in range(3):
        hb = [gr for gr in groups if bad(gr)]
        if not hb or len(groups) == 1:
            break
        gr = hb[0]
        if 4 in gr and 3 not in gr:
            want = 3
        elif 3 in gr and 4 not in gr:
            want = 4
        elif 3 in gr:
            want = 2
        else:
            want = 3
        partner = [q for q in groups if want in q][0]
        groups = sorted([q for q in groups if q is not gr and q is not partner] + [sorted(gr + partner)], key=min)
    return groups


def bar11_shared(raw, N=None):
    """Shared BAR-11 rows from the EXACT rows of fn_audit. Hidden grade cells are first collapsed into the adjacent referable grade
    (D-S07-15 a; the `grade` label states the merge, e.g. '3+4'); only a merged group that is still hidden triggers rule (3). Returns
    (rows, info) with info = dict(any_n_hidden, n_blocked, x_withheld = {threshold: bool}, groups)."""
    raw = [dict(r, grade=_grade(r['grade'])) for r in raw]
    thresholds = list(dict.fromkeys(r['threshold'] for r in raw))
    n_g = {int(r['grade']): int(r['n_referable']) for r in raw if r['grade'] in GRADES}
    x_g = {t: {int(r['grade']): int(r['n_missed']) for r in raw if r['threshold'] == t and r['grade'] in GRADES} for t in thresholds}
    groups = _merge_groups(n_g, x_g, thresholds)
    K = sum(n_g.values())
    gn = {tuple(gr): sum(n_g[g] for g in gr) for gr in groups}
    any_n_hidden = any(hid(v) for v in gn.values())
    n_blocked = any_n_hidden or hid(K) or (N is not None and (hid(N - K) or hid(N)))   # a hidden K or N-K must not leak via the sum
    out, xw = [], {}
    for t in thresholds:
        x = {tuple(gr): sum(x_g[t][g] for g in gr) for gr in groups}
        c = {k: gn[k] - x[k] for k in x}
        x_with = {k: hid(x[k]) or hid(c[k]) for k in x}
        X = sum(x.values())
        tot_x_with = any(x_with.values()) or hid(X) or hid(K - X)
        xw[t] = tot_x_with
        for k in list(gn) + ['all']:
            if k == 'all':
                n_cell = SUPP if n_blocked else (K if not hid(K) else LOW)
                x_cell = SUPP if tot_x_with else X
                share_ok, label, sh, lo, hi = (not n_blocked) and (not tot_x_with), 'all', None, None, None
                nn, xx = K, X
            else:
                label = '+'.join(str(g) for g in k)
                n_cell = (LOW if hid(gn[k]) else SUPP) if n_blocked else gn[k]
                x_cell = (LOW if hid(x[k]) else SUPP) if x_with[k] else x[k]
                share_ok = (not n_blocked) and (not x_with[k]) and not hid(gn[k])
                nn, xx = gn[k], x[k]
            if share_ok and nn:
                lo, hi = E.cp_interval(int(xx), int(nn))
                sh = xx / nn
            row = dict(threshold=t, grade=label, n_referable=n_cell, n_missed=x_cell, miss_share=sh if (share_ok and nn) else '',
                       lo95=lo if (share_ok and nn) else '', hi95=hi if (share_ok and nn) else '')
            if n_blocked:                                  # D-S07-16: K or N withheld after the collapse: no value field of the stratum
                row.update(n_referable=LOW if hid(row['n_referable']) else SUPP, n_missed=LOW if hid(row['n_missed']) else SUPP,
                           miss_share='', lo95='', hi95='', disclosure=LABEL)
            out.append(allow('bar11', row))
    return out, dict(any_n_hidden=any_n_hidden, n_blocked=n_blocked, x_withheld=xw, groups=groups)


# ---------------------------------------------------------------------------------------------------------------- facts per stratum
class Facts:
    """What decides the withholding for one stratum of one cell: N, K, the referable count below t0 (J) and the flagged count at t0
    (from run.json populations), plus the exact BAR-11 rows when the extras were run."""
    def __init__(self, N, K, J, Q_t0, bar11_raw=None):
        self.N, self.K, self.J = int(N), int(K), int(J)
        self.flagged = int(round(float(Q_t0) * self.N / 1000.0))
        self.bar11, self.b11info = (None, None)
        if bar11_raw:
            self.bar11, self.b11info = bar11_shared(bar11_raw, self.N)
        n_hid = bool(self.b11info and self.b11info['n_blocked'])
        self.n_hidden = hid(self.N)
        self.k_withheld = hid(self.K) or hid(self.N - self.K) or self.n_hidden or n_hid
        x_t0 = bool(self.b11info and self.b11info['x_withheld'].get('t0', False))
        # S(t0) implies the t0 missed total J and K - J: withheld when either is 1..10, when K is withheld, or when a grade cell of
        # the t0 missed counts is hidden (S(t0) with K would pin it)
        self.s_withheld = self.k_withheld or hid(self.J) or hid(self.K - self.J) or x_t0
        self.q_withheld = hid(self.flagged) or hid(self.N - self.flagged) or self.n_hidden


def facts_from_cell(cell, stratum):
    """Facts from a read cell (engine_summary.read_cell): run.json populations and bar11_<stratum>.csv when present."""
    p = [x for x in cell['run']['populations'] if x['stratum'] == stratum and x['aggregator'] == 'max'][0]
    raw = None
    f = os.path.join(cell['dir'], 'bar11_%s.csv' % stratum)
    if os.path.exists(f):
        with open(f, newline='') as fh:
            raw = [dict(r, grade=r['grade'], n_referable=int(r['n_referable']), n_missed=int(r['n_missed']),
                        miss_share=r['miss_share'], lo95=r['lo95'], hi95=r['hi95']) for r in csv.DictReader(fh)]
    return Facts(p['N'], p['K'], p['J'], p['Q_t0'], raw)


# ---------------------------------------------------------------------------------------------------------------- table writers
def table1_shared(row, f):
    """Shared Table 1 row from the exact row (engine_tables.table1) and the stratum facts."""
    r = dict(row)
    if f.k_withheld:
        return whole('table1', r)
    r['N_patients'] = LOW if hid(f.N) else r['N_patients']
    r['K_referable'] = (LOW if hid(f.K) else SUPP) if f.k_withheld else r['K_referable']
    if f.k_withheld:
        for k in K_FIELDS:
            r[k] = ''
    if f.s_withheld:
        for k in S_FIELDS:
            r[k] = ''
    if hid(r.get('ref_ties_at_t0')):
        r['ref_ties_at_t0'] = LOW
    if hid(r.get('ungradable')):
        r['ungradable'] = LOW
    return allow('table1', r)


def cell_row_shared(row, f):
    """Shared summary_cells row (per cell and stratum)."""
    r = dict(row)
    if f.k_withheld:
        return whole('summary_cells', r)
    r['N'] = LOW if hid(f.N) else r['N']
    r['K'] = (LOW if hid(f.K) else SUPP) if f.k_withheld else r['K']
    for k in K_FIELDS:
        if f.k_withheld and k in r:
            r[k] = ''
    for k in S_FIELDS:
        if f.s_withheld and k in r:
            r[k] = ''
    return allow('summary_cells', r)


def planning_row_shared(row, f):
    """None (row dropped) for a stratum whose K or N is withheld unless n lies on the fixed grid: the row at n*_s (or at the cap) is a
    function of K_s."""
    r = dict(row)
    if f.k_withheld:
        return None                                        # D-S07-16: the caller writes one identifier row with the label
    return allow('planning_check', r)


def c3d_shared(row, f):
    r = dict(row)
    if f.k_withheld:
        return None
    if hid(r.get('cohort')):
        r['cohort'] = LOW
    return allow('c3d', r)


def c3e_shared(row, f):
    r = dict(row)
    if f.k_withheld:                       # D-S07-16: no value field and no n list of a withheld stratum
        return None
    return allow('c3e', r)


def ledger_withheld(q, f):
    """One withheld-quantity rule for the ledger builder: True if the quantity (key prefix) must not be written for this stratum."""
    if f.k_withheld:                                       # D-S07-16: a withheld stratum carries no value row at all
        return True
    if q in LEDGER_K_QUANTITIES or q.startswith('d_miss'):
        return f.k_withheld
    if q in LEDGER_S_QUANTITIES:
        return f.s_withheld
    if q in LEDGER_Q_QUANTITIES:
        return f.q_withheld
    return False


def backbone_shared(rows, withheld_by_member, whole_by_member=None):
    """Shared per-backbone rows: the S(t0) median, minimum and maximum are withheld when any contributing (cell, stratum) has its
    S(t0) withheld (the extreme or the median would otherwise reveal that cell's numerator). withheld_by_member: {(backbone,
    stratum): bool}."""
    out = []
    for r in rows:
        r = dict(r)
        if (whole_by_member or {}).get((r['backbone'], r['stratum']), False):      # D-S07-16: a withheld member contributes
            out.append(whole('summary_backbones', r))
            continue
        if withheld_by_member.get((r['backbone'], r['stratum']), False):
            for k in ('S_t0_median', 'S_t0_min', 'S_t0_max'):
                r[k] = ''
        out.append(allow('summary_backbones', r))
    return out


def verdicts_shared(v, whole_strata, m=None):
    """D-S07-16 for summary_verdicts.json: entries of a withheld stratum (K4 numbers and flags, K5 strata, K1 failures, s.4 departures, K3 and
    H3 strata) are dropped; the withheld strata are listed with the label."""
    out = dict(v)
    ws = set(whole_strata)
    k4 = dict(out['K4'])
    for key in ('strata_with_backbone_median_below_090', 'backbone_median_S_t0', 'share_cells_below_090', 'any_cell_min_S_t0'):
        if key in k4:
            k4[key] = {s: x for s, x in k4[key].items() if s not in ws}
    note = ('%d of %d strata withheld for disclosure (OI-017)' % (len(ws), m)) if (ws and m) else ''
    if ws:                                           # D-S07-17: verdicts from all strata, shown, with the note; no per-stratum value
        k4['note'] = note
    out['K4'] = k4
    k5 = dict(out['K5'])
    if ws:
        k5['note'] = note
    k5['per_cell'] = {c: dict(d, strata={s: b for s, b in d['strata'].items() if s not in ws}) for c, d in k5['per_cell'].items()}
    out['K5'] = k5
    k1 = dict(out['K1'])
    k1['failures'] = [dict(x, k1_ub95='') for x in k1['failures'] if x['stratum'] not in ws] + \
                     [dict(cell_id=x['cell_id'], stratum=x['stratum'], disclosure=LABEL) for x in k1['failures'] if x['stratum'] in ws]
    if ws:
        k1['note'] = note
    out['K1'] = k1
    dep = dict(out['s4_departures'])
    dep['departures'] = [x for x in dep['departures'] if x['stratum'] not in ws]
    out['s4_departures'] = dep
    for key in ('K3', 'H3'):
        if key in out and isinstance(out[key], dict) and 'strata' in out[key]:
            out[key] = dict(out[key], strata={s: x for s, x in out[key]['strata'].items() if s not in ws})
    for key in ('K3', 'H3'):
        if ws and key in out and isinstance(out[key], dict):
            out[key] = dict(out[key], note=note)
    key = 'delta_p1_ge_10_share_of_d2_cells_at_nstar'               # per-stratum share (FC6-01)
    if key in out:
        out[key] = {s: x for s, x in out[key].items() if s not in ws}
    out['whole_stratum_withheld'] = {s: LABEL for s in sorted(ws)}
    return out


def k4_shared(k4, withheld_strata):
    """Shared K4 reading: per-stratum numbers (backbone medians and the any-cell minimum of S(t0)) are dropped for strata with a
    withheld member; the state, the booleans and the shares of cells are not patient counts."""
    out = dict(k4)
    out['backbone_median_S_t0'] = {s: v for s, v in k4['backbone_median_S_t0'].items() if s not in withheld_strata}
    out['any_cell_min_S_t0'] = {s: v for s, v in k4['any_cell_min_S_t0'].items() if s not in withheld_strata}
    out['withheld_strata'] = sorted(withheld_strata)
    return out
