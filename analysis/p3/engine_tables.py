"""P4 analysis engine, part 3: comparators that need source rows, planning table, C3d audit, C3e image-versus-patient replication,
BAR-11 false-negative audit, Table 1 descriptives (PREREG_P3.md s.2 comparators 9-10, s.9; ENGINE_SPEC_P4.md s.5). CPU only;
python -I. Aggregates only; any patient count between 1 and 10 is printed as '<11' except the both-camera count, which
strata_counts.both_text writes ('fewer than 11') as the PREREG names it.

`logit_k2` and the default 0.5 threshold: SCOREBANK-SPEC.md ("Lane answers": p_ref = sigmoid(logit_k2) per row; shared\\scorebank\\
SCOREBANK-SPEC.md line 36) defines the score as the logit of the referral probability, so probability 0.5 corresponds to
logit_k2 = 0.0 exactly. Image-level source scores are used for D2, patient-max scores for D4, as in make_t0.py.
"""
import sys, os, csv, json
sys.path.append(r"<HOME>\AppData\Roaming\Python\Python314\site-packages")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.stats import binom
import engine as E
import risk_exact as R
import make_t0
import strata_counts as SC

DEFAULT05_LOGIT = 0.0
PLAN_PI = (0.04, 0.05, 0.07, 0.10, 0.15, 0.20, 0.25)
SMALL = 11


# ---------------------------------------------------------------------------------------------------------------- small cells
def small(x):
    """Counts of 1 to 10 patients are suppressed (ENGINE_SPEC s.6 item 9). Zero is shown."""
    return '<11' if isinstance(x, (int, np.integer)) and 0 < int(x) < SMALL else x


def suppress_row(row, count_fields):
    out = dict(row)
    for f in count_fields:
        out[f] = small(row[f])
    return out


# ---------------------------------------------------------------------------------------------------------------- source thresholds
def source_rows(parquet_path, design, run_id, fold=None, allow=None, reader=None):
    """Source-only rows through the make_t0 allow-list (same read filter; a returned row outside it raises PermissionError).
    Returns (score, ref, unit): D2 image level; D4 patient level (max score, any grade >= 2). `reader(path, cols, filter)` is
    injectable for tests; the default is the pyarrow read used by make_t0."""
    allow = make_t0.ALLOW[design] if allow is None else allow
    if design not in make_t0.ALLOW or not set(allow) <= set(make_t0.ALLOW[design]):
        raise PermissionError('dataset allow-list violated: %s' % (allow,))
    import pyarrow.compute as pc
    flt = (pc.field('split_role') == 'select') & pc.field('dataset').isin(list(allow)) & (pc.field('run_id') == run_id)
    if design == 'brset_src_cv':
        if fold is None or fold == '':
            raise ValueError('D4 needs the cell fold')
        flt = flt & (~pc.field('oof')) & (pc.field('fold') == int(fold))
    if reader is None:
        import pyarrow.parquet as pq
        d = pq.read_table(parquet_path, columns=make_t0.COLS, filters=flt).to_pandas()
    else:
        d = reader(parquet_path, make_t0.COLS, flt)
    if len(d):
        bad = (not set(d['dataset']) <= set(allow)) or (not (d['split_role'] == 'select').all())
        if design == 'brset_src_cv':
            bad = bad or bool(d['oof'].any()) or bool((d['fold'] != int(fold)).any())
        if bad:
            raise PermissionError('non-source rows returned')
    d = d[(~d['train_excluded']) & d['icdr_grade'].notna() & d['gradable'] & d['has_label']]
    if design == 'pooled_public':
        return d['logit_k2'].to_numpy('float64'), (d['icdr_grade'] >= 2).to_numpy(), 'image'
    g = d.groupby('patient_id').agg(sc=('logit_k2', 'max'), mg=('icdr_grade', 'max'))
    return g['sc'].to_numpy('float64'), (g['mg'] >= 2).to_numpy(), 'patient'


def youden_threshold(score, ref):
    """Maximum-Youden threshold on source rows: refer when score >= t; t maximises sensitivity + specificity - 1 over the
    observed score values; ties go to the LARGER threshold (stated rule)."""
    score = np.asarray(score, 'float64')
    ref = np.asarray(ref, bool)
    sr, sn = np.sort(score[ref]), np.sort(score[~ref])
    cand = np.unique(score)
    sens = (len(sr) - np.searchsorted(sr, cand, side='left')) / len(sr)
    spec = np.searchsorted(sn, cand, side='left') / len(sn)
    j = sens + spec - 1.0
    best = np.nonzero(j == j.max())[0].max()
    return float(cand[best])


def source_fixed_thresholds(parquet_path, design, run_id, fold=None, reader=None):
    score, ref, unit = source_rows(parquet_path, design, run_id, fold, reader=reader)
    return dict(youden=youden_threshold(score, ref), default05=DEFAULT05_LOGIT, unit=unit, n_units=int(len(score)))


# ---------------------------------------------------------------------------------------------------------------- planning table
def p_keep_binom(n, pi, s_t0):
    """P(k >= k_min and t0 <= t_c) with k ~ Binomial(n, pi) and each referable below t0 with probability 1 - s_t0 (the infinite
    population limit; equals risk_exact.risks(..., finite=False)['CR'] when J/K = 1 - s_t0)."""
    lo = max(R.KMIN, int(binom.ppf(1e-12, n, pi)))
    hi = int(binom.ppf(1 - 1e-12, n, pi))
    tot = 0.0
    for k in range(lo, hi + 1):
        tot += binom.pmf(k, n, pi) * binom.cdf(E.rk_of(k) - 1, k, 1 - s_t0)
    return tot


def n_for_keep(pi, s_t0, target=0.80, nmax=60000):
    """Smallest n with P(keep) >= target; also reports whether any larger n within 100 dips below the target (discreteness)."""
    n = R.nstar(pi, 0.5)
    while n <= nmax:
        if p_keep_binom(n, pi, s_t0) >= target:
            dip = any(p_keep_binom(m, pi, s_t0) < target for m in range(n + 1, n + 101, 5))
            return n, dip
        n += 1
    return None, None


def planning_table(pis=PLAN_PI, s_t0s=(0.95, 0.97)):
    """PREREG s.9 C3 (binomial, exact). Rows: pi, n for P(k>=29)=0.50 and 0.95, n for P(keep)>=0.80 at each S(t0), labels per
    site = n. Grader hours are NOT computed here (labelled scenario only, PREREG s.9)."""
    rows = []
    for pi in pis:
        row = dict(pi=pi, n_pcert50=R.nstar(pi, 0.50), n_pcert95=R.nstar(pi, 0.95))
        for s in s_t0s:
            n, dip = n_for_keep(pi, s)
            row['n_keep80_S%d' % round(s * 100)] = n
            row['keep80_dips_later_S%d' % round(s * 100)] = dip
        rows.append(row)
    return rows


def check_planning_against_replicates(n, pi, s_t0, p_keep_rep, M):
    """Closest-prevalence cohort check: the replicate P(keep) (engine row P2_exact p_keep) against the binomial value, 3 MC SE."""
    ex = p_keep_binom(n, pi, s_t0)
    se = float(np.sqrt(max(p_keep_rep * (1 - p_keep_rep), 1e-12) / M))
    return dict(binomial=ex, replicate=p_keep_rep, se=se, within_3se=bool(abs(ex - p_keep_rep) <= 3 * se))


def nearest_plan_pi(pi_cohort, plan=PLAN_PI):
    """The planning-table prevalence closest to the cohort's pi_s (ties to the lower one); D-S07-11 (2)."""
    return min(plan, key=lambda p: (abs(p - pi_cohort), p))


def check_pcert_against_planning(n_used, pi_cohort, p_cert_rep, M):
    """D-S07-11 (2): the P(k >= 29) planning columns only. Binomial value at n_used for the planning row whose pi is closest to
    the cohort's pi_s, against the engine's replicate p_cert at that n_used (3 MC SE of the binomial value, plus 1e-9). Status
    descriptive; the P(keep) columns are NOT cross-checked (their S(t0) is a planning input, not the cohort's)."""
    pp = nearest_plan_pi(pi_cohort)
    ex = float(binom.sf(R.KMIN - 1, int(n_used), pp))
    se = float(np.sqrt(max(ex * (1 - ex), 0.0) / M))
    return dict(plan_pi=pp, n_used=int(n_used), binomial_pcert=ex, replicate_pcert=float(p_cert_rep), se=se,
                within_3se=bool(abs(ex - p_cert_rep) <= 3 * se + 1e-9), status='descriptive')


# ---------------------------------------------------------------------------------------------------------------- C3d screen-negative audit
def _allocate(B, sizes):
    """Proportional allocation with largest remainder, at least 1 per non-empty band, capped at band size (D-PILOT-5)."""
    sizes = np.asarray(sizes)
    tot = sizes.sum()
    B = int(min(B, tot))
    if B <= 0:
        return np.zeros(len(sizes), dtype=int)
    raw = B * sizes / tot
    a = np.maximum(np.floor(raw).astype(int), (sizes > 0).astype(int))
    a = np.minimum(a, sizes)
    frac = raw - np.floor(raw)
    while a.sum() < B:
        room = np.nonzero(a < sizes)[0]
        if len(room) == 0:
            break
        a[room[np.argmax(frac[room])]] += 1
        frac[room[np.argmax(frac[room])]] = -1
    while a.sum() > B:
        big = np.nonzero(a > 1)[0]
        a[big[np.argmax(a[big])]] -= 1
    return a


def audit_once(score, ref, perm, t0, B, rng, cohort=1000, alpha=0.05):
    """One replicate of the compared screen-negative audit policy (KILL_PILOT_PLAN.md:28-33 as filled by D-PILOT-5).
    Cohort = first min(cohort, len) patients of `perm`; phase 1 labels all score >= t0; the screen-negatives (score < t0) are cut
    into 3 equal-count score bands (band 0 lowest); B audited at random with proportional allocation; per band a one-sided
    Clopper-Pearson upper bound at level 1 - alpha/3 on the audited share, applied to the unaudited remainder (audited positives
    count as known): FN_upper = sum_b (a_b + u_b * U_b), R_lower = flagged referables + all audited positives, bound =
    1 - FN_upper / R_lower. Candidates, in order: t0 and the lower edges of bands 2, 1, 0; the largest feasible (bound >= 0.90)
    is chosen; if none of t0, edge 2, edge 1 is feasible the band-0 edge is used and the replicate is NOT certified.
    Returns dict(t, certified, labels_audit, labels_phase1)."""
    idx = perm[:min(cohort, len(perm))]
    s, y = score[idx], ref[idx]
    flag = s >= t0
    r_flag = int(y[flag].sum())
    neg = np.nonzero(~flag)[0]
    order = neg[np.argsort(s[neg], kind='stable')]
    bands = np.array_split(order, 3)
    sizes = [len(b) for b in bands]
    alloc = _allocate(B, sizes)
    a_pos, upp, unaud, edges = [], [], [], []
    for b, k in zip(bands, alloc):
        if len(b) == 0:
            a_pos.append(0), upp.append(0.0), unaud.append(0), edges.append(t0)
            continue
        pick = rng.choice(b, size=int(k), replace=False) if k > 0 else np.array([], dtype=int)
        ap = int(y[pick].sum())
        a_pos.append(ap)
        upp.append(E.cp_upper(ap, int(k), alpha / 3) if k > 0 else 1.0)
        unaud.append(len(b) - int(k))
        edges.append(float(s[b].min()))
    r_lower = r_flag + sum(a_pos)
    cands = [(t0, 3), (edges[2], 2), (edges[1], 1), (edges[0], 0)]
    chosen, cert = cands[-1][0], False
    for t, bidx in cands:
        fn_up = sum(a_pos[j] + upp[j] * unaud[j] for j in range(bidx))
        lb = 1.0 - fn_up / r_lower if r_lower > 0 else 0.0
        if lb >= 0.90 and bidx > 0:
            chosen, cert = t, True
            break
    return dict(t=float(chosen), certified=cert, labels_audit=int(alloc.sum()), labels_phase1=int(flag.sum()))


C3D_DRIVER, C3E_DRIVER, BAR11_DRIVER = 1, 2, 3          # driver ids in the seed key (D-S07-3)
C3D_REPS = 500                                          # implementation constant, not in the frozen text (D-S07-4, EXPLORATORY)


def c3d_audit(score, ref, t0, stratum_index, cell_index, B_list=(50, 100, 150, 300), reps=None):
    """Both readings (PREREG s.9 C3d): 'certificate_only' (statistics on certified replicates, p_cert beside) and
    'keep_t0_fallback' (uncertified replicates keep t0). Scored on the full stratum. The audit cohort is min(1,000, N_s)
    patients (D-S07-4). Seeds: SeedSequence([SEED0, stratum_index, cell_index, 1], spawn_key=(B,)) (D-S07-3, 0-based)."""
    reps = C3D_REPS if reps is None else int(reps)
    score = np.asarray(score, 'float64')
    ref = np.asarray(ref, bool)
    st = E.Stratum(score, ref)
    cohort = min(1000, len(score))
    rows = []
    for B in B_list:
        rng = np.random.default_rng(np.random.SeedSequence([E.SEED0, int(stratum_index), int(cell_index), C3D_DRIVER],
                                                           spawn_key=(int(B),)))
        res = []
        for _ in range(reps):
            perm = rng.permutation(len(score))
            res.append(audit_once(score, ref, perm, t0, B, rng, cohort=cohort))
        t = np.array([r['t'] for r in res])
        cert = np.array([r['certified'] for r in res])
        for panel in ('certificate_only', 'keep_t0_fallback'):
            tt = t[cert] if panel == 'certificate_only' else np.where(cert, t, t0)
            if len(tt) == 0:
                continue
            rows.append(dict(panel=panel, B=B, reps=reps, cohort=cohort, p_cert=float(cert.mean()), n_used=int(len(tt)),
                             miss_share=float((~st.meets(tt)).mean()), referrals_per_1000=float(st.Q(tt).mean()),
                             labels_audit=float(np.mean([r['labels_audit'] for r in res])),
                             labels_phase1=float(np.mean([r['labels_phase1'] for r in res]))))
    return rows


# ---------------------------------------------------------------------------------------------------------------- C3e image versus patient
def icc_oneway(values, groups):
    """One-way ANOVA intraclass correlation of `values` within `groups` (unbalanced; Smith's n0)."""
    values = np.asarray(values, 'float64')
    _, gi, cnt = np.unique(groups, return_inverse=True, return_counts=True)
    ng, N = len(cnt), len(values)
    if ng < 2 or N <= ng:
        return float('nan')
    gm = np.bincount(gi, values) / cnt
    ssb = float((cnt * (gm - values.mean()) ** 2).sum())
    ssw = float(((values - gm[gi]) ** 2).sum())
    msb, msw = ssb / (ng - 1), ssw / (N - ng)
    n0 = (N - (cnt ** 2).sum() / N) / (ng - 1)
    den = msb + (n0 - 1) * msw
    return float((msb - msw) / den) if den > 0 else float('nan')


def c3e_replication(img_score, img_ref, img_patient, n_list, t0, stratum_index, cell_index, M=2000):
    """PREREG s.9 C3e: a replication credited to Li (2026) supplement S5, not a new comparison. Each arm is scored in its own
    unit: the patient arm draws n patients and applies the P2 exact rule to patient-max scores, scoring V on all patients; the
    image arm draws n images and applies the same rule to image scores, scoring V on all images. Design effect 1 + (m-1) rho,
    m = images per referable patient, rho = one-way ICC of the image score within referable patients. The mixed-unit arms of
    D-PILOT-7 are not repeated."""
    img_score = np.asarray(img_score, 'float64')
    img_ref = np.asarray(img_ref, bool)
    pid = np.asarray(img_patient)
    up, inv = np.unique(pid, return_inverse=True)
    pmax = np.full(len(up), -np.inf)
    np.maximum.at(pmax, inv, img_score)
    pref = np.zeros(len(up), bool)
    np.logical_or.at(pref, inv, img_ref)
    refp = pref[inv]
    m = float(np.mean(np.bincount(inv)[pref])) if pref.any() else float('nan')
    rho = icc_oneway(img_score[refp], pid[refp]) if refp.sum() > 2 else float('nan')
    de = 1.0 + (m - 1.0) * rho if (m == m and rho == rho) else float('nan')
    rows = []
    for arm, (sc, rf) in (('patient', (pmax, pref)), ('image', (img_score, img_ref))):
        st = E.Stratum(sc, rf)
        # source threshold t0 is the same number in both arms (fixed; set on source rows)
        for n in n_list:
            if n > st.N // 2:
                continue
            seeder = E.Seeder(stratum_index, cell_index, driver=C3E_DRIVER)      # D-S07-3
            rep = E.draw_reps(st, n, M, seeder, 0 if arm == 'patient' else 1)
            c = rep.cert
            if not c.any():
                rows.append(dict(arm=arm, n=n, p_cert=0.0, V=float('nan'), referrals_per_1000=float('nan')))
                continue
            t = np.minimum(t0, rep.tc[c])
            rows.append(dict(arm=arm, n=n, p_cert=float(c.mean()), V=float((~st.meets(rep.tc[c])).mean()),
                             miss_share_P1=float((~st.meets(t)).mean()), referrals_per_1000=float(st.Q(t).mean())))
    return dict(images_per_referable_patient=m, icc=rho, design_effect=de, rows=rows)


# ---------------------------------------------------------------------------------------------------------------- BAR-11 audit
def patient_arrays_from_images(img, stratum):
    """(score_max, referable, max_grade) per patient of one stratum, from image rows with the s.6 assignment. Order: patient id."""
    g = img[img['stratum'] == stratum].groupby(['dataset', 'patient_id']).agg(sc=('logit_k2', 'max'), mg=('icdr_grade', 'max'))
    return g['sc'].to_numpy('float64'), (g['mg'] >= 2).to_numpy(), g['mg'].to_numpy('float64')


def fn_audit(score, ref, maxgrade, thresholds, grades=(2, 3, 4)):
    """Missed referable patients by patient-maximum ICDR grade at each named threshold, exact two-sided 95% intervals on the share missed
    within the grade. EXACT counts (raw run output, never shared): the shared version is engine_disclose.bar11_shared. `thresholds`:
    dict name -> t (t0, the D-S07-5 median t_R, ...)."""
    score, ref, mg = np.asarray(score), np.asarray(ref, bool), np.asarray(maxgrade)
    rows = []
    for name, t in thresholds.items():
        for g in list(grades) + ['all']:
            sel = ref if g == 'all' else (ref & (mg == g))
            n = int(sel.sum())
            x = int((score[sel] < t).sum())
            lo, hi = E.cp_interval(x, n) if n else (float('nan'), float('nan'))
            rows.append(dict(threshold=name, grade=g, n_referable=n, n_missed=x, miss_share=(x / n if n else float('nan')),
                             lo95=lo, hi95=hi))
    return rows


# ---------------------------------------------------------------------------------------------------------------- Table 1
TABLE1_SOURCES = {
    'N_patients, K_referable, prevalence, images_per_patient, n_star, n_star_above_pool, K5_pass': 'strata_counts.counts (engine label read)',
    'S_t0, S_t0_lo95, S_t0_hi95, S_t0_lower1, ref_ties_at_t0': 'engine Stratum at the verified t0',
    'both_camera_brset': 'strata_counts.assign_strata',
    'camera, country, grading_scheme, leakage_screen': 'research/DATA_AUDIT.md (supplied through `metadata`; "not supplied" otherwise)',
    'ungradable': 'score bank gradable column, NOT read by the engine (supplied through `ungradable`)'}


def table1(count_rows, strata, t0, n_both, ungradable=None, metadata=None):
    """Descriptives per stratum: N, K, prevalence, images per patient (from strata_counts.counts), S(t0) with its exact
    two-sided 95% interval and the one-sided lower bound, n*_s, K5. `strata`: name -> (score, ref). The both-camera count is
    printed with strata_counts.both_text. Source of each column: TABLE1_SOURCES. `metadata`: stratum -> dict(camera, country,
    grading_scheme, leakage_screen), taken from research/DATA_AUDIT.md by the caller (RT7-15). EXACT (raw run output); the shared version is
    engine_disclose.table1_shared."""
    out = []
    for r in count_rows:
        sc, rf = strata[r['stratum']]
        st = E.Stratum(sc, rf)
        x = int(st.cnt_ref_ge(t0))
        lo, hi = E.cp_interval(x, st.K)
        md = (metadata or {}).get(r['stratum'], {})
        row = dict(stratum=r['stratum'], N_patients=int(r['N_patients']), K_referable=int(r['K_referable']),
                   prevalence=r['prevalence'], images_per_patient=r['images_per_patient'], n_star=r['n_star'],
                   n_star_above_pool=r['n_star_above_pool'], K5_pass=r['K5_pass'], S_t0=x / st.K, S_t0_lo95=lo,
                   S_t0_hi95=hi, S_t0_lower1=E.cp_lower(x, st.K), ref_ties_at_t0=st.ties_ref_at(t0),
                   camera=md.get('camera', 'not supplied'), country=md.get('country', 'not supplied'),
                   grading_scheme=md.get('grading_scheme', 'not supplied'), leakage_screen=md.get('leakage_screen', 'not supplied'),
                   ungradable=(ungradable or {}).get(r['stratum'], 'not supplied'),
                   both_camera_brset=SC.both_text(n_both) if r['stratum'].startswith('BRSET') else '')
        out.append(row)
    return out


def write_csv(path, rows):
    if os.path.exists(path):
        raise FileExistsError(path)
    cols = list(rows[0]) if rows else []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    with open(path + '.part', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator='\n', restval='')
        w.writeheader()
        for r in rows:
            w.writerow({k: (repr(float(v)) if isinstance(v, (float, np.floating)) else v) for k, v in r.items()})
    os.replace(path + '.part', path)               # complete or absent (resumable reruns skip complete files)


if __name__ == '__main__':
    rows = planning_table()
    for r in rows:
        print(r)
