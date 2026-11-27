"""P4 analysis engine, part 1: draws, rules, replicate statistics, exact companions, K1-real flags (PREREG_P3.md s.0-s.5, s.9
benefit side; build contract research/plan/ENGINE_SPEC_P4.md). CPU only. Run with python -I (site-packages append as in the other
analysis/p3 scripts, D-PILOT-1).

DESIGN NOTE (distributional shortcut, tested against explicit draws). A calibration draw of n patients without replacement from a
stratum acts on the rules only through k (referable count, Hypergeometric(N, K, n)) and the ranks of the sampled referable scores
among the K referable scores of the stratum: given k, the sampled referable set is a uniform k-subset of the K referable
patients, and t_c is the r_k-th smallest of it. The engine therefore samples k and the r_k-th (and, for the randomized rule, the
(r_k+1)-th) order statistic of a uniform k-subset of {1..K} exactly (inverse CDF), instead of materialising n patients. The
non-referable patients of the draw never enter any rule; the full-stratum functions S_s, Q_s, FPR_s are exact population quantities.
test_engine.py checks this against explicit subset draws and against full enumeration on a tiny stratum.

Outputs are aggregates only (per cell x stratum x n x rule x aggregator). No patient-level row, score or label is written.
"""
import sys, os, csv, json, glob, hashlib, subprocess, time, shutil
sys.path.append(r"<HOME>\AppData\Roaming\Python\Python314\site-packages")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
from scipy.special import gammaln
from scipy.stats import beta, norm
import risk_exact as R
import strata_counts as SC
import make_t0

SEED0 = 20261125
STRATA = ('DeepDRiD', 'BRSET-Canon', 'BRSET-Nikon', 'mBRSET')       # stratum_index 0..3 (ENGINE_SPEC s.0)
GRID = (30, 50, 75, 100, 150, 200, 300, 400, 500, 750, 1000)           # PREREG s.2
PI_STD = (0.05, 0.10, 0.20)                                            # PREREG s.9
TARGET_NUM, TARGET_DEN = 9, 10                                         # S >= 0.90 as the integer rule 10 * count >= 9 K
BLOCK = 10000
MAX_M = 100000
CERT_MIN = 5000
RULES_DRAW = ('P2_exact', 'P2_rand', 'P1_exact', 'P1_rand', 'wilson')
RULES_FIXED = ('t0', 'oracle', 'refer_all', 'refer_none', 'youden', 'default05')
TOL = 1e-9                                                             # absolute tolerance of the 3-SE flags (RT7-06)
BENEFIT_BASES = ('cond', 'uncond')       # cond: given a certificate; uncond: declined draws keep t0 (RT7-05)
_BEN = ['missed_cohort', 'extra_cohort', 'ref_cohort'] + ['%s_pi%s' % (a, ('%.2f' % p).replace('.', ''))
                                                         for a in ('missed', 'extra', 'ref') for p in PI_STD] + ['specificity']
# K1 real columns (k1_ub95, k1_evaluable, k1_pass) are written for P1_exact and P2_exact only (D-S07-2).
K1_RULES = ('P1_exact', 'P2_exact')
COLUMNS = ['cell_id', 'stratum', 'aggregator', 'family', 'n', 'n_used', 'nominal_n', 'below_nstar', 'rule', 'draw_dependent',
           'M_prob', 'M_delta', 'n_cert', 'p_cert', 'p_cert_se', 'p_cert_delta', 'p_cert_exact', 'flag_pcert_3se', 'V', 'V_se',
           'V_exact', 'V_binom', 'flag_V_3se', 'k1_ub95', 'k1_evaluable', 'k1_pass', 'miss_all', 'p_lower', 'p_keep',
           'p_decline', 'p_lower_given_cert', 'PR_exact', 'PR_exact_given_cert', 'CR_exact', 'PR_binom', 'CR_binom', 'applies',
           'flag_PR_3se', 'flag_CR_3se', 'p_lower_se', 'p_keep_se', 'delta', 'delta_uncond', 'delta_min_draw', 'Q_cert',
           'S_cert', 'F_cert', 'S_uncond', 'F_uncond', 'share_gt90', 'offset', 'discreteness', 'info_cost', 'identity_resid',
           'tie_tc_share', 'V_without_ties'] + ['%s_%s' % (c, b) for b in BENEFIT_BASES for c in _BEN]


# ---------------------------------------------------------------------------------------------------------------- freeze check
def engine_files(root):
    """Every analysis/p3/*.py on disk plus analysis/p3/tests/test_engine.py (relative, forward slashes). The frozen helpers
    (risk_exact, make_t0, strata_counts, make_cells_declared) are included; they carry their own FILE rows (RT7-03)."""
    out = sorted(os.path.relpath(p, root).replace('\\', '/') for p in glob.glob(os.path.join(root, 'analysis', 'p3', '*.py')))
    t = os.path.join(root, 'analysis', 'p3', 'tests', 'test_engine.py')
    if os.path.exists(t):
        out.append(os.path.relpath(t, root).replace('\\', '/'))
    return out


def parse_manifest_strict(path):
    """Own manifest parser (RT7-03): FILE <path> <sha>, T0ROW <cell> <sha>, STRATACOUNTS <cell> <sha>. The same path or cell id
    in two rows with different digests is refused (strata_counts.parse_manifest, frozen, lets the last row win)."""
    tabs = {'FILE': {}, 'T0ROW': {}, 'STRATACOUNTS': {}}
    with open(path) as fh:
        for line in fh:
            t = line.split()
            if len(t) == 3 and t[0] in tabs:
                key = t[1].replace('\\', '/') if t[0] == 'FILE' else t[1]
                if key in tabs[t[0]] and tabs[t[0]][key] != t[2]:
                    raise PermissionError('duplicate %s rows with different digests: %s' % (t[0], key))
                tabs[t[0]][key] = t[2]
    return tabs['FILE'], tabs['T0ROW'], tabs['STRATACOUNTS']


def check_freeze_engine(manifest, root, cell_id, t0_files, require_stratacounts=True, stratacounts_path=None):
    """PREREG s.12 ENGINE paragraph; ENGINE_SPEC s.2. Refuses (PermissionError) unless the six required FILE rows, the cell's
    T0ROW, a matching FILE row for EVERY analysis/p3/*.py and tests/test_engine.py on disk and (default) a
    `STRATACOUNTS <cell_id> <sha256>` row are manifest rows; duplicate rows with different digests are refused. If
    `stratacounts_path` is given its sha256 must equal the row. Returns (t0, row); t0 is the verified row's value, never
    recomputed; the returned row copy carries 'stratacounts_sha256'."""
    files, _, scrows = parse_manifest_strict(manifest)
    row = dict(SC.check_freeze(manifest, root, cell_id, t0_files))
    eng = engine_files(root)
    if 'analysis/p3/engine.py' not in eng:
        raise PermissionError('analysis/p3/engine.py not found under root')
    for rel in eng:
        if rel not in files:
            raise PermissionError('analysis file without a FILE row in FREEZE_MANIFEST: %s' % rel)
        if SC.sha_file(os.path.join(root, rel)) != files[rel]:
            raise PermissionError('hash mismatch (analysis file): %s' % rel)
    row['stratacounts_sha256'] = scrows.get(cell_id, '')
    if require_stratacounts:
        if cell_id not in scrows:
            raise PermissionError('no STRATACOUNTS row for cell %s in FREEZE_MANIFEST' % cell_id)
        if stratacounts_path is not None and SC.sha_file(stratacounts_path) != scrows[cell_id]:
            raise PermissionError('strata_counts output does not match its STRATACOUNTS row: %s' % cell_id)
    return float(row['t0']), row


# ---------------------------------------------------------------------------------------------------------------- seeds
class Seeder:
    """numpy SeedSequence([20261125, stratum_index, cell_index]) with child streams keyed (n, block, purpose); the child of a
    block never depends on other blocks, so a top-up block leaves earlier draws unchanged (ENGINE_SPEC s.0).
    block >= 1000 is reserved for the bootstrap (engine_boot)."""
    def __init__(self, stratum_index, cell_index, driver=None):
        """Indices are 0-based (D-S07-3). `driver` (C3d = 1, C3e = 2, BAR-11 = 3) adds a fourth entropy word so that no driver
        shares a stream with an engine cell."""
        self.entropy = [SEED0, int(stratum_index), int(cell_index)] + ([] if driver is None else [int(driver)])

    def rng(self, n, block, purpose):
        return np.random.default_rng(np.random.SeedSequence(self.entropy, spawn_key=(int(n), int(block), int(purpose))))


# ---------------------------------------------------------------------------------------------------------------- rule parameters
_RK, _LAM = {}, {}


def rk_of(k):
    key = (R.KMIN, R.Q, R.DELTA, int(k))
    if key not in _RK:
        _RK[key] = R.r_of_k(int(k))
    return _RK[key]


def lam_of(k):
    key = (R.KMIN, R.Q, R.DELTA, int(k))
    if key not in _LAM:
        _LAM[key] = R.lam_of_k(int(k))
    return _LAM[key]


WILSON_Z = float(norm.ppf(0.95))


def wilson_lb(phat, k, z=WILSON_Z):
    """One-sided Wilson lower bound (level 0.95) of a binomial proportion with k trials."""
    den = 1.0 + z * z / k
    centre = phat + z * z / (2.0 * k)
    adj = z * np.sqrt(phat * (1.0 - phat) / k + z * z / (4.0 * k * k))
    return (centre - adj) / den


def wilson_rank(k):
    """Wilson comparator (PREREG s.2 comparator 6; shown only for its miss share). Definition: with k calibration referables, the
    threshold is the (m+1)-th smallest calibration referable score where m is the largest number of allowed misses with
    wilson_lb(1 - m/k, k) >= 0.90; certificate under the same k >= k_min rule. Returns the rank m+1 (1 <= rank <= k)."""
    ms = np.arange(0, k + 1)
    ok = wilson_lb(1.0 - ms / k, k) >= 0.90
    m = int(ms[ok].max()) if ok.any() else 0
    return m + 1


# ---------------------------------------------------------------------------------------------------------------- stratum
class Stratum:
    """A finite stratum of patients (score, referable). Refer when score >= t. All population quantities are exact."""
    def __init__(self, score, ref):
        score = np.asarray(score, dtype='float64')
        ref = np.asarray(ref, dtype=bool)
        self.N, self.K = len(score), int(ref.sum())
        self.sref = np.sort(score[ref])
        self.sneg = np.sort(score[~ref])
        self.sall = np.sort(score)
        self.Nn = self.N - self.K
        self._tab = {}

    def cnt_ref_ge(self, t):
        return self.K - np.searchsorted(self.sref, t, side='left')

    def S(self, t):
        return self.cnt_ref_ge(t) / self.K

    def Q(self, t):
        return 1000.0 * (self.N - np.searchsorted(self.sall, t, side='left')) / self.N

    def F(self, t):
        return (self.Nn - np.searchsorted(self.sneg, t, side='left')) / self.Nn

    def meets(self, t):
        """S(t) >= 0.90 by the integer rule."""
        return TARGET_DEN * self.cnt_ref_ge(t) >= TARGET_NUM * self.K

    def J(self, t0):
        return int(np.searchsorted(self.sref, t0, side='left'))

    def ties_ref_at(self, t):
        return int(np.searchsorted(self.sref, t, side='right') - np.searchsorted(self.sref, t, side='left'))

    def oracle(self):
        """t_s* = the largest t with S(t) >= 0.90 (full stratum; non-deployable)."""
        cnt = self.K - np.searchsorted(self.sref, self.sref, side='left')
        ok = TARGET_DEN * cnt >= TARGET_NUM * self.K
        return float(self.sref[ok].max())

    def rank_cdf(self, k, r):
        """CDF over rank j of the r-th smallest of a uniform k-subset of {1..K}: P(X=j) = C(j-1,r-1) C(K-j,k-r) / C(K,k)."""
        key = (int(k), int(r))
        if key not in self._tab:
            K = self.K
            j = np.arange(r, K - (k - r) + 1)
            lp = (gammaln(j) - gammaln(r) - gammaln(j - r + 1) + gammaln(K - j + 1) - gammaln(k - r + 1)
                  - gammaln(K - j - (k - r) + 1) - (gammaln(K + 1) - gammaln(k + 1) - gammaln(K - k + 1)))
            c = np.cumsum(np.exp(lp))
            self._tab[key] = (j, c / c[-1])
        return self._tab[key]


def _gap_sample(m, c, u):
    """Gap G = X_(r+1) - X_(r) given m ranks above X_(r) and c = k - r further picks: P(G > d) = C(m-d, c) / C(m, c).
    Smallest d in [1, m-c+1] with 1 - P(G > d) >= u, by vectorised bisection."""
    m = np.asarray(m, dtype='float64')
    lo = np.ones(len(m))
    hi = m - c + 1.0
    base = gammaln(m - c + 1.0) - gammaln(m + 1.0)
    for _ in range(64):
        if (lo >= hi).all():
            break
        mid = np.floor((lo + hi) / 2.0)
        surv = np.exp(gammaln(m - mid + 1.0) - gammaln(m - mid - c + 1.0) + base)
        cond = (1.0 - surv) >= u
        hi = np.where(cond, mid, hi)
        lo = np.where(cond, lo, np.minimum(mid + 1.0, hi))
    return hi.astype(np.int64)


class Reps:
    """Replicate thresholds for one (stratum, n, block range). tc, tcr, tw are NaN where no certificate."""
    def __init__(self, k, cert, tc, tcr, tw):
        self.k, self.cert, self.tc, self.tcr, self.tw = k, cert, tc, tcr, tw

    def __len__(self):
        return len(self.k)

    def head(self, m):
        return Reps(self.k[:m], self.cert[:m], self.tc[:m], self.tcr[:m], self.tw[:m])

    @staticmethod
    def concat(parts):
        return Reps(*[np.concatenate([getattr(p, a) for p in parts]) for a in ('k', 'cert', 'tc', 'tcr', 'tw')])


def draw_reps(st, n, M, seeder, block):
    """M replicate calibration draws of n patients without replacement (distributionally exact; see module note)."""
    k = seeder.rng(n, block, 0).hypergeometric(st.K, st.Nn, n, M) if st.K > 0 and st.Nn > 0 else np.full(M, min(n, st.K))
    cert = k >= R.KMIN
    ur = seeder.rng(n, block, 1).random(M)
    uu = seeder.rng(n, block, 2).random(M)
    ug = seeder.rng(n, block, 3).random(M)
    uw = seeder.rng(n, block, 4).random(M)
    X = np.zeros(M, dtype=np.int64)
    Xr = np.zeros(M, dtype=np.int64)
    Xw = np.zeros(M, dtype=np.int64)
    idx_c = np.nonzero(cert)[0]
    if len(idx_c):
        order = idx_c[np.argsort(k[idx_c], kind='stable')]
        ks = k[order]
        uk, start = np.unique(ks, return_index=True)
        stop = list(start[1:]) + [len(ks)]
        for kv, a, b in zip(uk, start, stop):
            idx = order[a:b]
            r = rk_of(kv)
            j, c = st.rank_cdf(kv, r)
            pos = np.minimum(np.searchsorted(c, ur[idx], side='left'), len(j) - 1)
            X[idx] = j[pos]
            Xr[idx] = X[idx]
            use = uu[idx] < lam_of(kv)
            if use.any():
                sel = idx[use]
                Xr[sel] = X[sel] + _gap_sample(st.K - X[sel], kv - r, ug[sel])
            rw = wilson_rank(int(kv))
            jw, cw = st.rank_cdf(kv, rw)
            posw = np.minimum(np.searchsorted(cw, uw[idx], side='left'), len(jw) - 1)
            Xw[idx] = jw[posw]
    nan = np.full(M, np.nan)
    tc, tcr, tw = nan.copy(), nan.copy(), nan.copy()
    tc[idx_c] = st.sref[X[idx_c] - 1]
    tcr[idx_c] = st.sref[Xr[idx_c] - 1]
    tw[idx_c] = st.sref[Xw[idx_c] - 1]
    return Reps(k, cert, tc, tcr, tw)


def draw_reps_explicit(st, n, M, rng):
    """Reference implementation by explicit uniform subsets (slow; tests only). Returns k, tc (exact rule), NaN if no certificate."""
    pid = np.arange(st.N)
    # patients ordered by (is referable first by score); rebuild an id-level view from the sorted arrays
    scores = np.concatenate([st.sref, st.sneg])
    isref = np.concatenate([np.ones(st.K, bool), np.zeros(st.Nn, bool)])
    k = np.zeros(M, dtype=np.int64)
    tc = np.full(M, np.nan)
    for i in range(M):
        pick = rng.choice(pid, size=n, replace=False)
        refsc = np.sort(scores[pick][isref[pick]])
        k[i] = len(refsc)
        if k[i] >= R.KMIN:
            tc[i] = refsc[rk_of(k[i]) - 1]
    return k, tc


# ---------------------------------------------------------------------------------------------------------------- statistics
def cp_interval(x, n, alpha=0.05):
    """Exact two-sided Clopper-Pearson interval."""
    lo = 0.0 if x == 0 else float(beta.ppf(alpha / 2, x, n - x + 1))
    hi = 1.0 if x == n else float(beta.ppf(1 - alpha / 2, x + 1, n - x))
    return lo, hi


def cp_lower(x, n, alpha=0.05):
    """One-sided exact lower bound at level 1 - alpha."""
    return 0.0 if x == 0 else float(beta.ppf(alpha, x, n - x + 1))


def cp_upper(x, n, alpha=0.05):
    """One-sided exact upper bound at level 1 - alpha."""
    return 1.0 if x == n else float(beta.ppf(1 - alpha, x + 1, n - x))


def thresholds_for_rules(st, t0, rep, fixed):
    """Per-replicate threshold arrays for the draw-dependent rules (decline falls back to t0), plus fixed scalars."""
    c = rep.cert
    out = {
        'P2_exact': np.where(c, rep.tc, t0),
        'P2_rand': np.where(c, rep.tcr, t0),
        'P1_exact': np.where(c, np.minimum(t0, rep.tc), t0),
        'P1_rand': np.where(c, np.minimum(t0, rep.tcr), t0),
        'wilson': np.where(c, rep.tw, t0),
    }
    fx = {'t0': t0, 'oracle': st.oracle(), 'refer_all': -np.inf, 'refer_none': np.inf}
    for name in ('youden', 'default05'):
        if fixed and fixed.get(name) is not None:
            fx[name] = float(fixed[name])
    return out, fx


def _mean(a):
    return float(np.mean(a)) if len(a) else float('nan')


def _benefit(st, S_c, F_c, S0, F0, row, basis):
    """Benefit side (PREREG s.9, K7). basis 'cond': S_c, F_c are means over draws that carry a certificate; basis 'uncond':
    means over all draws, a declined draw keeping t0 (RT7-05). Columns are suffixed _cond / _uncond."""
    sfx = '_' + basis
    pi = st.K / st.N
    row['missed_cohort' + sfx] = 1000.0 * pi * (1 - S_c)
    row['extra_cohort' + sfx] = 1000.0 * (pi * (S_c - S0) + (1 - pi) * (F_c - F0))
    row['ref_cohort' + sfx] = 1000.0 * (pi * S_c + (1 - pi) * F_c)
    for p in PI_STD:
        tag = ('%.2f' % p).replace('.', '')
        row['missed_pi' + tag + sfx] = 1000.0 * p * (1 - S_c)
        row['extra_pi' + tag + sfx] = 1000.0 * (p * (S_c - S0) + (1 - p) * (F_c - F0))
        row['ref_pi' + tag + sfx] = 1000.0 * (p * S_c + (1 - p) * F_c)
    row['specificity' + sfx] = 1.0 - F_c


def rep_rows(st, t0, rep, n, Mp, Md, fixed=None, ex_fin=None, ex_bin=None):
    """All rule rows for one (stratum, n) from replicates `rep` (>= max(Mp, Md) long). Probabilities use the first Mp replicates;
    means (Delta, decomposition, benefit) the first Md. Returns a list of dicts keyed by COLUMNS."""
    thr, fx = thresholds_for_rules(st, t0, rep, fixed)
    Q0, S0, F0 = float(st.Q(t0)), float(st.S(t0)), float(st.F(t0))
    Qs = float(st.Q(st.oracle()))
    rows = []
    cp, cd = rep.cert[:Mp], rep.cert[:Md]
    ncp = int(cp.sum())
    p_cert = float(cp.mean())
    base_cert = dict(n_cert=ncp, p_cert=p_cert, p_cert_se=float(np.sqrt(p_cert * (1 - p_cert) / Mp)), M_prob=Mp, M_delta=Md,
                     p_cert_delta=float(cd.mean()))          # p_cert over the M_delta replicates that Delta uses (RT7-13)
    # decomposition pairs
    Qd = {}
    for name, t in thr.items():
        Qd[name] = st.Q(t[:Md])
    for name in RULES_DRAW:
        t = thr[name]
        row = dict(rule=name, draw_dependent=True, **base_cert)
        miss = TARGET_DEN * st.cnt_ref_ge(t) < TARGET_NUM * st.K
        row['V'] = float(miss[:Mp][cp].mean()) if ncp else float('nan')
        row['V_se'] = float(np.sqrt(row['V'] * (1 - row['V']) / ncp)) if ncp else float('nan')
        row['miss_all'] = float(miss[:Mp].mean())
        if name in K1_RULES:       # K1 real is read on the two guaranteed exact rules only (D-S07-2, RT7-01)
            if ncp:
                row['k1_ub95'] = cp_upper(int(miss[:Mp][cp].sum()), ncp)
            row['k1_evaluable'] = ncp >= CERT_MIN
            row['k1_pass'] = (row['k1_ub95'] <= 0.055) if (ncp >= CERT_MIN and ncp) else ''
        S_all, F_all = st.S(t[:Md]), st.F(t[:Md])            # declined draws carry t0 in `t`
        S_c, F_c = _mean(S_all[cd]), _mean(F_all[cd])
        row['S_cert'], row['F_cert'], row['Q_cert'] = S_c, F_c, _mean(Qd[name][cd])
        row['S_uncond'], row['F_uncond'] = float(np.mean(S_all)), float(np.mean(F_all))
        row['delta'] = row['Q_cert'] - Q0
        row['delta_uncond'] = row['delta'] * float(cd.mean()) if cd.any() else float('nan')
        dd = Qd[name][cd] - Q0
        row['delta_min_draw'] = float(dd.min()) if len(dd) else float('nan')
        row['share_gt90'] = float((st.Q(t[:Mp]) > 900.0)[cp].mean()) if ncp else float('nan')
        if cd.any():
            _benefit(st, S_c, F_c, S0, F0, row, 'cond')
        _benefit(st, row['S_uncond'], row['F_uncond'], S0, F0, row, 'uncond')
        if name != 'wilson':
            tcs = rep.tc if name.endswith('exact') else rep.tcr
            low = cp & (tcs[:Mp] < t0)
            keep = cp & ~(tcs[:Mp] < t0)
            row['p_lower'], row['p_keep'], row['p_decline'] = float(low.mean()), float(keep.mean()), float((~cp).mean())
            row['p_lower_given_cert'] = float(low.sum() / ncp) if ncp else float('nan')
            row['p_lower_se'] = float(np.sqrt(row['p_lower'] * (1 - row['p_lower']) / Mp))
            row['p_keep_se'] = float(np.sqrt(row['p_keep'] * (1 - row['p_keep']) / Mp))
        rows.append(row)
    byname = {r['rule']: r for r in rows}
    # decomposition (PREREG s.5) for P1 and P2: same draws, conditional on a certificate
    for p in ('P1', 'P2'):
        e, r_ = p + '_exact', p + '_rand'
        if cd.any():
            Qe, Qr = float(Qd[e][cd].mean()), float(Qd[r_][cd].mean())
            offset, disc, info = Q0 - Qs, Qe - Qr, Qr - Qs
            resid = (Qe - Q0) - (-offset + disc + info)
            assert abs(resid) <= 1e-9 * (1.0 + abs(Qe) + abs(Q0)), 'decomposition identity residual %r' % resid
            byname[e].update(offset=offset, discreteness=disc, info_cost=info, identity_resid=resid)
    # exact companions (PREREG s.3, s.4) on the P2 rows (V) and PR / CR on the exact rule
    if ex_fin is not None:
        r2 = byname['P2_exact']
        r2['p_cert_exact'] = ex_fin['p_cert']
        r2['V_exact'], r2['V_binom'] = ex_fin['V'], ex_bin['V']
        r2['PR_exact'], r2['CR_exact'], r2['PR_binom'], r2['CR_binom'] = ex_fin['PR'], ex_fin['CR'], ex_bin['PR'], ex_bin['CR']
        r2['PR_exact_given_cert'] = ex_fin['PR_given_cert']
        r2['applies'] = ex_fin['applies']
        byname['P2_rand']['V_exact'], byname['P2_rand']['V_binom'] = ex_fin['V_rand'], ex_bin['V_rand']
        # 3-SE flags: the standard error is built from the EXACT value, with a tiny absolute tolerance (RT7-06)
        se_x = lambda p, m: float(np.sqrt(max(p * (1 - p), 0.0) / m))
        r2['flag_pcert_3se'] = abs(p_cert - ex_fin['p_cert']) > 3 * se_x(ex_fin['p_cert'], Mp) + TOL
        if ncp and ex_fin['V'] == ex_fin['V']:
            r2['flag_V_3se'] = abs(r2['V'] - ex_fin['V']) > 3 * se_x(ex_fin['V'], ncp) + TOL
        r2['flag_PR_3se'] = abs(r2['p_lower'] - ex_fin['PR']) > 3 * se_x(ex_fin['PR'], Mp) + TOL
        r2['flag_CR_3se'] = abs(r2['p_keep'] - ex_fin['CR']) > 3 * se_x(ex_fin['CR'], Mp) + TOL
        # ties (PREREG s.6): share of ALL certificates whose t_c sits on a tied referable score (RT7-12). The tie-free validity
        # is NOT produced as a jittered replicate (D-S07 question 2); V_exact is the rank-based tie-free analytic value.
        if ncp:
            tcc = rep.tc[:Mp][cp]
            nt = np.searchsorted(st.sref, tcc, side='right') - np.searchsorted(st.sref, tcc, side='left')
            r2['tie_tc_share'] = float(np.mean(nt > 1))
        else:
            r2['tie_tc_share'] = float('nan')
        r2['V_without_ties'] = 'not_produced'
    # fixed-threshold rules (population values; no draw dependence)
    for name, t in fx.items():
        row = dict(rule=name, draw_dependent=False)
        S_c, F_c = float(st.S(t)), float(st.F(t))
        row['S_cert'], row['F_cert'], row['Q_cert'] = S_c, F_c, float(st.Q(t))
        row['V'] = float(not st.meets(t))      # indicator that the fixed threshold misses the 0.90 target on the full stratum
        row['delta'] = row['Q_cert'] - Q0
        row['share_gt90'] = float(row['Q_cert'] > 900.0)
        row['S_uncond'], row['F_uncond'] = S_c, F_c                  # fixed rules carry no draws: both bases coincide
        _benefit(st, S_c, F_c, S0, F0, row, 'cond')
        _benefit(st, S_c, F_c, S0, F0, row, 'uncond')
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------------------------------------------- per n
def n_grid_nominal(N, K):
    """PREREG s.2 as read in D-S07-1: every nominal value (grid values and n*_s) above floor(N/2) is evaluated at
    n_used = floor(N/2), counted ONCE; the row lists the nominal values it stands for. Returns (dict n_used -> sorted list of
    nominal values, n_star, below_nstar); below_nstar is True when n*_s exceeds the cap."""
    half = N // 2
    pi = K / N
    ns = R.nstar(pi) if 0 < pi < 1 else None
    out = {}
    if half >= 1:
        for v in list(GRID) + ([ns] if ns is not None else []):
            u = v if v <= half else half
            out.setdefault(u, set()).add(v)
    return {u: sorted(v) for u, v in out.items()}, ns, bool(ns is not None and ns > half)


def n_grid(N, K):
    """(sorted n_used list, n*_s, below_nstar); see n_grid_nominal."""
    m, ns, below = n_grid_nominal(N, K)
    return sorted(m), ns, below


def replicate_set(st, t0, n, seeder):
    """The engine's own seeded replicate set for one (stratum, n): blocks of 10,000 with the top-up rules of PREREG s.2 and
    ENGINE_SPEC s.3. Returns (rep, Mp, Md, ex_fin, ex_bin); run_n and the BAR-11 t_R summary (D-S07-5) both use it."""
    J = st.J(t0)
    ex_fin = R.risks(st.N, st.K, J, n, finite=True)
    ex_bin = R.risks(st.N, st.K, J, n, finite=False)
    vex = ex_fin['V']
    blocks = [draw_reps(st, n, BLOCK, seeder, 0), draw_reps(st, n, BLOCK, seeder, 1)]
    if vex == vex and vex > 0.045:           # V_exact above 0.045: run at M = 100,000 before the K1 check is read
        while len(blocks) < MAX_M // BLOCK:
            blocks.append(draw_reps(st, n, BLOCK, seeder, len(blocks)))
        Mp = Md = MAX_M
    else:
        Mp = BLOCK
        while int(blocks_cert(blocks, Mp)) < CERT_MIN and Mp < MAX_M:      # top-up, never altering earlier blocks
            Mp += BLOCK
            while len(blocks) < Mp // BLOCK:
                blocks.append(draw_reps(st, n, BLOCK, seeder, len(blocks)))
        Md = max(2 * BLOCK, Mp)
        while len(blocks) < Md // BLOCK:
            blocks.append(draw_reps(st, n, BLOCK, seeder, len(blocks)))
    return Reps.concat(blocks[:max(Mp, Md) // BLOCK]), Mp, Md, ex_fin, ex_bin


def run_n(st, t0, n, seeder, fixed=None, exact_cache=None):
    """One (stratum, n): blocks of 10,000 (PREREG s.2 M paragraph, ENGINE_SPEC s.3). Returns (rows, info)."""
    rep, Mp, Md, ex_fin, ex_bin = replicate_set(st, t0, n, seeder)
    rows = rep_rows(st, t0, rep, n, Mp, Md, fixed, ex_fin, ex_bin)
    info = dict(n=n, M_prob=Mp, M_delta=Md, n_cert_prob=int(rep.cert[:Mp].sum()), V_exact=ex_fin['V'])
    return rows, info


def blocks_cert(blocks, M):
    allc = np.concatenate([b.cert for b in blocks])
    return allc[:M].sum()


def run_stratum(name, score, ref, t0, stratum_index, cell_index, cell_id, aggregator='max', family='primary', fixed=None,
                n_list=None):
    """All n for one stratum and aggregator. Returns (rows, population dict)."""
    st = Stratum(score, ref)
    seeder = Seeder(stratum_index, cell_index)
    nominal, ns, below = n_grid_nominal(st.N, st.K)
    ns_used = sorted(nominal)
    if n_list is not None:
        ns_used = [n for n in ns_used if n in n_list]
    rows, infos = [], []
    for n in ns_used:
        rr, info = run_n(st, t0, n, seeder, fixed)
        flag = bool(below and n == st.N // 2 and ns is not None and n != ns)
        nom = ';'.join(str(v) for v in nominal[n])
        for r in rr:
            r.update(cell_id=cell_id, stratum=name, aggregator=aggregator, family=family, n=n, n_used=n, nominal_n=nom,
                     below_nstar=flag)
        rows.extend(rr)
        infos.append(info)
    lo, hi = cp_interval(int(st.cnt_ref_ge(t0)), st.K)
    pop = dict(stratum=name, aggregator=aggregator, N=st.N, K=st.K, prevalence=st.K / st.N, n_star=ns, below_nstar=below,
               J=st.J(t0), S_t0=float(st.S(t0)), S_t0_cp_lo=lo, S_t0_cp_hi=hi,
               S_t0_cp_lower1=cp_lower(int(st.cnt_ref_ge(t0)), st.K), Q_t0=float(st.Q(t0)), FPR_t0=float(st.F(t0)),
               t_star=st.oracle(), S_star=float(st.S(st.oracle())), Q_star=float(st.Q(st.oracle())),
               ties_ref_at_t0=st.ties_ref_at(t0), n_used=ns_used, M=infos)
    return rows, pop


# ---------------------------------------------------------------------------------------------------------------- patient tables
def image_rows_by_stratum(d, fold=None):
    """Image rows with the PREREG s.6 stratum assignment (same filter and both-camera rule as strata_counts.assign_strata; the
    equality of the resulting patient tables is tested). Adds columns stratum. d needs dataset, patient_id, camera, icdr_grade,
    train_excluded, logit_k2 (and oof, fold for a D4 cell)."""
    d = d[(~d['train_excluded']) & d['icdr_grade'].notna()].copy()
    if fold is not None:
        d = d[(d['dataset'] != 'brset') | (d['oof'] & (d['fold'] == int(fold)))]
    d['stratum'] = None
    d.loc[d['dataset'] == 'deepdrid', 'stratum'] = 'DeepDRiD'
    d.loc[d['dataset'] == 'mbrset', 'stratum'] = 'mBRSET'
    b = d['dataset'] == 'brset'
    d.loc[b, 'stratum'] = d.loc[b, 'camera'].map(SC.CAM)
    d = d[d['stratum'].notna()]
    br = d[d['dataset'] == 'brset']
    if len(br):
        cnt = br.groupby(['patient_id', 'stratum']).size().unstack(fill_value=0)
        for col in ('BRSET-Canon', 'BRSET-Nikon'):
            if col not in cnt:
                cnt[col] = 0
        both = cnt[(cnt['BRSET-Canon'] > 0) & (cnt['BRSET-Nikon'] > 0)]
        keep = np.where(both['BRSET-Nikon'] > both['BRSET-Canon'], 'BRSET-Nikon', 'BRSET-Canon')
        amap = dict(zip(both.index, keep))
        drop = br['patient_id'].isin(amap) & (br['stratum'] != br['patient_id'].map(amap))
        d = d.drop(br.index[drop.to_numpy()])
    return d


def one_image_patient_table(img, seed_seq_entropy, stratum_name):
    """Aggregator 'one image per patient from the seeded stream' (PREREG s.6): the patient label stays 'any included image grade
    >= 2'; the score is that of one image per patient chosen with a seeded uniform key. Returns (score, ref) arrays sorted by
    patient id (deterministic)."""
    g = img[img['stratum'] == stratum_name].copy()
    rng = np.random.default_rng(np.random.SeedSequence(seed_seq_entropy))
    g = g.sort_values(['dataset', 'patient_id', 'logit_k2'], kind='mergesort')
    g['_key'] = rng.random(len(g))
    pick = g.loc[g.groupby(['dataset', 'patient_id'])['_key'].idxmax()]
    lab = g.groupby(['dataset', 'patient_id'])['icdr_grade'].apply(lambda s: bool((s >= 2).any()))
    pick = pick.set_index(['dataset', 'patient_id'])
    return pick['logit_k2'].to_numpy(dtype='float64'), lab.reindex(pick.index).to_numpy(dtype=bool)


def patient_tables(d, fold=None, one_image_entropy=None):
    """aggregator -> stratum -> (score, ref). 'max' is primary; 'mean' and 'one_image' are exploratory (PREREG s.6, s.11)."""
    pt, n_both = SC.assign_strata(d, fold)
    out = {'max': {}, 'mean': {}}
    for s, g in pt.groupby('stratum'):
        out['max'][s] = (g['score_max'].to_numpy(dtype='float64'), g['referable'].to_numpy(dtype=bool))
        out['mean'][s] = (g['score_mean'].to_numpy(dtype='float64'), g['referable'].to_numpy(dtype=bool))
    if one_image_entropy is not None:
        img = image_rows_by_stratum(d, fold)
        out['one_image'] = {s: one_image_patient_table(img, list(one_image_entropy) + [STRATA.index(s)], s) for s in out['max']}
    return out, n_both


# ---------------------------------------------------------------------------------------------------------------- schema check
TARGET_DATASETS = ('deepdrid', 'brset', 'mbrset')


def check_target_schema(d, design, fold=None):
    """D-S07-7 (d), D-S07-11 (5), N2 schema check: every target-stratum row (dataset deepdrid, brset, mbrset, train_excluded false) must carry
    split_role `external` (D2 pooled_public; D4 DeepDRiD and mBRSET) or, for D4 BRSET rows, split_role `oof` with oof True and
    fold equal to the cell's fold (SCOREBANK-SPEC.md:22, 88). Column values only, no label is read. Refuses (PermissionError)
    otherwise, naming only counts per split_role value."""
    need = ('dataset', 'split_role', 'oof', 'fold', 'train_excluded')
    miss = [c for c in need if c not in d.columns]
    if miss:
        raise PermissionError('schema check: missing column(s) %s' % miss)
    if design not in ('pooled_public', 'brset_src_cv'):
        raise PermissionError('schema check: unknown design %r' % design)
    t = d[d['dataset'].isin(TARGET_DATASETS) & (~d['train_excluded'].astype(bool))]
    if design == 'brset_src_cv' and fold not in (None, ''):
        # D-S07-11 (5): the bank writes into each D4 fold run that fold's BRSET select rows (source validation, split_role
        # select, oof False; score_bank.py:7-8). They never enter a stratum (assign_strata keeps only oof rows of the fold) and
        # are outside the check; every other BRSET row must still be an oof row of the cell's fold.
        src = ((t['dataset'] == 'brset') & (t['split_role'] == 'select') & (~t['oof'].astype(bool))
               & (t['fold'].astype(float) == float(int(fold))))
        t = t[~src]
    if not len(t):
        raise PermissionError('schema check: no target-stratum rows')
    ok_ext = t['split_role'] == 'external'
    if design == 'pooled_public':
        ok = ok_ext
    else:
        if fold is None or fold == '':
            raise PermissionError('schema check: D4 needs the cell fold')
        b = t['dataset'] == 'brset'
        ok_oof = (t['split_role'] == 'oof') & t['oof'].astype(bool) & (t['fold'].astype(float) == float(int(fold)))
        ok = (~b & ok_ext) | (b & ok_oof)
    if not ok.all():
        bad = t[~ok]
        raise PermissionError('schema check: %d target-stratum row(s) outside the allowed split_role/oof/fold rule (split_role counts %s)'
                              % (len(bad), bad['split_role'].value_counts().to_dict()))


# ---------------------------------------------------------------------------------------------------------------- cell driver
def run_cell_core(tables, t0, cell_index, cell_id, fixed_by_stratum=None, strata=None):
    """TEST-ONLY library entry point: pure computation on in-memory tables (synthetic in tests); it does NOT run the freeze
    check, so its output is never a result. Only `run_cell` / `main` outputs count (RT7-16).
    tables: aggregator -> stratum -> (score, ref)."""
    rows, pops = [], []
    for agg, strat in tables.items():
        fam = 'primary' if agg == 'max' else 'exploratory'
        for name, (score, ref) in strat.items():
            if strata is not None and name not in strata:
                continue
            fx = (fixed_by_stratum or {}).get(name)
            r, p = run_stratum(name, score, ref, t0, STRATA.index(name), cell_index, cell_id, agg, fam, fx)
            rows.extend(r)
            pops.append(p)
    return rows, pops


def write_rows(path, rows):
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator='\n', restval='')
        w.writeheader()
        for r in rows:
            w.writerow({k: (repr(float(v)) if isinstance(v, (float, np.floating)) else v) for k, v in r.items()})


def git_commit(root):
    try:
        return subprocess.check_output(['git', '-C', root, 'rev-parse', 'HEAD'], stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return 'unknown'


def used_rows_sha256(d, fold=None):
    """sha256 of the sorted target rows the run actually uses (stratum, dataset, patient key, score_max, score_mean, referable),
    from the same assignment as the engine (strata_counts.assign_strata). Only the digest leaves the process (RT7-04)."""
    pt, _ = SC.assign_strata(d, fold)
    lines = sorted('%s|%s|%s|%r|%r|%d' % (r.stratum, r.dataset, r.patient_id, float(r.score_max), float(r.score_mean),
                                          int(r.referable)) for r in pt.itertuples(index=False))
    h = hashlib.sha256()
    for ln in lines:
        h.update((ln + chr(10)).encode())
    return h.hexdigest()


def _sha_opt(p):
    return SC.sha_file(p) if p else None


def run_cell(root, cell_id, loader, out_root=None, fixed_by_stratum=None, with_one_image=True, scores_path=None,
             restricted_path=None, fixed_json_path=None, stratacounts_path=None):
    """Entry point: the freeze check runs FIRST (ENGINE_SPEC s.2) and requires a STRATACOUNTS row for the cell.
    loader(run_id, design, fold) -> image-row DataFrame (the parquet reader is engine_io.load_rows; tests inject synthetic
    frames). run.json pins the target rows used, the scores file(s), the fixed-threshold JSON and the strata_counts digest
    (RT7-04). Never overwrites an existing run directory."""
    root = os.path.abspath(root)
    pre = os.path.join(root, 'research', 'prereg')
    t0, t0row = check_freeze_engine(os.path.join(pre, 'FREEZE_MANIFEST.md'), root, cell_id,
                                    [os.path.join(pre, 'T0_VALUES.csv'), os.path.join(pre, 'T0_LATE.csv')],
                                    stratacounts_path=stratacounts_path)
    with open(os.path.join(pre, 'CELLS_DECLARED.csv'), newline='') as fh:
        cells = list(csv.DictReader(fh))
    ci = [i for i, c in enumerate(cells) if c['cell_id'] == cell_id]
    if len(ci) != 1:
        raise PermissionError('cell not declared: %s' % cell_id)
    c = cells[ci[0]]
    rid = os.path.basename(c['source_run_dir'].replace('\\', '/'))
    fold = c['fold'] if c['design'] == 'brset_src_cv' else None
    final_dir = os.path.join(out_root or os.path.join(root, 'runs'), 'p4-' + cell_id)
    if os.path.exists(final_dir):
        raise FileExistsError(final_dir)                       # a completed run directory is never overwritten
    t_start = time.time()
    if fixed_by_stratum is None and fixed_json_path:
        import engine_io
        fixed_by_stratum = engine_io.read_fixed_json(fixed_json_path)
    d = loader(rid, c['design'], fold)
    check_target_schema(d, c['design'], fold)                  # D-S07-7 (d): before any estimate and before any output
    out_dir = final_dir + '.partial'                           # built here, renamed when complete (a crash leaves only .partial)
    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)                                 # incomplete output of an earlier crash; deterministic, rebuilt
    os.makedirs(out_dir)
    tables, n_both = patient_tables(d, fold, one_image_entropy=[SEED0, ci[0], 77] if with_one_image else None)
    rows, pops = run_cell_core(tables, t0, ci[0], cell_id, fixed_by_stratum)
    for s in STRATA:
        sr = [r for r in rows if r['stratum'] == s]
        if sr:
            write_rows(os.path.join(out_dir, 'engine_%s.csv' % s), sr)
    run = dict(cell_id=cell_id, cell_index=ci[0], t0=t0, t0_row_sha256=t0row['row_sha256'], seeds=[SEED0, 'stratum_index', ci[0]],
               engine_files={rel: SC.sha_file(os.path.join(root, rel)) for rel in engine_files(root)},
               manifest_sha256=SC.sha_file(os.path.join(pre, 'FREEZE_MANIFEST.md')),
               stratacounts_sha256=t0row['stratacounts_sha256'], target_rows_sha256=used_rows_sha256(d, fold),
               scores_file_sha256=_sha_opt(scores_path), restricted_file_sha256=_sha_opt(restricted_path),
               fixed_json_sha256=_sha_opt(fixed_json_path), git_commit=git_commit(root),
               date=time.strftime('%a %b %d %H:%M:%S %Z %Y'), wall_seconds=time.time() - t_start,
               both_camera_brset_patients=SC.both_text(n_both), populations=pops)
    with open(os.path.join(out_dir, 'run.json'), 'w') as fh:
        json.dump(run, fh, indent=1, default=str)
    os.replace(out_dir, final_dir)
    return final_dir


def main():
    import argparse
    import engine_io
    ap = argparse.ArgumentParser()
    ap.add_argument('--cell', required=True)
    ap.add_argument('--root', required=True, help='paperA folder')
    ap.add_argument('--scores', required=True)
    ap.add_argument('--restricted')
    ap.add_argument('--fixed-json', help='json written by engine_io.write_fixed_json')
    ap.add_argument('--stratacounts', required=True, help='strata_counts output csv; its sha256 must equal the STRATACOUNTS manifest row (D-S07-7 a)')
    a = ap.parse_args()
    loader = lambda rid, design, fold: engine_io.load_rows(a.scores, a.restricted, rid)
    print(run_cell(a.root, a.cell, loader, scores_path=a.scores, restricted_path=a.restricted, fixed_json_path=a.fixed_json,
                   stratacounts_path=a.stratacounts))


if __name__ == '__main__':
    main()
