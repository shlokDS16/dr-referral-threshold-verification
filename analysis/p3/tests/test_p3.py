"""Tests on SYNTHETIC data only (no real score or label file is opened). All prevalences and counts below are made-up fixtures.
Run: python -I analysis/p3/tests/test_p3.py
"""
import sys, os, unittest, tempfile, hashlib, csv, shutil
sys.path.append(r"<HOME>\AppData\Roaming\Python\Python314\site-packages")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.stats import binom
import risk_exact as R
import make_t0 as T
import strata_counts as S


class TestRules(unittest.TestCase):
    def test_r_table(self):  # exact binomial values
        for k, r in ((28, 0), (29, 1), (45, 1), (46, 2), (60, 2), (100, 5), (117, 7)):
            self.assertEqual(R.r_of_k(k), r)

    def test_kmin(self):
        self.assertGreater(binom.cdf(0, 28, .1), .05)
        self.assertLessEqual(binom.cdf(0, 29, .1), .05)

    def test_nstar_rule(self):  # defining property, made-up prevalences
        for p in (0.03, 0.08, 0.15, 0.35, 0.6):
            n = R.nstar(p)
            self.assertGreaterEqual(binom.sf(28, n, p), 0.95)
            self.assertLess(binom.sf(28, n - 1, p), 0.95)

    def test_rand_exact_is_005_binomial(self):
        for k in (29, 33, 46, 75, 117):
            r, lam = R.r_of_k(k), R.lam_of_k(k)
            self.assertTrue(0 <= lam <= 1)
            v = (1 - lam) * binom.cdf(r - 1, k, .1) + lam * binom.cdf(r, k, .1)
            self.assertAlmostEqual(v, 0.05, places=12)

    def test_infinite_limit_matches_binomial(self):
        o = R.risks(10 ** 6, 70000, 1500, 500, finite=False)
        ks = np.arange(29, 501)
        pk = binom.pmf(ks, 500, .07)
        va = sum(p * binom.cdf(R.r_of_k(int(k)) - 1, int(k), .1) for k, p in zip(ks, pk)) / pk.sum()
        self.assertAlmostEqual(o['V'], va, places=9)
        self.assertLessEqual(o['V_rand'], .05 + 1e-12)

    def test_finite_not_above_binomial(self):
        a = R.risks(2000, 150, 30, 400, finite=True)
        b = R.risks(2000, 150, 30, 400, finite=False)
        self.assertLessEqual(a['V'], b['V'] + 1e-9)
        self.assertLessEqual(a['V_rand'], .05 + 1e-12)

    def test_cr_below_005_when_unsafe(self):
        o = R.risks(2000, 300, 60, 400)
        self.assertEqual(o['applies'], 'consumer')
        self.assertLessEqual(o['CR'], .05 + 1e-12)
        self.assertLessEqual(o['CR_rand'], .05 + 1e-12)

    def test_applies_integer_boundary(self):
        self.assertEqual(R.risks(2000, 300, 30, 400)['applies'], 'producer')  # S(t0) = 0.90 exactly
        self.assertEqual(R.risks(2000, 300, 31, 400)['applies'], 'consumer')

    def test_pr_cr_complement(self):
        o = R.risks(2000, 300, 6, 400)
        self.assertAlmostEqual(o['PR'] + o['CR'], o['p_cert'], places=12)
        self.assertEqual(o['applies'], 'producer')

    def test_exact_vs_simulation(self):
        """Brute-force finite stratum (N = 600, K = 150, n = 300): replicate frequencies against exact values (4 MC SE)."""
        rng = np.random.default_rng(7)
        N, K, n = 600, 150, 300
        score = np.concatenate([rng.normal(2.0, 1, K), rng.normal(0, 1, N - K)])
        lab = np.r_[np.ones(K, bool), np.zeros(N - K, bool)]
        pos = np.sort(score[lab])
        t0 = pos[12]
        J = int((pos < t0).sum())
        self.assertEqual(J, 12)
        M = 20000
        cert = low = keep = vmiss = vmiss_r = 0
        for _ in range(M):
            idx = rng.choice(N, n, replace=False)
            x = np.sort(score[idx][lab[idx]])
            k = len(x)
            if k < 29:
                continue
            cert += 1
            r = R.r_of_k(k)
            tc = x[r - 1]
            low += tc < t0
            keep += tc >= t0
            vmiss += (pos >= tc).sum() < 0.9 * K
            lam = R.lam_of_k(k)
            tcr = x[r] if rng.random() < lam else x[r - 1]
            vmiss_r += (pos >= tcr).sum() < 0.9 * K
        o = R.risks(N, K, J, n)

        def chk(sim, ex, base, name):
            se = np.sqrt(max(ex * (1 - ex), 1e-6) / base)
            self.assertLess(abs(sim - ex), 4 * se + 1e-9, name)
        chk(cert / M, o['p_cert'], M, 'p_cert')
        chk(low / M, o['PR'], M, 'PR')
        chk(keep / M, o['CR'], M, 'CR')
        chk(vmiss / cert, o['V'], cert, 'V')
        chk(vmiss_r / cert, o['V_rand'], cert, 'V_rand')


def _src_frame(seed=1):
    rng = np.random.default_rng(seed)
    rows = []
    for ds, role, n, run in (('ddr', 'select', 400, 'r0'), ('aptos2019', 'select', 200, 'r0'), ('ddr', 'train', 300, 'r0'),
                             ('deepdrid', 'external', 200, 'r0'), ('brset', 'external', 200, 'r0')):
        for i in range(n):
            g = float(rng.integers(0, 5))
            rows.append(dict(dataset=ds, split_role=role, run_id=run, fold=-1, oof=False, image_id='%s%d' % (ds, i),
                             train_excluded=bool(i % 50 == 0), icdr_grade=g, gradable=True, has_label=True,
                             logit_k2=float(rng.normal(g, 1)), patient_id=None))
    return pd.DataFrame(rows)


def _d4_frame(seed=2):
    """BRSET D4 fold run r4f2: select rows (fold 2, not oof), oof rows of fold 2 (evaluation fold), other-fold rows."""
    rng = np.random.default_rng(seed)
    rows = []
    for role, oof, fold, run, npat in (('select', False, 2, 'r4f2', 120), ('oof', True, 2, 'r4f2', 100),
                                       ('select', False, 3, 'r4f3', 80), ('external', False, 2, 'r4f2', 50)):
        ds = 'mbrset' if role == 'external' else 'brset'
        for p in range(npat):
            for im in range(2):
                g = float(rng.integers(0, 5))
                rows.append(dict(dataset=ds, split_role=role, run_id=run, fold=fold, oof=oof,
                                 image_id='%s-%s-%d-%d' % (ds, role, p, im), train_excluded=False, icdr_grade=g, gradable=True,
                                 has_label=True, logit_k2=float(rng.normal(g, 1)), patient_id='%s-%d-%d' % (role, fold, p)))
    return pd.DataFrame(rows)


class TestT0(unittest.TestCase):
    def test_formula(self):
        x = np.arange(1, 101, dtype=float)
        t0, K = T.t0_from_values(x[::-1])
        self.assertEqual((t0, K), (11.0, 100))
        self.assertAlmostEqual((x >= t0).mean(), 0.90)
        self.assertLess((x >= 12).mean(), 0.90)

    def test_source_only_and_allowlist(self):
        d = _src_frame()
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, 'x.parquet')
            pq.write_table(pa.Table.from_pandas(d), p)
            r = T.source_t0(p, 'pooled_public', 'r0')
            self.assertEqual(r['n_all'], 600)
            sel = d[d.split_role.eq('select') & ~d.train_excluded & (d.icdr_grade >= 2)]
            self.assertEqual(r['K'], len(sel))
            self.assertEqual(r['t0'], float(np.sort(sel.logit_k2.to_numpy())[r['K'] // 10]))
            with self.assertRaises(PermissionError):
                T.source_t0(p, 'pooled_public', 'r0', allow=('ddr', 'deepdrid'))
            with self.assertRaises(PermissionError):
                T.source_t0(p, 'pooled_public', 'r0', allow=('brset',))
            with self.assertRaises(PermissionError):
                T.source_t0(p, 'brset_src_cv', 'r0', fold=2, allow=('ddr',))

    def test_target_rows_change_nothing(self):
        d = _src_frame()
        d2 = d.copy()
        m = d2.dataset.isin(['deepdrid', 'brset'])
        d2.loc[m, 'logit_k2'] = 99.0
        d2.loc[m, 'icdr_grade'] = 4.0
        with tempfile.TemporaryDirectory() as td:
            a, b = os.path.join(td, 'a.parquet'), os.path.join(td, 'b.parquet')
            pq.write_table(pa.Table.from_pandas(d), a)
            pq.write_table(pa.Table.from_pandas(d2), b)
            ra, rb = T.source_t0(a, 'pooled_public', 'r0'), T.source_t0(b, 'pooled_public', 'r0')
            self.assertEqual((ra['t0'], ra['digest']), (rb['t0'], rb['digest']))

    def test_d4_training_fold_only(self):
        d = _d4_frame()
        d2 = d.copy()
        m = d2.oof | (d2.run_id != 'r4f2') | (d2.dataset == 'mbrset')  # evaluation-fold, other-fold and target rows
        d2.loc[m, 'logit_k2'] = 99.0
        d2.loc[m, 'icdr_grade'] = 4.0
        with tempfile.TemporaryDirectory() as td:
            a, b = os.path.join(td, 'a.parquet'), os.path.join(td, 'b.parquet')
            pq.write_table(pa.Table.from_pandas(d), a)
            pq.write_table(pa.Table.from_pandas(d2), b)
            ra = T.source_t0(a, 'brset_src_cv', 'r4f2', fold=2)
            rb = T.source_t0(b, 'brset_src_cv', 'r4f2', fold=2)
            self.assertEqual((ra['t0'], ra['digest']), (rb['t0'], rb['digest']))
            self.assertEqual(ra['n_all'], 240)  # 120 select patients x 2 images; no oof, no other fold, no mbrset
            self.assertEqual(ra['unit'], 'patient')
            sel = d[(d.run_id == 'r4f2') & (d.split_role == 'select')]
            g = sel.groupby('patient_id').agg(sc=('logit_k2', 'max'), mg=('icdr_grade', 'max'))
            ref = np.sort(g.loc[g.mg >= 2, 'sc'].to_numpy())
            self.assertEqual(ra['K'], len(ref))
            self.assertEqual(ra['t0'], float(ref[len(ref) // 10]))
            with self.assertRaises(PermissionError):
                T.source_t0(a, 'brset_src_cv', 'r4f2', fold=2, allow=('brset', 'mbrset'))

    def test_late_row_append_and_digest(self):
        d = _d4_frame()
        with tempfile.TemporaryDirectory() as td:
            pq.write_table(pa.Table.from_pandas(d), os.path.join(td, 'bb__brset_src_cv.parquet'))
            cell = dict(cell_id='D4-bb-s0-f2', design='brset_src_cv', backbone='bb', seed='0', fold='2',
                        source_run_dir='x\\runs\\r4f2')
            row = T.cell_row(cell, td, td)
            self.assertEqual(row['row_sha256'], T.row_hash(row))
            late = os.path.join(td, 'T0_LATE.csv')
            T.write_rows(late, [row], append=True)
            with open(late, newline='') as fh:
                back = list(csv.DictReader(fh))
            self.assertEqual(len(back), 1)
            self.assertEqual(T.row_hash(back[0]), back[0]['row_sha256'])
            with self.assertRaises(PermissionError):
                T.cell_row(cell, td, None)  # D4 refused without the restricted dir


class TestStrata(unittest.TestCase):
    def test_assignment_and_counts(self):
        rows = []

        def add(ds, pid, cam, g, s=0.0, ex=False):
            rows.append(dict(dataset=ds, patient_id=pid, camera=cam, icdr_grade=g, train_excluded=ex, logit_k2=s,
                             oof=False, fold=-1))
        for i in range(30):
            add('brset', 'p%d' % i, 'Canon CR', 3.0 if i < 10 else 0.0)
        for i in range(30, 50):
            add('brset', 'p%d' % i, 'NIKON NF5050', 2.0 if i < 35 else 1.0)
        add('brset', 'b1', 'Canon CR', 0.0); add('brset', 'b1', 'NIKON NF5050', 2.0); add('brset', 'b1', 'NIKON NF5050', 2.0)
        add('brset', 'b2', 'Canon CR', 0.0); add('brset', 'b2', 'NIKON NF5050', 2.0)
        add('brset', 'x', 'Canon CR', 4.0, ex=True)
        add('brset', 'na', 'Canon CR', np.nan)
        for i in range(10):
            add('mbrset', 'm%d' % i, 'handheld', 2.0 if i < 4 else 0.0)
            add('mbrset', 'm%d' % i, 'handheld', 0.0)
        pt, nb = S.assign_strata(pd.DataFrame(rows))
        self.assertEqual(nb, 2)
        self.assertEqual(S.both_text(nb), 'fewer than 11')
        t = pt.set_index(['stratum', 'patient_id'])
        self.assertTrue(t.loc[('BRSET-Nikon', 'b1'), 'referable'])
        self.assertNotIn(('BRSET-Canon', 'b1'), t.index)
        self.assertIn(('BRSET-Canon', 'b2'), t.index)
        self.assertFalse(t.loc[('BRSET-Canon', 'b2'), 'referable'])
        self.assertNotIn('x', pt.patient_id.values)
        c = {r['stratum']: r for r in S.counts(pt)}
        self.assertEqual(c['mBRSET']['N_patients'], 10)
        self.assertEqual(c['mBRSET']['K_referable'], 4)
        self.assertEqual(c['BRSET-Canon']['K_referable'], 10)
        self.assertIn('n_star_above_pool', c['mBRSET'])

    def test_d4_population_is_out_of_fold(self):
        rows = []
        for fold in range(5):
            for p in range(20):
                rows.append(dict(dataset='brset', patient_id='f%d-%d' % (fold, p), camera='Canon CR', icdr_grade=2.0 if p < 5 else 0.0,
                                 train_excluded=False, logit_k2=0.0, oof=True, fold=fold))
        rows.append(dict(dataset='brset', patient_id='sel', camera='Canon CR', icdr_grade=3.0, train_excluded=False,
                         logit_k2=0.0, oof=False, fold=1))
        pt, _ = S.assign_strata(pd.DataFrame(rows), fold=1)
        self.assertEqual(len(pt), 20)  # only the fold-1 out-of-fold patients
        self.assertNotIn('sel', pt.patient_id.values)

    def test_k5_cohort_rule(self):
        rows = [dict(stratum='BRSET-Canon', K5_pass=True), dict(stratum='BRSET-Nikon', K5_pass=False),
                dict(stratum='mBRSET', K5_pass=True), dict(stratum='DeepDRiD', K5_pass=False)]
        self.assertEqual(S.k5_cohorts(rows), {'DeepDRiD': False, 'mBRSET': True, 'BRSET': True})

    def test_freeze_guard_and_t0_order(self):
        with tempfile.TemporaryDirectory() as td:
            root = td
            for rel in S.REQUIRED_FILES:
                os.makedirs(os.path.dirname(os.path.join(root, rel)), exist_ok=True)
                with open(os.path.join(root, rel), 'w') as fh:
                    fh.write('content of ' + rel)
            files = {rel: hashlib.sha256(('content of ' + rel).encode()).hexdigest() for rel in S.REQUIRED_FILES}
            row = dict(cell_id='C1', design='pooled_public', backbone='b', seed='0', fold='', run_id='r', t0='0.5', unit='image',
                       n_referable_source_units=100, n_source_units=500, n_select_rows_before_filters=520,
                       select_rows_sha256='aa', scores_file_sha256='bb')
            row['row_sha256'] = T.row_hash(row)
            t0f = os.path.join(root, 'research', 'prereg', 'T0_LATE.csv')
            T.write_rows(t0f, [row], append=True)
            man = os.path.join(root, 'research', 'prereg', 'FREEZE_MANIFEST.md')

            def write_man(skip=None, t0row=True, bad=False):
                with open(man, 'w') as fh:
                    for rel, h in files.items():
                        if rel != skip:
                            fh.write('FILE %s %s\n' % (rel, ('0' * 64) if bad and rel == S.REQUIRED_FILES[0] else h))
                    if t0row:
                        fh.write('T0ROW C1 %s\n' % row['row_sha256'])
            write_man()
            S.check_freeze(man, root, 'C1', [t0f])  # passes
            write_man(skip=S.REQUIRED_FILES[3])
            with self.assertRaises(PermissionError):
                S.check_freeze(man, root, 'C1', [t0f])
            write_man(t0row=False)  # a hash string inside a comment or a missing T0ROW does not pass
            with self.assertRaises(PermissionError):
                S.check_freeze(man, root, 'C1', [t0f])
            write_man(bad=True)
            with self.assertRaises(PermissionError):
                S.check_freeze(man, root, 'C1', [t0f])
            write_man()
            with self.assertRaises(PermissionError):
                S.check_freeze(man, root, 'C2', [t0f])  # no committed t0 row for another cell
            with open(man, 'a') as fh:
                fh.write('# ' + row['row_sha256'] + '\n')


if __name__ == '__main__':
    unittest.main(verbosity=2)
