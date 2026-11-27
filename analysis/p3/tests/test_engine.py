"""Tests of the P4 engine on SYNTHETIC data only (made-up fixtures; no parquet, no score or label file, no restricted folder).
Run: python -I analysis/p3/tests/test_engine.py   (ENGINE_SPEC_P4.md s.6 items 1-7 and 9; item 8 is engine_bench.py)
"""
import sys, os, unittest, tempfile, hashlib, csv, itertools, io, json
sys.path.append(r"<HOME>\AppData\Roaming\Python\Python314\site-packages")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import numpy as np
import pandas as pd
from scipy.stats import binom
import risk_exact as R
import make_t0 as T
import strata_counts as S
import engine as E
import engine_boot as EB
import engine_tables as ET
import engine_io as IO
import engine_drivers as ED
import engine_summary as SM
import engine_disclose as DS


def synth(N, K, seed, ties=False, shift=1.5):
    rng = np.random.default_rng(seed)
    ref = np.zeros(N, bool)
    ref[:K] = True
    sc = np.where(ref, rng.normal(shift, 1, N), rng.normal(-1, 1, N))
    if ties:
        sc = np.round(sc * 2) / 2
    return sc, ref


def t0_at(sc, ref, offset):
    return float(np.sort(sc[ref])[len(sc[ref]) // 10 + offset])


class TestExactMatch(unittest.TestCase):
    """Item 1: replicate p_cert, V, PR, CR within 3 MC SE of risk_exact.risks(finite=True); randomized V against its exact value."""
    def _check(self, N, K, off, n, ties, M=40000):
        sc, ref = synth(N, K, N + K + off, ties)
        st = E.Stratum(sc, ref)
        t0 = t0_at(sc, ref, off)
        J = st.J(t0)
        ex = R.risks(N, K, J, n, True)
        exb = R.risks(N, K, J, n, False)
        rep = E.draw_reps(st, n, M, E.Seeder(0, 0), 0)
        rows = {r['rule']: r for r in E.rep_rows(st, t0, rep, n, M, M, None, ex, exb)}
        r2 = rows['P2_exact']
        se = lambda p, m: np.sqrt(p * (1 - p) / m)
        self.assertLessEqual(abs(r2['p_cert'] - ex['p_cert']), 3 * se(ex['p_cert'], M))
        ncp = r2['n_cert']
        if ties:   # ties only add flagged patients: simulated V sits at or below the analytic value
            self.assertLessEqual(r2['V'], ex['V'] + 3 * se(ex['V'], ncp))
        else:
            self.assertLessEqual(abs(r2['V'] - ex['V']), 3 * se(ex['V'], ncp), 'V')
            self.assertLessEqual(abs(r2['p_lower'] - ex['PR']), 3 * se(max(ex['PR'], 1e-9), M) + 1e-12, 'PR')
            self.assertLessEqual(abs(r2['p_keep'] - ex['CR']), 3 * se(max(ex['CR'], 1e-9), M) + 1e-12, 'CR')
            rr = rows['P2_rand']
            self.assertLessEqual(abs(rr['V'] - ex['V_rand']), 3 * se(ex['V_rand'], ncp), 'V_rand')
        return rows

    def test_several_strata(self):
        for N, K, off, n, ties in ((3000, 300, 3, 300, False), (1500, 560, 0, 150, False), (2000, 250, 10, 400, False),
                                    (5000, 400, -2, 500, False), (1200, 300, 2, 200, False)):
            with self.subTest(N=N, K=K, off=off, n=n):
                self._check(N, K, off, n, ties)

    def test_ties(self):
        self._check(2000, 300, 3, 300, True)

    def test_randomized_v_near_005_in_binomial_limit(self):
        st = E.Stratum(*synth(60000, 6000, 3))
        rep = E.draw_reps(st, 400, 40000, E.Seeder(0, 1), 0)
        t = rep.tcr[rep.cert]
        v = float((~st.meets(t)).mean())
        self.assertLess(abs(v - 0.05), 3 * np.sqrt(0.05 * 0.95 / rep.cert.sum()) + 0.004)  # finite correction < 0.004 at N = 60,000

    def test_explicit_draws_match_rank_sampling(self):
        """The distributional shortcut against explicit uniform subsets (module note)."""
        st = E.Stratum(*synth(400, 120, 11))
        n, M = 100, 3000
        k_e, tc_e = E.draw_reps_explicit(st, n, M, np.random.default_rng(1))
        rep = E.draw_reps(st, n, M, E.Seeder(0, 0), 0)
        self.assertLess(abs(k_e.mean() - rep.k.mean()), 4 * k_e.std() / np.sqrt(M) * np.sqrt(2))
        ce, cr = ~np.isnan(tc_e), rep.cert
        self.assertLess(abs(ce.mean() - cr.mean()), 4 * np.sqrt(0.25 / M) * np.sqrt(2))
        rk = lambda t: np.searchsorted(st.sref, t, side='left') + 1      # rank of the threshold among the referable scores
        ra, rb = rk(tc_e[ce]), rk(rep.tc[cr])
        for a in (1, 2, 3, 5, 8, 12):          # the rank distribution is discrete: compare P(rank <= a)
            pa, pb = float((ra <= a).mean()), float((rb <= a).mean())
            self.assertLess(abs(pa - pb), 4 * np.sqrt(0.25 / ce.sum()) * np.sqrt(2), 'rank <= %d' % a)


class TestBruteForce(unittest.TestCase):
    """Item 2: a tiny stratum with all n-subsets enumerated; rule constants patched for the test (restored afterwards)."""
    def setUp(self):
        self.old = (R.KMIN, R.DELTA)
        R.KMIN, R.DELTA = 5, 0.6        # r_k = 1 for k = 5..; the engine reads these through risk_exact at call time

    def tearDown(self):
        R.KMIN, R.DELTA = self.old

    def test_enumeration(self):
        N, K, n = 14, 9, 10
        rng = np.random.default_rng(4)
        sc = np.concatenate([np.sort(rng.normal(1, 1, K)), rng.normal(-1, 1, N - K)])
        ref = np.concatenate([np.ones(K, bool), np.zeros(N - K, bool)])
        st = E.Stratum(sc, ref)
        t0 = float(np.sort(sc[:K])[2])
        J = st.J(t0)
        tot = pc = v = vr = pr = cr = prr = crr = 0
        for sub in itertools.combinations(range(N), n):
            sub = np.array(sub)
            rs = np.sort(sc[sub][ref[sub]])
            k = len(rs)
            tot += 1
            if k < R.KMIN:
                continue
            r = E.rk_of(k)
            lam = E.lam_of(k)
            tc = rs[r - 1]
            tcr_ = rs[r] if r < k else rs[r - 1]
            pc += 1
            v += float(not st.meets(tc))
            vr += (1 - lam) * float(not st.meets(tc)) + lam * float(not st.meets(tcr_))
            low, lowr = float(tc < t0), float(tcr_ < t0)
            pr += low
            cr += 1 - low
            prr += (1 - lam) * low + lam * lowr
            crr += (1 - lam) * (1 - low) + lam * (1 - lowr)
        ex = R.risks(N, K, J, n, True)
        self.assertAlmostEqual(pc / tot, ex['p_cert'], places=12)
        self.assertAlmostEqual(v / pc, ex['V'], places=12)
        self.assertAlmostEqual(vr / pc, ex['V_rand'], places=12)
        self.assertAlmostEqual(pr / tot, ex['PR'], places=12)
        self.assertAlmostEqual(cr / tot, ex['CR'], places=12)
        self.assertAlmostEqual(prr / tot, ex['PR_rand'], places=12)
        self.assertAlmostEqual(crr / tot, ex['CR_rand'], places=12)
        # the engine's replicate sampler against the same enumeration (3 MC SE)
        M = 200000
        rep = E.draw_reps(st, n, M, E.Seeder(0, 9), 0)
        c = rep.cert
        se = lambda p, m: np.sqrt(p * (1 - p) / m) + 1e-12
        self.assertLess(abs(c.mean() - pc / tot), 3 * se(pc / tot, M))
        self.assertLess(abs((~st.meets(rep.tc[c])).mean() - v / pc), 3 * se(v / pc, c.sum()))
        self.assertLess(abs((~st.meets(rep.tcr[c])).mean() - vr / pc), 3 * se(vr / pc, c.sum()))
        self.assertLess(abs((c & (rep.tc < t0)).mean() - pr / tot), 3 * se(pr / tot, M))


class TestPopulation(unittest.TestCase):
    """Item 3: oracle, S, Q, FPR against brute-force definitions; refer when score >= threshold; ties flagged."""
    def test_definitions_with_ties(self):
        sc, ref = synth(500, 120, 2, ties=True)
        st = E.Stratum(sc, ref)
        ts = np.unique(sc)
        for t in ts[::7]:
            self.assertAlmostEqual(float(st.S(t)), float(np.mean(sc[ref] >= t)))
            self.assertAlmostEqual(float(st.Q(t)), 1000 * float(np.mean(sc >= t)))
            self.assertAlmostEqual(float(st.F(t)), float(np.mean(sc[~ref] >= t)))
        best = max(t for t in ts if np.sum(sc[ref] >= t) / ref.sum() >= 0.9 - 1e-12 and 10 * np.sum(sc[ref] >= t) >= 9 * ref.sum())
        self.assertEqual(st.oracle(), best)
        self.assertTrue(st.meets(st.oracle()))
        above = ts[ts > st.oracle()]
        if len(above):
            self.assertFalse(st.meets(above.min()))
        t0 = float(np.sort(sc[ref])[5])
        self.assertEqual(st.J(t0), int(np.sum(sc[ref] < t0)))
        self.assertEqual(st.ties_ref_at(t0), int(np.sum(sc[ref] == t0)))

    def test_oracle_equals_t0_formula_without_ties(self):
        sc, ref = synth(800, 200, 5)
        st = E.Stratum(sc, ref)
        self.assertEqual(st.oracle(), float(np.sort(sc[ref])[200 // 10]))

    def test_n_grid(self):
        ns, ns_star, below = E.n_grid(2000, 300)           # made-up N and K
        self.assertEqual(ns_star, R.nstar(0.15))
        self.assertTrue(set(ns) <= set(E.GRID) | {ns_star})
        self.assertTrue(max(ns) <= 1000)
        ns2, s2, below2 = E.n_grid(120, 60)                # n* above the pool cap: reported at floor(N/2), flagged
        self.assertTrue(below2)
        self.assertIn(60, ns2)
        self.assertEqual(len(ns2), len(set(ns2)))

    def test_wilson_definition(self):
        for k in (29, 60, 200):
            r = E.wilson_rank(k)
            m = r - 1
            self.assertGreaterEqual(E.wilson_lb(1 - m / k, k), 0.90)
            self.assertLess(E.wilson_lb(1 - (m + 1) / k, k), 0.90) if m + 1 <= k else None
        self.assertGreaterEqual(E.wilson_rank(29), 1)


class TestRuleProperties(unittest.TestCase):
    def test_p1_never_raises_p2_can_be_negative(self):
        sc, ref = synth(3000, 300, 8)
        st = E.Stratum(sc, ref)
        t0 = t0_at(sc, ref, 3)
        rep = E.draw_reps(st, 300, 5000, E.Seeder(0, 0), 0)
        thr, _ = E.thresholds_for_rules(st, t0, rep, None)
        q0 = st.Q(t0)
        self.assertTrue((thr['P1_exact'] <= t0).all() and (thr['P1_rand'] <= t0).all())
        self.assertGreaterEqual(float((st.Q(thr['P1_exact']) - q0).min()), 0.0)
        # constructed case: a very safe t0 (the lowest referable score) is raised by certify-always, so Delta_P2 < 0
        t_low = float(st.sref[0])
        rows = {r['rule']: r for r in E.rep_rows(st, t_low, rep, 300, 5000, 5000, None, None, None)}
        self.assertLess(rows['P2_exact']['delta'], 0.0)
        self.assertGreaterEqual(rows['P1_exact']['delta_min_draw'], 0.0)
        self.assertLess(rows['P2_exact']['delta_min_draw'], 0.0)

    def test_declined_draws_keep_t0(self):
        sc, ref = synth(3000, 300, 8)
        st = E.Stratum(sc, ref)
        t0 = t0_at(sc, ref, 3)
        rep = E.draw_reps(st, 50, 4000, E.Seeder(0, 0), 0)      # k < 29 in most draws
        thr, _ = E.thresholds_for_rules(st, t0, rep, None)
        self.assertTrue((thr['P1_exact'][~rep.cert] == t0).all())
        self.assertTrue((thr['P2_exact'][~rep.cert] == t0).all())
        self.assertTrue(np.isnan(rep.tc[~rep.cert]).all())

    def test_decomposition_identity_random_cells(self):
        rng = np.random.default_rng(0)
        for i in range(6):
            N = int(rng.integers(800, 4000))
            K = int(rng.integers(120, max(121, N // 4)))
            sc, ref = synth(N, K, 100 + i, ties=bool(i % 2), shift=float(rng.uniform(0.5, 2.5)))
            st = E.Stratum(sc, ref)
            t0 = t0_at(sc, ref, int(rng.integers(-3, 8)))
            n = int(min(300, N // 2))
            rep = E.draw_reps(st, n, 6000, E.Seeder(0, i), 0)
            rows = {r['rule']: r for r in E.rep_rows(st, t0, rep, n, 6000, 6000, None, None, None)}
            for p in ('P1_exact', 'P2_exact'):
                if rows[p]['n_cert'] > 0:
                    self.assertLess(abs(rows[p]['identity_resid']), 1e-9)
                    r = rows[p]
                    self.assertAlmostEqual(r['delta'], -r['offset'] + r['discreteness'] + r['info_cost'], places=8)


class TestReproducibility(unittest.TestCase):
    def test_same_seed_same_csv_and_topup_keeps_first_block(self):
        sc, ref = synth(1500, 400, 3)
        t0 = t0_at(sc, ref, 3)
        paths = []
        with tempfile.TemporaryDirectory() as td:
            for i in range(2):
                rows, pop = E.run_stratum('mBRSET', sc, ref, t0, 3, 5, 'C1', n_list=[100, 300])
                p = os.path.join(td, 'a%d.csv' % i)
                E.write_rows(p, rows)
                paths.append(open(p, 'rb').read())
        self.assertEqual(paths[0], paths[1])
        self.assertTrue(len(paths[0]) > 500)
        st = E.Stratum(sc, ref)
        sd = E.Seeder(3, 5)
        b0 = E.draw_reps(st, 300, E.BLOCK, sd, 0)
        b1 = E.draw_reps(st, 300, E.BLOCK, sd, 1)
        b0b = E.draw_reps(st, 300, E.BLOCK, sd, 0)
        self.assertTrue(np.array_equal(b0.k, b0b.k) and np.array_equal(b0.tc, b0b.tc, equal_nan=True))
        self.assertFalse(np.array_equal(b0.k, b1.k))
        one = E.Reps.concat([b0])
        two = E.Reps.concat([b0, b1])
        r1 = {r['rule']: r for r in E.rep_rows(st, t0, two, 300, E.BLOCK, 2 * E.BLOCK, None, None, None)}
        r0 = {r['rule']: r for r in E.rep_rows(st, t0, E.Reps.concat([b0, b1, E.draw_reps(st, 300, E.BLOCK, sd, 2)]), 300,
                                               E.BLOCK, 2 * E.BLOCK, None, None, None)}
        for rule in ('P1_exact', 'P2_exact'):     # a top-up block leaves every statistic from the first blocks unchanged
            for col in ('p_cert', 'V', 'p_lower', 'delta', 'identity_resid'):
                self.assertEqual(r1[rule][col], r0[rule][col])

    def test_seed_key(self):
        a = E.Seeder(1, 2).rng(100, 0, 0).random(3)
        b = np.random.default_rng(np.random.SeedSequence([20261125, 1, 2], spawn_key=(100, 0, 0))).random(3)
        self.assertTrue(np.array_equal(a, b))
        self.assertEqual(E.STRATA, ('DeepDRiD', 'BRSET-Canon', 'BRSET-Nikon', 'mBRSET'))


class TestNoLeak(unittest.TestCase):
    def test_nonreferable_scores_do_not_change_thresholds(self):
        sc, ref = synth(2000, 300, 6)
        sc2 = sc.copy()
        sc2[~ref] = np.random.default_rng(0).normal(-1, 2, (~ref).sum())     # outsiders' scores changed
        rep1 = E.draw_reps(E.Stratum(sc, ref), 200, 3000, E.Seeder(0, 0), 0)
        rep2 = E.draw_reps(E.Stratum(sc2, ref), 200, 3000, E.Seeder(0, 0), 0)
        self.assertTrue(np.array_equal(rep1.tc, rep2.tc, equal_nan=True) and np.array_equal(rep1.k, rep2.k))

    def test_no_patient_level_columns_and_small_cells(self):
        for c in E.COLUMNS:
            self.assertNotIn(c, ('score', 'patient_id', 'label', 'logit_k2'))
        self.assertEqual(ET.small(5), '<11')
        self.assertEqual(ET.small(0), 0)
        self.assertEqual(ET.small(11), 11)
        raw = ET.fn_audit(np.arange(30.0), np.arange(30) >= 10, np.where(np.arange(30) >= 10, 2 + np.arange(30) % 3, 0),
                          {'t0': 12.0})
        self.assertEqual(sum(r['n_referable'] for r in raw if r['grade'] != 'all'), 20)       # raw run output stays exact
        rows, _ = DS.bar11_shared(raw, 30)
        for r in rows:
            for f in ('n_referable', 'n_missed'):
                v = r[f]
                self.assertTrue(v in ('<11', 'suppressed') or v == 0 or v >= 11)

    def test_both_camera_text_uses_strata_counts(self):
        self.assertEqual(S.both_text(2), 'fewer than 11')
        t = ET.table1([dict(stratum='BRSET-Canon', N_patients=100, K_referable=30, prevalence=.3, images_per_patient=1.0,
                            n_star=100, n_star_above_pool=True, K5_pass=False)],
                      {'BRSET-Canon': synth(100, 30, 1)}, 0.0, 2)
        self.assertEqual(t[0]['both_camera_brset'], 'fewer than 11')


def _image_frame(seed=0, n_per=160):
    rng = np.random.default_rng(seed)
    rows = []
    for ds, cams in (('deepdrid', ('none',)), ('brset', ('Canon CR', 'NIKON NF5050')), ('mbrset', ('hand',))):
        for ci, cam in enumerate(cams):
            for p in range(n_per):
                for im in range(2):
                    g = float(rng.integers(0, 5)) if rng.random() < 0.5 else 0.0
                    rows.append(dict(dataset=ds, patient_id='%s-%s-%d' % (ds, cam[:2], p), camera=cam, icdr_grade=g,
                                     train_excluded=False, logit_k2=float(rng.normal(1.5 if g >= 2 else -1, 1)),
                                     run_id='r0', oof=False, fold=-1, split_role='external'))
    # two patients with images on both cameras
    for i, (c1, c2) in enumerate((('Canon CR', 'NIKON NF5050'), ('NIKON NF5050', 'Canon CR'))):
        for cam in (c1, c1, c2):
            rows.append(dict(dataset='brset', patient_id='both%d' % i, camera=cam, icdr_grade=3.0 if cam == 'Canon CR' else 0.0,
                             train_excluded=False, logit_k2=0.3, run_id='r0', oof=False, fold=-1, split_role='external'))
    return pd.DataFrame(rows)


class TestAssignment(unittest.TestCase):
    def test_image_rows_match_assign_strata(self):
        d = _image_frame()
        pt, nb = S.assign_strata(d)
        img = E.image_rows_by_stratum(d)
        for s in E.STRATA:
            sc, rf, mg = ET.patient_arrays_from_images(img, s)
            g = pt[pt['stratum'] == s]
            self.assertEqual(len(sc), len(g))
            self.assertEqual(int(rf.sum()), int(g['referable'].sum()))
            self.assertAlmostEqual(float(np.sort(sc).sum()), float(np.sort(g['score_max'].to_numpy()).sum()))
        self.assertEqual(nb, 2)

    def test_aggregators(self):
        d = _image_frame()
        tabs, nb = E.patient_tables(d, None, one_image_entropy=[20261125, 0, 77])
        self.assertEqual(set(tabs), {'max', 'mean', 'one_image'})
        for s in E.STRATA:
            a, b, c = tabs['max'][s], tabs['mean'][s], tabs['one_image'][s]
            self.assertEqual(len(a[0]), len(c[0]))
            self.assertEqual(int(a[1].sum()), int(c[1].sum()))      # labels stay patient-level
        tabs2, _ = E.patient_tables(d, None, one_image_entropy=[20261125, 0, 77])
        self.assertTrue(np.array_equal(tabs['one_image']['mBRSET'][0], tabs2['one_image']['mBRSET'][0]))


class TestFreezeAndEntry(unittest.TestCase):
    def _fixture(self, td):
        root = td
        for rel in S.REQUIRED_FILES:
            os.makedirs(os.path.dirname(os.path.join(root, rel)), exist_ok=True)
        pre = os.path.join(root, 'research', 'prereg')
        for rel in ('analysis/p3/engine.py', 'analysis/p3/engine_boot.py', 'analysis/p3/tests/test_engine.py'):
            os.makedirs(os.path.dirname(os.path.join(root, rel)), exist_ok=True)
            open(os.path.join(root, rel), 'w').write('dummy ' + rel)
        for rel in S.REQUIRED_FILES:
            if not rel.endswith(('CELLS_DECLARED.csv', 'T0_VALUES.csv')):
                open(os.path.join(root, rel), 'w').write('content of ' + rel)
        with open(os.path.join(pre, 'CELLS_DECLARED.csv'), 'w', newline='') as f:
            f.write('cell_id,design,backbone,seed,fold,source_run_dir,status_at_freeze\n'
                    'D2-a-s0,pooled_public,a,0,,..\\shared\\scorebank\\runs\\r_other,present\n'
                    'D2-a-s1,pooled_public,a,1,,..\\shared\\scorebank\\runs\\r0,present\n')
        row = dict(cell_id='D2-a-s1', design='pooled_public', backbone='a', seed='1', fold='', run_id='r0', t0='0.25',
                   unit='image', n_referable_source_units=100, n_source_units=500, n_select_rows_before_filters=520,
                   select_rows_sha256='aa', scores_file_sha256='bb')
        row['row_sha256'] = T.row_hash(row)
        t0f = os.path.join(pre, 'T0_VALUES.csv')
        T.write_rows(t0f, [row])
        man = os.path.join(pre, 'FREEZE_MANIFEST.md')
        return root, man, t0f, row

    def _write_man(self, root, man, row, skip=None, t0row=True, bad=None, extra_file=False, scrow=True, extra_lines=()):
        rels = list(dict.fromkeys(list(S.REQUIRED_FILES) + E.engine_files(root)))
        with open(man, 'w') as fh:
            for rel in rels:
                if rel == skip:
                    continue
                h = hashlib.sha256(open(os.path.join(root, rel), 'rb').read()).hexdigest()
                if rel == bad:
                    h = '0' * 64
                fh.write('FILE %s %s\n' % (rel, h))
            if t0row:
                fh.write('T0ROW %s %s\n' % (row['cell_id'], row['row_sha256']))
            if scrow:
                fh.write('STRATACOUNTS %s %s\n' % (row['cell_id'], 'c' * 64))
            for ln in extra_lines:
                fh.write(ln + '\n')

    def test_refusals_and_pass(self):
        with tempfile.TemporaryDirectory() as td:
            root, man, t0f, row = self._fixture(td)
            self._write_man(root, man, row)
            t0, r = E.check_freeze_engine(man, root, 'D2-a-s1', [t0f])
            self.assertEqual(t0, 0.25)
            self._write_man(root, man, row, skip='analysis/p3/engine_boot.py')       # engine file without a FILE row
            with self.assertRaises(PermissionError):
                E.check_freeze_engine(man, root, 'D2-a-s1', [t0f])
            self._write_man(root, man, row, skip='analysis/p3/tests/test_engine.py')
            with self.assertRaises(PermissionError):
                E.check_freeze_engine(man, root, 'D2-a-s1', [t0f])
            self._write_man(root, man, row, bad='analysis/p3/engine.py')               # wrong hash
            with self.assertRaises(PermissionError):
                E.check_freeze_engine(man, root, 'D2-a-s1', [t0f])
            self._write_man(root, man, row)
            open(os.path.join(root, 'analysis', 'p3', 'engine_new.py'), 'w').write('x')   # extra engine file on disk, no row
            with self.assertRaises(PermissionError):
                E.check_freeze_engine(man, root, 'D2-a-s1', [t0f])
            os.remove(os.path.join(root, 'analysis', 'p3', 'engine_new.py'))
            self._write_man(root, man, row, t0row=False)                               # missing T0ROW
            with self.assertRaises(PermissionError):
                E.check_freeze_engine(man, root, 'D2-a-s1', [t0f])
            self._write_man(root, man, row)
            with open(t0f) as fh:
                txt = fh.read()
            with open(t0f, 'w') as fh:
                fh.write(txt.replace('0.25', '0.30'))                                  # tampered t0 row (also changes file hash)
            with self.assertRaises(PermissionError):
                E.check_freeze_engine(man, root, 'D2-a-s1', [t0f])

    def test_run_cell_refuses_before_work_and_runs_when_frozen(self):
        d = _image_frame(n_per=120)
        d['run_id'] = 'r0'
        calls = []
        loader = lambda rid, design, fold: (calls.append(rid) or d)
        with tempfile.TemporaryDirectory() as td:
            root, man, t0f, row = self._fixture(td)
            self._write_man(root, man, row, bad='analysis/p3/engine.py')
            outd = os.path.join(td, 'runs_out')
            with self.assertRaises(PermissionError):
                E.run_cell(root, 'D2-a-s1', loader, out_root=outd)
            self.assertEqual(calls, [])                      # refused before any data access
            self.assertFalse(os.path.exists(outd))
            self._write_man(root, man, row)
            out = E.run_cell(root, 'D2-a-s1', loader, out_root=outd, with_one_image=True)
            self.assertEqual(calls, ['r0'])
            run = json.load(open(os.path.join(out, 'run.json')))
            self.assertEqual(run['t0'], 0.25)
            self.assertEqual(run['cell_index'], 1)
            self.assertIn('analysis/p3/engine.py', run['engine_files'])
            self.assertEqual(run['both_camera_brset_patients'], 'fewer than 11')
            files = sorted(os.listdir(out))
            self.assertIn('engine_DeepDRiD.csv', files)
            text = open(os.path.join(out, 'engine_mBRSET.csv')).read()
            self.assertIn('P2_exact', text)
            self.assertIn('one_image', text)
            with self.assertRaises(FileExistsError):          # never overwrites a run directory
                E.run_cell(root, 'D2-a-s1', loader, out_root=outd)

    def test_undeclared_cell(self):
        with tempfile.TemporaryDirectory() as td:
            root, man, t0f, row = self._fixture(td)
            self._write_man(root, man, row)
            with self.assertRaises(PermissionError):
                E.check_freeze_engine(man, root, 'D2-zz', [t0f])


class TestKFlags(unittest.TestCase):
    def test_not_evaluable_and_k1(self):
        sc, ref = synth(3000, 300, 8)
        st = E.Stratum(sc, ref)
        t0 = t0_at(sc, ref, 3)
        rows, info = E.run_n(st, t0, 30, E.Seeder(0, 0))          # n = 30: k >= 29 almost never; top-up to 100,000
        self.assertEqual(info['M_prob'], E.MAX_M)
        r2 = [r for r in rows if r['rule'] == 'P2_exact'][0]
        self.assertFalse(r2['k1_evaluable'])
        self.assertEqual(r2['k1_pass'], '')
        rows2, info2 = E.run_n(st, t0, 400, E.Seeder(0, 0))
        r22 = [r for r in rows2 if r['rule'] == 'P2_exact'][0]
        self.assertTrue(r22['k1_evaluable'])
        self.assertIn(r22['k1_pass'], (True, False))
        self.assertLessEqual(r22['k1_ub95'], 0.055)

    def test_cp_helpers(self):
        lo, hi = E.cp_interval(9, 10)
        self.assertAlmostEqual(lo, 0.5549, places=3)
        self.assertAlmostEqual(E.cp_lower(10, 10), 0.05 ** 0.1, places=9)
        self.assertEqual(E.cp_upper(10, 10), 1.0)


class TestBoot(unittest.TestCase):
    def test_bootstrap_reproducible_and_shaped(self):
        sc, ref = synth(1200, 300, 4)
        t0 = t0_at(sc, ref, 3)
        a1, d1 = EB.bootstrap_stratum(sc, ref, t0, [100, 200], 1, 2, 12, 100)
        a2, d2 = EB.bootstrap_stratum(sc, ref, t0, [100, 200], 1, 2, 12, 100)
        for n in a1:
            for s in EB.STATS:
                self.assertTrue(np.array_equal(a1[n][s], a2[n][s], equal_nan=True))
        self.assertEqual(d1, d2)
        self.assertGreater(d1, 0.2)                                   # a with-replacement resample duplicates about 37% of patients
        ints = EB.intervals(a1)
        lo, hi, nv = ints[200]['delta_p1']
        self.assertLessEqual(lo, hi)
        self.assertEqual(nv, 12)
        for n in a1:   # identity inside every resample
            r = a1[n]
            ok = ~np.isnan(r['delta_p1'])
            self.assertTrue(np.allclose(r['delta_p1'][ok], -r['offset_p1'][ok] + r['disc_p1'][ok] + r['info_p1'][ok], atol=1e-8))
            self.assertTrue((r['delta_p1'][ok] >= -1e-9).all())

    def test_settings_k3_h3(self):
        self.assertEqual(EB.settings(True), (2000, 1000))
        self.assertEqual(EB.settings(False), (1000, 200))
        self.assertTrue(np.isnan(EB.k3_ratio(3.0, 4.9)))               # Delta_P1 < 5: not computed
        self.assertAlmostEqual(EB.k3_ratio(3.0, 6.0), 0.5)
        self.assertTrue(EB.k3_fires(0.6, 0.7))
        self.assertFalse(EB.k3_fires(0.6, 0.5))                         # needs strictly more than 0.5 in BOTH cameras
        self.assertFalse(EB.k3_fires(0.9, float('nan')))
        self.assertTrue(EB.h3_flag((10.5, 30.0)))
        self.assertFalse(EB.h3_flag((10.0, 30.0)))
        self.assertFalse(EB.h3_flag((float('nan'), 1.0)))

    def test_boot_csv_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, 'b.csv')
            EB.write_boot_csv(p, {100: {'p_cert': (0.1, 0.2, 5)}})
            with self.assertRaises(FileExistsError):
                EB.write_boot_csv(p, {100: {'p_cert': (0.1, 0.2, 5)}})


class TestTables(unittest.TestCase):
    def test_youden_and_default(self):
        rng = np.random.default_rng(1)
        sc, ref = synth(400, 100, 3, ties=True)
        t = ET.youden_threshold(sc, ref)
        sr, sn = sc[ref], sc[~ref]
        js = {c: np.mean(sr >= c) + np.mean(sn < c) - 1 for c in np.unique(sc)}
        self.assertAlmostEqual(js[t], max(js.values()))
        self.assertEqual(t, max(c for c, j in js.items() if abs(j - max(js.values())) < 1e-12))
        self.assertEqual(ET.DEFAULT05_LOGIT, 0.0)

    def test_source_rows_allowlist(self):
        base = dict(dataset='ddr', split_role='select', run_id='r0', fold=-1, oof=False, image_id='i', train_excluded=False,
                    icdr_grade=3.0, gradable=True, has_label=True, logit_k2=0.4, patient_id=None)
        good = pd.DataFrame([dict(base, image_id='a'), dict(base, image_id='b', icdr_grade=0.0, logit_k2=-1.0)])
        sc, rf, unit = ET.source_rows('x', 'pooled_public', 'r0', reader=lambda p, c, f: good)
        self.assertEqual(unit, 'image')
        self.assertEqual(len(sc), 2)
        bad = pd.concat([good, pd.DataFrame([dict(base, dataset='deepdrid', image_id='c')])])
        with self.assertRaises(PermissionError):
            ET.source_rows('x', 'pooled_public', 'r0', reader=lambda p, c, f: bad)
        with self.assertRaises(PermissionError):
            ET.source_rows('x', 'pooled_public', 'r0', allow=('deepdrid',), reader=lambda p, c, f: good)
        d4 = pd.DataFrame([dict(base, dataset='brset', oof=True, fold=1, patient_id='p')])
        with self.assertRaises(PermissionError):
            ET.source_rows('x', 'brset_src_cv', 'r0', fold=1, reader=lambda p, c, f: d4)

    def test_planning_matches_risk_exact(self):
        for pi, s in ((0.10, 0.95), (0.20, 0.97)):
            for n in (300, 400):
                K, N = 1000, int(round(1000 / pi))
                ex = R.risks(N, K, int(round(K * (1 - s))), n, finite=False)['CR']
                self.assertAlmostEqual(ET.p_keep_binom(n, K / N, s), ex, places=9)
        n, dip = ET.n_for_keep(0.2, 0.97)
        self.assertGreaterEqual(ET.p_keep_binom(n, 0.2, 0.97), 0.8)
        self.assertLess(ET.p_keep_binom(n - 1, 0.2, 0.97), 0.8)
        rows = ET.planning_table((0.1, 0.2))
        self.assertEqual(rows[0]['n_pcert95'], R.nstar(0.1))
        self.assertLessEqual(rows[0]['n_pcert50'], rows[0]['n_pcert95'])
        chk = ET.check_planning_against_replicates(300, 0.2, 0.97, ET.p_keep_binom(300, 0.2, 0.97), 10000)
        self.assertTrue(chk['within_3se'])

    def test_audit_pieces(self):
        a = ET._allocate(100, [300, 300, 300])
        self.assertEqual(a.sum(), 100)
        self.assertTrue((a >= 1).all())
        a = ET._allocate(300, [10, 20, 500])
        self.assertTrue((a <= np.array([10, 20, 500])).all() and a.sum() == 300)
        sc, ref = synth(2500, 300, 12)
        t0 = t0_at(sc, ref, 3)
        rows = ET.c3d_audit(sc, ref, t0, 0, 0, B_list=(50, 300), reps=40)
        self.assertTrue(len(rows) >= 2)
        for r in rows:
            self.assertTrue(0 <= r['p_cert'] <= 1 and r['labels_phase1'] >= 0)
        rng = np.random.default_rng(0)
        o = ET.audit_once(sc, ref, rng.permutation(len(sc)), t0, 300, rng)
        self.assertIn('certified', o)
        self.assertEqual(o['labels_audit'], 300)

    def test_icc_and_c3e(self):
        rng = np.random.default_rng(3)
        g = np.repeat(np.arange(200), 3)
        base = np.repeat(rng.normal(0, 1, 200), 3)
        rho = ET.icc_oneway(base + rng.normal(0, 0.5, 600), g)
        self.assertGreater(rho, 0.7)
        self.assertLess(abs(ET.icc_oneway(rng.normal(0, 1, 600), g)), 0.15)
        pid = np.repeat(np.arange(1500), 2)
        pref = rng.random(1500) < 0.25
        ref_img = np.repeat(pref, 2) & (rng.random(3000) < 0.9)
        sc_img = np.where(ref_img, rng.normal(1.5, 1, 3000), rng.normal(-1, 1, 3000))
        out = ET.c3e_replication(sc_img, ref_img, pid, [100, 200], 0.0, 0, 1, M=1000)
        self.assertGreater(out['images_per_referable_patient'], 1.0)
        self.assertEqual({r['arm'] for r in out['rows']}, {'patient', 'image'})
        self.assertTrue(out['design_effect'] == out['design_effect'])

    def test_fn_audit_and_table1(self):
        rng = np.random.default_rng(2)
        n = 400
        mg = rng.integers(0, 5, n).astype(float)
        ref = mg >= 2
        sc = np.where(ref, rng.normal(1, 1, n), rng.normal(-1, 1, n))
        rows = ET.fn_audit(sc, ref, mg, {'t0': 0.5, 'tR': -0.5})
        allr = [r for r in rows if r['grade'] == 'all' and r['threshold'] == 't0'][0]
        self.assertEqual(allr['n_missed'], int(np.sum(ref & (sc < 0.5))))
        self.assertLessEqual(allr['lo95'], allr['miss_share'])
        cr = S.counts(pd.DataFrame(dict(stratum='mBRSET', dataset='mbrset', patient_id=np.arange(n), referable=ref,
                                        score_max=sc, score_mean=sc, n_images=1)))
        t1 = ET.table1(cr, {'mBRSET': (sc, ref)}, 0.5, 0)
        self.assertEqual(t1[0]['K_referable'], int(ref.sum()))
        self.assertLessEqual(t1[0]['S_t0_lo95'], t1[0]['S_t0'])
        self.assertLessEqual(t1[0]['S_t0_lower1'], t1[0]['S_t0'])


class TestFixes(unittest.TestCase):
    """Tests of the section (D) list of REDTEAM_ENGINE_RTs7.md (synthetic only)."""
    @staticmethod
    def _stratum(N=3000, K=600, seed=8, off=3, ties=False):
        sc, ref = synth(N, K, seed, ties)
        return E.Stratum(sc, ref), t0_at(sc, ref, off)

    def _rows(self, st, t0, n, Mp=10000, Md=20000, ex=True):
        rep = E.draw_reps(st, n, Md, E.Seeder(0, 0), 0)
        ex_fin = R.risks(st.N, st.K, st.J(t0), n, True) if ex else None
        ex_bin = R.risks(st.N, st.K, st.J(t0), n, False) if ex else None
        return rep, {r['rule']: r for r in E.rep_rows(st, t0, rep, n, Mp, Md, None, ex_fin, ex_bin)}, ex_fin, ex_bin

    def test_rt7_01_k1_columns_only_on_exact_rules(self):
        st, t0 = self._stratum()
        rep, rows, _, _ = self._rows(st, t0, 300)
        for rule in ('P2_rand', 'P1_rand', 'wilson'):
            for col in ('k1_pass', 'k1_evaluable', 'k1_ub95'):
                self.assertNotIn(col, rows[rule], (rule, col))
        for rule in E.K1_RULES:
            self.assertIn('k1_evaluable', rows[rule])
        with tempfile.TemporaryDirectory() as td:
            allrows = [dict(r, cell_id='c', stratum='s', aggregator='max', family='primary', n=300, n_used=300)
                       for r in rows.values()]
            p = os.path.join(td, 'e.csv')
            E.write_rows(p, allrows)
            back = {r['rule']: r for r in csv.DictReader(open(p, newline=''))}
        for rule in ('P2_rand', 'P1_rand', 'wilson'):
            self.assertEqual(back[rule]['k1_pass'], '')

    def test_rt7_02_k3_ratio_per_resample_and_interval(self):
        sc, ref = synth(1200, 300, 4)
        st = E.Stratum(sc, ref)
        t0 = float(np.sort(sc[ref])[150])            # aggressive t0: P1 lowers it, Delta_P1 is large
        r = EB.resample_stats(st, t0, 200, E.Seeder(1, 2), 0, 400)
        self.assertGreaterEqual(r['delta_p1'], EB.K3_FLOOR)
        self.assertAlmostEqual(r['k3_ratio_p1'], r['disc_p1'] / r['delta_p1'], places=12)
        r2 = EB.resample_stats(st, float(st.sref[0]), 200, E.Seeder(1, 2), 0, 400)       # safest t0: Delta_P1 = 0 < 5
        self.assertLess(r2['delta_p1'], EB.K3_FLOOR)
        self.assertTrue(np.isnan(r2['k3_ratio_p1']))
        self.assertIn('k3_ratio_p1', EB.STATS)
        arr, _ = EB.bootstrap_stratum(sc, ref, t0, [200], 1, 2, 8, 100)
        lo, hi, nv = EB.percentile_interval(arr[200]['k3_ratio_p1'])
        self.assertTrue(lo <= hi and nv > 0)
        lo2, hi2, nv2 = EB.percentile_interval([np.nan, 0.2, 0.4, np.nan, 0.6])          # NaN draws are dropped
        self.assertEqual(nv2, 3)
        self.assertTrue(0.2 <= lo2 <= hi2 <= 0.6)

    def test_rt7_03_duplicate_manifest_rows_and_extra_analysis_file(self):
        fx = TestFreezeAndEntry('test_undeclared_cell')
        with tempfile.TemporaryDirectory() as td:
            root, man, t0f, row = fx._fixture(td)
            fx._write_man(root, man, row)
            self.assertEqual(E.check_freeze_engine(man, root, 'D2-a-s1', [t0f])[0], 0.25)
            fx._write_man(root, man, row, extra_lines=['FILE analysis/p3/engine.py ' + 'd' * 64])
            with self.assertRaises(PermissionError):
                E.check_freeze_engine(man, root, 'D2-a-s1', [t0f])
            h = hashlib.sha256(open(os.path.join(root, 'analysis', 'p3', 'engine.py'), 'rb').read()).hexdigest()
            fx._write_man(root, man, row, extra_lines=['FILE analysis/p3/engine.py ' + h])      # same digest twice is fine
            E.check_freeze_engine(man, root, 'D2-a-s1', [t0f])
            for kind in ('T0ROW', 'STRATACOUNTS'):
                fx._write_man(root, man, row, extra_lines=['%s D2-a-s1 %s' % (kind, 'e' * 64)])
                with self.assertRaises(PermissionError):
                    E.check_freeze_engine(man, root, 'D2-a-s1', [t0f])
            fx._write_man(root, man, row)
            open(os.path.join(root, 'analysis', 'p3', 'run_c3d.py'), 'w').write('x')           # any analysis/p3/*.py needs a row
            with self.assertRaises(PermissionError):
                E.check_freeze_engine(man, root, 'D2-a-s1', [t0f])

    def test_rt7_04_run_json_pins_inputs_and_stratacounts_required(self):
        d = _image_frame(n_per=120)
        d['run_id'] = 'r0'
        fx = TestFreezeAndEntry('test_undeclared_cell')
        calls = []
        loader = lambda rid, design, fold: (calls.append(rid) or d)
        with tempfile.TemporaryDirectory() as td:
            root, man, t0f, row = fx._fixture(td)
            outd = os.path.join(td, 'out')
            fx._write_man(root, man, row, scrow=False)
            with self.assertRaises(PermissionError):
                E.run_cell(root, 'D2-a-s1', loader, out_root=outd)
            self.assertEqual(calls, [])
            self.assertFalse(os.path.exists(outd))
            fx._write_man(root, man, row)
            scf = os.path.join(td, 'sc.csv')
            open(scf, 'w').write('x')                                       # digest differs from the c*64 row
            with self.assertRaises(PermissionError):
                E.run_cell(root, 'D2-a-s1', loader, out_root=outd, stratacounts_path=scf)
            self.assertEqual(calls, [])
            sf, rf, jf = (os.path.join(td, n) for n in ('scores.bin', 'restricted.bin', 'fixed.json'))
            for p in (sf, rf):
                open(p, 'wb').write(os.urandom(64))
            IO.write_fixed_json(jf, 'D2-a-s1', dict(youden=0.1, default05=0.0), E.STRATA)
            out = E.run_cell(root, 'D2-a-s1', loader, out_root=outd, scores_path=sf, restricted_path=rf, fixed_json_path=jf)
            run = json.load(open(os.path.join(out, 'run.json')))
            self.assertEqual(run['stratacounts_sha256'], 'c' * 64)
            self.assertEqual(run['scores_file_sha256'], S.sha_file(sf))
            self.assertEqual(run['restricted_file_sha256'], S.sha_file(rf))
            self.assertEqual(run['fixed_json_sha256'], S.sha_file(jf))
            self.assertEqual(run['target_rows_sha256'], E.used_rows_sha256(d))
            d2 = d.copy()
            i = d2.index[(d2['dataset'] == 'mbrset')][0]
            d2.loc[i, 'logit_k2'] = d2.loc[i, 'logit_k2'] + 0.001
            self.assertNotEqual(E.used_rows_sha256(d2), E.used_rows_sha256(d))
            self.assertIn('youden', open(os.path.join(out, 'engine_mBRSET.csv')).read())

    def test_rt7_05_unconditional_benefit_is_the_hand_mixture(self):
        st, t0 = self._stratum(3000, 600)
        rep, rows, _, _ = self._rows(st, t0, 150, ex=False)
        cd = rep.cert[:20000]
        f = float(cd.mean())
        self.assertTrue(0.05 < f < 0.95)
        S0, F0, pi = float(st.S(t0)), float(st.F(t0)), st.K / st.N
        for rule, tfun in (('P1_exact', lambda tc: np.minimum(t0, tc)), ('P2_exact', lambda tc: tc)):
            r = rows[rule]
            tc = rep.tc[:20000][cd]
            Sc, Fc = float(st.S(tfun(tc)).mean()), float(st.F(tfun(tc)).mean())
            Su, Fu = f * Sc + (1 - f) * S0, f * Fc + (1 - f) * F0
            self.assertAlmostEqual(r['S_uncond'], Su, places=12)
            self.assertAlmostEqual(r['F_uncond'], Fu, places=12)
            self.assertAlmostEqual(r['missed_cohort_uncond'], 1000 * pi * (1 - Su), places=9)
            self.assertAlmostEqual(r['extra_cohort_uncond'], 1000 * (pi * (Su - S0) + (1 - pi) * (Fu - F0)), places=9)
            self.assertAlmostEqual(r['specificity_uncond'], 1 - Fu, places=12)
            self.assertAlmostEqual(r['missed_cohort_cond'], 1000 * pi * (1 - Sc), places=9)       # conditional kept
            self.assertAlmostEqual(r['ref_pi010_cond'], 1000 * (0.10 * Sc + 0.90 * Fc), places=9)
            self.assertNotAlmostEqual(r['missed_cohort_cond'], r['missed_cohort_uncond'], places=3)
        for rule in ('t0', 'oracle'):                               # fixed rules: both bases coincide
            self.assertEqual(rows[rule]['missed_cohort_cond'], rows[rule]['missed_cohort_uncond'])
        self.assertFalse(any(c in E.COLUMNS for c in ('missed_cohort', 'specificity')))

    def test_rt7_06_no_3se_flag_when_replicate_and_exact_agree_at_pcert_one(self):
        st, t0 = self._stratum(3000, 600)
        rep, rows, ex_fin, ex_bin = self._rows(st, t0, 400, Mp=10000, Md=10000)
        self.assertEqual(rows['P2_exact']['p_cert'], 1.0)
        self.assertFalse(rows['P2_exact']['flag_pcert_3se'])
        fake = dict(ex_fin, p_cert=0.99993)              # replicate 1.0 against exact 0.99993: within 3 exact SE
        r2 = {r['rule']: r for r in E.rep_rows(st, t0, rep, 400, 10000, 10000, None, fake, ex_bin)}['P2_exact']
        self.assertFalse(r2['flag_pcert_3se'])
        fake2 = dict(ex_fin, p_cert=0.9)                 # a real departure still flags
        r3 = {r['rule']: r for r in E.rep_rows(st, t0, rep, 400, 10000, 10000, None, fake2, ex_bin)}['P2_exact']
        self.assertTrue(r3['flag_pcert_3se'])

    def test_rt7_09_n_cap_counted_once_with_nominal_values(self):
        m, ns, below = E.n_grid_nominal(300, 60)                     # half = 150
        self.assertTrue(max(m) <= 150 and 150 in m)
        self.assertTrue({150, 200, 300, 400, 500, 750, 1000} <= set(m[150]))
        if ns > 150:
            self.assertTrue(below and ns in m[150])
        self.assertEqual(sorted(m), E.n_grid(300, 60)[0])
        sc, ref = synth(300, 60, 3)
        rows, pop = E.run_stratum('mBRSET', sc, ref, t0_at(sc, ref, 3), 3, 0, 'C1', n_list=[150])
        self.assertTrue(rows and {r['n_used'] for r in rows} == {150})
        self.assertTrue({'200', '1000'} <= set(rows[0]['nominal_n'].split(';')))
        for N, K in ((2000, 300), (300, 60), (90, 25)):               # every nominal value lands in exactly one row
            mm, ns2, _ = E.n_grid_nominal(N, K)
            allnom = [v for vs in mm.values() for v in vs]
            self.assertEqual(sorted(allnom), sorted(set(list(E.GRID) + [ns2])))

    def test_rt7_10_and_13_given_certificate_and_basis_columns(self):
        st, t0 = self._stratum(3000, 600)
        rep, rows, ex_fin, _ = self._rows(st, t0, 150, Mp=10000, Md=20000)
        r = rows['P2_exact']
        self.assertAlmostEqual(r['p_lower_given_cert'], r['p_lower'] * 10000 / r['n_cert'], places=12)
        self.assertEqual(r['PR_exact_given_cert'], ex_fin['PR_given_cert'])
        self.assertEqual(r['p_cert_delta'], float(rep.cert[:20000].mean()))
        self.assertEqual(r['p_cert'], float(rep.cert[:10000].mean()))
        self.assertAlmostEqual(r['delta_uncond'], r['delta'] * r['p_cert_delta'], places=12)

    def test_rt7_12_tie_share_over_all_certificates(self):
        st, t0 = self._stratum(2000, 300, off=3, ties=True)
        rep, rows, _, _ = self._rows(st, t0, 300, Mp=10000, Md=10000)
        tcc = rep.tc[:10000][rep.cert[:10000]]
        hand = float(np.mean([st.ties_ref_at(x) > 1 for x in tcc]))
        self.assertGreater(len(tcc), 2000)
        self.assertAlmostEqual(rows['P2_exact']['tie_tc_share'], hand, places=12)
        self.assertEqual(rows['P2_exact']['V_without_ties'], 'not_produced')

    def test_rt7_15_table1_metadata_sources_and_small_cells(self):
        n = 100
        ref = np.arange(n) < 8
        sc = np.where(ref, 1.0, -1.0) + np.arange(n) * 1e-3
        cr = S.counts(pd.DataFrame(dict(stratum='mBRSET', dataset='mbrset', patient_id=np.arange(n), referable=ref,
                                        score_max=sc, score_mean=sc, n_images=1)))
        raw = ET.table1(cr, {'mBRSET': (sc, ref)}, 0.5, 0, metadata={'mBRSET': dict(camera='hand', country='Brazil')})[0]
        self.assertEqual(raw['K_referable'], 8)                                       # raw run output stays exact
        t = DS.table1_shared(raw, DS.Facts(n, 8, 0, 80.0))
        self.assertEqual(t['disclosure'], DS.LABEL)                                   # D-S07-16: identifiers and the label only
        self.assertEqual(sorted(t), sorted(DS.IDS['table1'][:1] + ['camera', 'country', 'grading_scheme', 'leakage_screen', 'disclosure']))
        self.assertEqual(t['camera'], 'hand')
        self.assertEqual(t['grading_scheme'], 'not supplied')
        self.assertTrue(any('DATA_AUDIT' in v for v in ET.TABLE1_SOURCES.values()))
        shown = DS.table1_shared(dict(raw, K_referable=50, ref_ties_at_t0=3), DS.Facts(n, 50, 20, 80.0))                      # a not withheld stratum still shows its counts
        for k in ('N_patients', 'K_referable', 'ref_ties_at_t0'):
            v = shown[k]
            self.assertTrue(v in ('<11', 'suppressed') or v == 0 or v >= 11)

    def test_rt7_16_no_reduced_grid_flag_and_library_entry_points_marked(self):
        txt = open(os.path.join(os.path.dirname(HERE), 'engine_boot.py')).read()
        self.assertNotIn('n-only-nstar', txt)
        self.assertIn('TEST-ONLY', E.run_cell_core.__doc__)
        self.assertIn('TEST-ONLY', EB.bootstrap_stratum.__doc__)

    def test_rt7_11_driver_streams_differ_from_engine(self):
        a, b = E.Seeder(0, 1), E.Seeder(0, 1, driver=ET.C3E_DRIVER)
        self.assertNotEqual(a.entropy, b.entropy)
        self.assertFalse(np.array_equal(a.rng(100, 0, 0).random(5), b.rng(100, 0, 0).random(5)))
        self.assertEqual((ET.C3D_DRIVER, ET.C3E_DRIVER, ET.BAR11_DRIVER), (1, 2, 3))


CELL_D2 = 'D2-a-s1,pooled_public,a,1,,..\\shared\\scorebank\\runs\\r0,present'


def _cells_root(td, cells, t0rows):
    """Fixture root with its own CELLS_DECLARED and T0 rows; returns (fixture helper, root, manifest, t0 rows)."""
    os.makedirs(td, exist_ok=True)
    fx = TestFreezeAndEntry('test_undeclared_cell')
    root, man, t0f, row = fx._fixture(td)
    pre = os.path.join(root, 'research', 'prereg')
    with open(os.path.join(pre, 'CELLS_DECLARED.csv'), 'w', newline='') as f:
        f.write('cell_id,design,backbone,seed,fold,source_run_dir,status_at_freeze\n' + '\n'.join(cells) + '\n')
    rows = []
    for cid, design, fold, t0 in t0rows:
        r = dict(row, cell_id=cid, design=design, fold=fold, t0=str(t0))
        r['row_sha256'] = T.row_hash(r)
        rows.append(r)
    os.remove(t0f)
    T.write_rows(t0f, rows)
    return fx, root, man, rows


class TestLoadersAndDrivers(unittest.TestCase):
    """RT7 item 5: loaders and drivers that run on real cells, on synthetic frames and a tiny synthetic parquet."""
    def test_parquet_round_trip_equals_in_memory_run(self):
        d = _image_frame(n_per=120)
        d['run_id'] = 'r0'
        other = d.copy()
        other['run_id'] = 'r9'
        other['logit_k2'] = other['logit_k2'] + 5.0
        with tempfile.TemporaryDirectory() as td:
            fx, root, man, rows = _cells_root(td, [CELL_D2], [('D2-a-s1', 'pooled_public', '', 0.25)])
            fx._write_man(root, man, rows[0])
            full = pd.concat([d, other])
            pa, pr = os.path.join(td, 'scores.parquet'), os.path.join(td, 'restricted.parquet')
            full[full['dataset'] != 'mbrset'].to_parquet(pa)
            full[full['dataset'] == 'mbrset'].to_parquet(pr)
            got = IO.load_rows(pa, pr, 'r0')
            self.assertEqual(set(got['run_id']), {'r0'})
            self.assertEqual(len(got), len(d))
            o1 = E.run_cell(root, 'D2-a-s1', lambda rid, ds, f: IO.load_rows(pa, pr, rid), out_root=os.path.join(td, 'o1'),
                            scores_path=pa, restricted_path=pr)
            o2 = E.run_cell(root, 'D2-a-s1', lambda rid, ds, f: d, out_root=os.path.join(td, 'o2'))
            for s in E.STRATA:
                self.assertEqual(open(os.path.join(o1, 'engine_%s.csv' % s), 'rb').read(),
                                 open(os.path.join(o2, 'engine_%s.csv' % s), 'rb').read())
            self.assertEqual(json.load(open(os.path.join(o1, 'run.json')))['target_rows_sha256'],
                             json.load(open(os.path.join(o2, 'run.json')))['target_rows_sha256'])

    def test_fixed_threshold_json_round_trip_reaches_the_rule_rows(self):
        base = dict(dataset='ddr', split_role='select', run_id='r0', fold=-1, oof=False, train_excluded=False, gradable=True,
                    has_label=True, patient_id=None)
        rng = np.random.default_rng(5)
        g = rng.integers(0, 5, 200).astype(float)
        sel = pd.DataFrame([dict(base, image_id='i%d' % i, icdr_grade=g[i], logit_k2=float(rng.normal(1.5 if g[i] >= 2 else -1, 1)))
                            for i in range(200)])
        thr = ET.source_fixed_thresholds('x', 'pooled_public', 'r0', reader=lambda p, c, f: sel)
        self.assertEqual(thr['default05'], 0.0)
        with tempfile.TemporaryDirectory() as td:
            jf = os.path.join(td, 'f.json')
            IO.write_fixed_json(jf, 'D2-a-s1', thr, E.STRATA)
            with self.assertRaises(FileExistsError):
                IO.write_fixed_json(jf, 'D2-a-s1', thr, E.STRATA)
            fx = IO.read_fixed_json(jf)
            self.assertEqual(set(fx), set(E.STRATA))
            self.assertEqual(fx['mBRSET']['youden'], thr['youden'])
            sc, ref = synth(500, 120, 2)
            st = E.Stratum(sc, ref)
            t0 = t0_at(sc, ref, 3)
            rep = E.draw_reps(st, 100, 2000, E.Seeder(0, 0), 0)
            _, fixed = E.thresholds_for_rules(st, t0, rep, fx['mBRSET'])
            self.assertEqual((fixed['youden'], fixed['default05']), (thr['youden'], 0.0))
            rows = {r['rule']: r for r in E.rep_rows(st, t0, rep, 100, 2000, 2000, fx['mBRSET'], None, None)}
            self.assertAlmostEqual(rows['youden']['S_cert'], float(st.S(thr['youden'])))
            self.assertAlmostEqual(rows['default05']['S_cert'], float(st.S(0.0)))
            # the cell-level writer runs the freeze check first
            fx2, root, man, rr = _cells_root(os.path.join(td, 'r'), [CELL_D2], [('D2-a-s1', 'pooled_public', '', 0.25)])
            fx2._write_man(root, man, rr[0], scrow=False)
            with self.assertRaises(PermissionError):
                ED.write_cell_fixed_thresholds(root, 'D2-a-s1', 'x', os.path.join(td, 'g.json'), reader=lambda p, c, f: sel)
            fx2._write_man(root, man, rr[0])
            t2 = ED.write_cell_fixed_thresholds(root, 'D2-a-s1', 'x', os.path.join(td, 'g.json'), reader=lambda p, c, f: sel)
            self.assertEqual(t2['youden'], thr['youden'])
            self.assertEqual(IO.read_fixed_json(os.path.join(td, 'g.json'))['DeepDRiD']['youden'], thr['youden'])

    def test_d4_fold_string_from_csv(self):
        d = _image_frame(n_per=120)
        d['run_id'] = 'r0'
        d['oof'] = False
        d['fold'] = -1
        b = d['dataset'] == 'brset'
        even = d['patient_id'].str.extract(r'(\d+)$')[0].astype(float) % 2 == 0
        d.loc[b & even, ['oof', 'fold']] = [True, 2]          # even-numbered BRSET patients are out-of-fold in fold 2
        d.loc[b & even, 'split_role'] = 'oof'
        d = d[~b | even].copy()                                # the bank writes only the held-out BRSET rows of the fold model
        d['oof'] = d['oof'].astype(bool)
        with tempfile.TemporaryDirectory() as td:
            fx, root, man, rows = _cells_root(td, ['D4-a-f2,brset_src_cv,a,0,2,..\\shared\\scorebank\\runs\\r0,present'],
                                              [('D4-a-f2', 'brset_src_cv', '2', 0.25)])
            fx._write_man(root, man, rows[0])
            pq = os.path.join(td, 'd4.parquet')
            d.to_parquet(pq)
            out = E.run_cell(root, 'D4-a-f2', lambda rid, ds, f: IO.load_rows(pq, None, rid), out_root=os.path.join(td, 'o'))
            run = json.load(open(os.path.join(out, 'run.json')))
            pops = {p['stratum']: p['N'] for p in run['populations'] if p['aggregator'] == 'max'}
            nbr = d[(d['dataset'] == 'brset') & d['oof'] & (d['fold'] == 2)]['patient_id'].nunique()
            self.assertEqual(pops['DeepDRiD'], 120)                          # DeepDRiD and mBRSET stay full strata
            self.assertEqual(pops['mBRSET'], 120)
            self.assertEqual(pops['BRSET-Canon'] + pops['BRSET-Nikon'], nbr)    # only the out-of-fold patients of fold 2
            self.assertTrue(0 < nbr < 242)

    def _run_all(self, td, tag, d):
        fx, root, man, rows = _cells_root(os.path.join(td, tag), [CELL_D2], [('D2-a-s1', 'pooled_public', '', 0.25)])
        fx._write_man(root, man, rows[0])
        outd = os.path.join(td, tag, 'out')
        loader = lambda rid, ds, f: d
        E.run_cell(root, 'D2-a-s1', loader, out_root=outd)
        old, ET.C3D_REPS = ET.C3D_REPS, 30
        try:
            files = ED.run_extras(root, 'D2-a-s1', loader, out_root=outd, metadata={'mBRSET': dict(camera='hand', country='Brazil')})
        finally:
            ET.C3D_REPS = old
        return root, man, rows, outd, files

    def test_drivers_c3d_c3e_bar11_table1(self):
        d = _image_frame(n_per=120)
        d['run_id'] = 'r0'
        with tempfile.TemporaryDirectory() as td:
            root, man, rows, outd, files = self._run_all(td, 'a', d)
            _, _, _, outd2, files2 = self._run_all(td, 'b', d)
            rd = os.path.dirname(files[0])
            names = sorted(os.path.basename(f) for f in files)
            for s in E.STRATA:
                for kind in ('c3d', 'c3e', 'bar11'):
                    self.assertIn('%s_%s.csv' % (kind, s), names)
            self.assertIn('table1.csv', names)
            for f, f2 in zip(files, files2):                                    # reproducible
                self.assertEqual(open(f, 'rb').read(), open(f2, 'rb').read(), f)
            c3d = list(csv.DictReader(open(os.path.join(rd, 'c3d_mBRSET.csv'), newline='')))
            self.assertEqual({r['cohort'] for r in c3d}, {'120'})              # cohort = min(1,000, N_s), D-S07-4
            self.assertEqual({r['reps'] for r in c3d}, {'30'})
            r0 = list(csv.DictReader(open(os.path.join(rd, 'c3e_mBRSET.csv'), newline='')))[0]
            m, rho, de = (float(r0[k]) for k in ('images_per_referable_patient', 'icc', 'design_effect'))
            self.assertAlmostEqual(de, 1 + (m - 1) * rho, places=9)
            shared = SM.publish_cell(rd, os.path.join(td, 'shared'))
            self.assertTrue(any(x.endswith('table1_shared.csv') for x in shared))
            for r in csv.DictReader(open(os.path.join(td, 'shared', 'bar11_shared_mBRSET.csv'), newline='')):
                for k in ('n_referable', 'n_missed'):
                    self.assertTrue(r[k] in ('<11', 'suppressed', '0') or int(r[k]) >= 11, (k, r[k]))
            with self.assertRaises(FileExistsError):
                SM.publish_cell(rd, os.path.join(td, 'shared'))
            tm = [r for r in csv.DictReader(open(os.path.join(rd, 'table1.csv'), newline='')) if r['stratum'] == 'mBRSET'][0]
            self.assertEqual(tm['N_patients'], '120')
            self.assertEqual((tm['camera'], tm['grading_scheme']), ('hand', 'not supplied'))
            run = json.load(open(os.path.join(rd, 'run.json')))
            kmb = [p['K'] for p in run['populations'] if p['stratum'] == 'mBRSET' and p['aggregator'] == 'max'][0]
            self.assertEqual(tm['K_referable'], str(kmb) if kmb >= 11 else '<11')
            with self.assertRaises(FileExistsError):                            # never overwrites
                ED.run_extras(root, 'D2-a-s1', lambda rid, ds, f: d, out_root=outd)
            calls = []
            TestFreezeAndEntry('test_undeclared_cell')._write_man(root, man, rows[0], scrow=False)
            with self.assertRaises(PermissionError):                            # freeze check first: nothing is read
                ED.run_extras(root, 'D2-a-s1', lambda rid, ds, f: (calls.append(1) or d), out_root=outd)
            self.assertEqual(calls, [])

    def test_bootstrap_body_writes_run_record_and_readers_read_it(self):
        d = _image_frame(n_per=120)
        d['run_id'] = 'r0'
        old = (EB.OTHER_B, EB.OTHER_M_INNER, EB.PRIMARY_B, EB.PRIMARY_M_INNER)
        EB.OTHER_B, EB.OTHER_M_INNER, EB.PRIMARY_B, EB.PRIMARY_M_INNER = 4, 30, 5, 30
        loader = lambda rid, ds, f: d
        try:
            with tempfile.TemporaryDirectory() as td:
                fx, root, man, rows = _cells_root(td, [CELL_D2], [('D2-a-s1', 'pooled_public', '', 0.25)])
                outd = os.path.join(td, 'o')
                fx._write_man(root, man, rows[0], scrow=False)
                with self.assertRaises(PermissionError):
                    EB.run_bootstrap(root, 'D2-a-s1', loader, False, out_root=outd)
                fx._write_man(root, man, rows[0])
                E.run_cell(root, 'D2-a-s1', loader, out_root=outd)
                od = EB.run_bootstrap(root, 'D2-a-s1', loader, False, out_root=outd)
                br = json.load(open(os.path.join(od, 'bootstrap_run.json')))
                self.assertEqual((br['primary'], br['B'], br['M_inner'], br['t0']), (False, 4, 30, 0.25))
                self.assertIn('analysis/p3/engine.py', br['engine_files'])
                self.assertEqual((br['stratacounts_sha256'], br['target_rows_sha256']), ('c' * 64, E.used_rows_sha256(d)))
                with self.assertRaises(FileExistsError):
                    EB.run_bootstrap(root, 'D2-a-s1', loader, False, out_root=outd)
                eng = list(csv.DictReader(open(os.path.join(od, 'engine_mBRSET.csv'), newline='')))
                p1 = [r for r in eng if r['rule'] == 'P1_exact' and r['aggregator'] == 'max'][-1]
                n = int(p1['n'])
                k3 = ED.read_k3(od, 'mBRSET', n)
                exp = EB.k3_ratio(float(p1['discreteness']), float(p1['delta']))
                self.assertTrue((np.isnan(exp) and np.isnan(k3['point'])) or exp == k3['point'])
                self.assertIn('k3_ratio_p1', open(os.path.join(od, 'bootstrap_mBRSET.csv')).read())
                with self.assertRaises(ValueError):                              # H3 is read on the primary cell only
                    ED.read_h3(od, 'mBRSET', n)
                fx2, root2, man2, rows2 = _cells_root(os.path.join(td, 'p'), [CELL_D2], [('D2-a-s1', 'pooled_public', '', 0.25)])
                fx2._write_man(root2, man2, rows2[0])
                outp = os.path.join(td, 'op')
                E.run_cell(root2, 'D2-a-s1', loader, out_root=outp)
                op = EB.run_bootstrap(root2, 'D2-a-s1', loader, True, out_root=outp)
                h3 = ED.read_h3(op, 'mBRSET', n)
                self.assertEqual(h3['h3'], bool(h3['lo95'] == h3['lo95'] and h3['lo95'] > 10.0))
        finally:
            EB.OTHER_B, EB.OTHER_M_INNER, EB.PRIMARY_B, EB.PRIMARY_M_INNER = old

    def test_k3_and_h3_readers_on_written_csv(self):
        with tempfile.TemporaryDirectory() as td:
            def write(stratum, disc, delta):
                with open(os.path.join(td, 'engine_%s.csv' % stratum), 'w', newline='') as f:
                    w = csv.writer(f, lineterminator='\n')
                    w.writerow(['rule', 'aggregator', 'n', 'discreteness', 'delta'])
                    w.writerow(['P1_exact', 'max', 300, disc, delta])
                with open(os.path.join(td, 'bootstrap_%s.csv' % stratum), 'w', newline='') as f:
                    w = csv.writer(f, lineterminator='\n')
                    w.writerow(['n', 'stat', 'lo95', 'hi95', 'n_valid', 'point', 'dup_ref_share'])
                    w.writerow([300, 'k3_ratio_p1', 0.4, 0.8, 950, '', ''])
                    w.writerow([300, 'delta_p1', 10.5, 30.0, 1000, '', ''])
            write('BRSET-Canon', 4.0, 6.0)
            write('BRSET-Nikon', 3.5, 6.0)
            k = ED.read_k3(td, 'BRSET-Canon', 300)
            self.assertAlmostEqual(k['point'], 4.0 / 6.0)
            self.assertEqual((k['lo95'], k['hi95'], k['n_valid']), (0.4, 0.8, 950))
            self.assertTrue(ED.k3_cell_fires(td, 300, 300))                      # 0.667 and 0.583 are both above 0.5
            write('BRSET-Nikon', 3.0, 4.9)                                       # Delta_P1 < 5: ratio not computed
            self.assertTrue(np.isnan(ED.read_k3(td, 'BRSET-Nikon', 300)['point']))
            self.assertFalse(ED.k3_cell_fires(td, 300, 300))
            json.dump(dict(primary=True, B=EB.PRIMARY_B), open(os.path.join(td, 'bootstrap_run.json'), 'w'))
            self.assertTrue(ED.read_h3(td, 'BRSET-Canon', 300)['h3'])            # lower limit 10.5 > 10
            json.dump(dict(primary=True, B=1000), open(os.path.join(td, 'bootstrap_run.json'), 'w'))
            with self.assertRaises(ValueError):
                ED.read_h3(td, 'BRSET-Canon', 300)


def _bank_frame(n_per=120, n_select=300):
    """Synthetic score-bank frame with the columns of make_t0.COLS and engine_io.COLS: target rows (external) plus ddr `select`
    rows for the source threshold."""
    d = _image_frame(n_per=n_per)
    d['run_id'] = 'r0'
    d['image_id'] = ['i%d' % i for i in range(len(d))]
    d['gradable'] = True
    d['has_label'] = True
    rng = np.random.default_rng(11)
    g = rng.integers(0, 5, n_select).astype(float)
    sel = pd.DataFrame(dict(dataset='ddr', patient_id=None, camera='x', icdr_grade=g, train_excluded=False,
                            logit_k2=np.where(g >= 2, rng.normal(1.5, 1, n_select), rng.normal(-1, 1, n_select)), run_id='r0',
                            oof=False, fold=-1, split_role='select', image_id=['s%d' % i for i in range(n_select)],
                            gradable=True, has_label=True))
    return pd.concat([d, sel], ignore_index=True)


def _fake_stratum(name_scores):
    return dict(S_t0=name_scores[0], S_t0_cp_lower1=name_scores[1])


def _fake_cell(backbone, specs):
    """specs: list of (stratum, S_t0, lower1, N, K); minimal in-memory cell for the verdict readers."""
    pop = [dict(stratum=s, aggregator='max', S_t0=a, S_t0_cp_lower1=b, N=N, K=K, n_star=100, below_nstar=False)
           for s, a, b, N, K in specs]
    return dict(run=dict(backbone=backbone, populations=pop), eng={}, boot={}, dir='')


def _eng_row(rule, n, evaluable, passed):
    return dict(rule=rule, n=str(n), k1_evaluable=str(evaluable), k1_pass=('' if passed is None else str(passed)),
                flag_pcert_3se='False', flag_V_3se='False', k1_ub95='0.04')


class TestRound2(unittest.TestCase):
    """FC-01 to FC-06 (REDTEAM_ENGINE_FIXCHECK_RTs7.md): P4 orchestration, schema check, readers, required flags, resumable runs."""

    # FC-03
    def test_fc03_schema_check_d2_and_d4(self):
        d = _bank_frame()
        E.check_target_schema(d, 'pooled_public')                            # ddr select rows are not target rows
        bad = d.copy()
        i = bad.index[(bad['dataset'] == 'brset')][0]
        bad.loc[i, 'split_role'] = 'select'
        with self.assertRaises(PermissionError):
            E.check_target_schema(bad, 'pooled_public')
        with self.assertRaises(PermissionError):
            E.check_target_schema(d.drop(columns=['split_role']), 'pooled_public')
        with self.assertRaises(PermissionError):
            E.check_target_schema(d, 'deepdrid_src')
        d4 = d[d['dataset'] != 'ddr'].copy()
        b = d4['dataset'] == 'brset'
        d4.loc[b, ['split_role', 'oof', 'fold']] = ['oof', True, 2]
        d4['oof'] = d4['oof'].astype(bool)
        E.check_target_schema(d4, 'brset_src_cv', '2')                       # fold string from the CSV
        for mut in ({'split_role': 'external'}, {'oof': False}, {'fold': 1}):
            x = d4.copy()
            j = x.index[x['dataset'] == 'brset'][0]
            for k, v in mut.items():
                x.loc[j, k] = v
            with self.assertRaises(PermissionError, msg=str(mut)):
                E.check_target_schema(x, 'brset_src_cv', '2')
        x = d4.copy()
        x.loc[x.index[x['dataset'] == 'deepdrid'][0], 'split_role'] = 'oof'
        with self.assertRaises(PermissionError):
            E.check_target_schema(x, 'brset_src_cv', '2')

    def test_fc03_run_cell_refuses_before_any_output(self):
        d = _bank_frame()
        i = d.index[(d['dataset'] == 'brset')][0]
        d.loc[i, 'split_role'] = 'select'
        with tempfile.TemporaryDirectory() as td:
            fx, root, man, rows = _cells_root(td, [CELL_D2], [('D2-a-s1', 'pooled_public', '', 0.25)])
            fx._write_man(root, man, rows[0])
            outd = os.path.join(td, 'out')
            with self.assertRaises(PermissionError):
                E.run_cell(root, 'D2-a-s1', lambda rid, ds, f: d, out_root=outd)
            self.assertFalse(os.path.exists(outd))                          # nothing written, not even a partial directory

    # FC-01
    def test_fc01_median_tR_is_the_engine_replicate_set(self):
        sc, ref = synth(2000, 400, 21)
        t0 = t0_at(sc, ref, 12)                                              # a t0 that P1 often lowers
        n = 300
        thr = ED.p1_thresholds(sc, ref, t0, 3, 1, n)
        med, ncert = ED.p1_median_threshold(sc, ref, t0, 3, 1, n)
        self.assertEqual(ncert, len(thr))
        self.assertEqual(med, float(np.median(thr)))
        self.assertLessEqual(med, t0)
        rows, _ = E.run_stratum('mBRSET', sc, ref, t0, 3, 1, 'C1', n_list=[n])
        p1 = [r for r in rows if r['rule'] == 'P1_exact'][0]
        st = E.Stratum(sc, ref)
        self.assertAlmostEqual(float(np.mean(st.Q(thr))), p1['Q_cert'], places=9)    # same thresholds as the engine's Q_cert
        sc2, ref2 = synth(2000, 400, 21)
        self.assertEqual(ED.p1_median_threshold(sc2, ref2, t0, 3, 1, n)[0], med)     # deterministic
        self.assertEqual(ED.nstar_or_cap(120, 60), min(R.nstar(0.5), 60))

    def test_fc01_extras_pass_median_tR_to_bar11(self):
        d = _bank_frame()
        d = d[d['dataset'] != 'ddr']
        with tempfile.TemporaryDirectory() as td:
            fx, root, man, rows = _cells_root(td, [CELL_D2], [('D2-a-s1', 'pooled_public', '', 0.25)])
            fx._write_man(root, man, rows[0])
            outd = os.path.join(td, 'out')
            E.run_cell(root, 'D2-a-s1', lambda rid, ds, f: d, out_root=outd)
            ED.run_extras(root, 'D2-a-s1', lambda rid, ds, f: d, out_root=outd, which=('bar11',))
            rd = os.path.join(outd, 'p4-D2-a-s1')
            rec = json.load(open(os.path.join(rd, 'extras_run_bar11.json')))
            tables, _ = E.patient_tables(d, None)
            for name, (score, ref) in tables['max'].items():
                n_r = ED.nstar_or_cap(len(score), int(ref.sum()))
                med = ED.p1_median_threshold(score, ref, 0.25, E.STRATA.index(name), 0, n_r)[0]
                got = rec['tR_bar11'][name]['median_tR']
                self.assertTrue((med != med and got != got) or got == med)
                names = {r['threshold'] for r in csv.DictReader(open(os.path.join(rd, 'bar11_%s.csv' % name), newline=''))}
                self.assertEqual(names, {'t0', 'tR_P1_median_at_nstar'} if med == med else {'t0'})

    # FC-05
    def test_fc05_stratacounts_required_on_every_cli(self):
        import engine_run
        base = ['--root', 'x', '--cell', 'c', '--scores', 's']
        for mod, argv in ((E, ['prog'] + base), (EB, ['prog'] + base)):
            old = sys.argv
            sys.argv = argv
            try:
                with self.assertRaises(SystemExit):
                    mod.main()
            finally:
                sys.argv = old
        with self.assertRaises(SystemExit):
            engine_run.main(['cell'] + base)
        with self.assertRaises(PermissionError):
            engine_run.run_pipeline('x', 'c', 's', None, None)

    # FC-06
    def test_fc06_bootstrap_crash_resumes_and_complete_run_is_refused(self):
        d = _bank_frame()
        d = d[d['dataset'] != 'ddr']
        old = (EB.OTHER_B, EB.OTHER_M_INNER, EB.bootstrap_stratum)
        EB.OTHER_B, EB.OTHER_M_INNER = 3, 20
        loader = lambda rid, ds, f: d
        try:
            with tempfile.TemporaryDirectory() as td:
                results = {}
                for tag in ('whole', 'crash'):
                    fx, root, man, rows = _cells_root(os.path.join(td, tag), [CELL_D2], [('D2-a-s1', 'pooled_public', '', 0.25)])
                    fx._write_man(root, man, rows[0])
                    outd = os.path.join(td, tag, 'out')
                    E.run_cell(root, 'D2-a-s1', loader, out_root=outd)
                    if tag == 'crash':
                        calls = []
                        real = old[2]

                        def flaky(*a, **k):
                            calls.append(1)
                            if len(calls) == 3:
                                raise RuntimeError('simulated crash')
                            return real(*a, **k)
                        EB.bootstrap_stratum = flaky
                        with self.assertRaises(RuntimeError):
                            EB.run_bootstrap(root, 'D2-a-s1', loader, False, out_root=outd)
                        EB.bootstrap_stratum = real
                        rd = os.path.join(outd, 'p4-D2-a-s1')
                        self.assertEqual(sorted(f for f in os.listdir(rd) if f.startswith('bootstrap_')),
                                         ['bootstrap_BRSET-Canon.csv', 'bootstrap_BRSET-Nikon.csv', 'bootstrap_run.json'])
                        open(os.path.join(rd, 'bootstrap_mBRSET.csv.part'), 'w').write('stale')
                        first = open(os.path.join(rd, 'bootstrap_BRSET-Canon.csv'), 'rb').read()
                        with self.assertRaises(PermissionError):                                   # other settings: refused
                            EB.OTHER_B = 4
                            EB.run_bootstrap(root, 'D2-a-s1', loader, False, out_root=outd)
                        EB.OTHER_B = 3
                        EB.run_bootstrap(root, 'D2-a-s1', loader, False, out_root=outd)             # resume, no manual deletion
                        self.assertEqual(first, open(os.path.join(rd, 'bootstrap_BRSET-Canon.csv'), 'rb').read())
                    else:
                        EB.run_bootstrap(root, 'D2-a-s1', loader, False, out_root=outd)
                    rd = os.path.join(outd, 'p4-D2-a-s1')
                    results[tag] = {s: open(os.path.join(rd, 'bootstrap_%s.csv' % s), 'rb').read() for s in E.STRATA}
                    with self.assertRaises(FileExistsError):                                       # completed: refused
                        EB.run_bootstrap(root, 'D2-a-s1', loader, False, out_root=outd)
                self.assertEqual(results['whole'], results['crash'])                               # resumed equals uninterrupted
        finally:
            EB.OTHER_B, EB.OTHER_M_INNER, EB.bootstrap_stratum = old

    def test_fc06_extras_and_engine_stage_resume(self):
        d = _bank_frame()
        d = d[d['dataset'] != 'ddr']
        old = ET.C3D_REPS
        ET.C3D_REPS = 15
        try:
            with tempfile.TemporaryDirectory() as td:
                fx, root, man, rows = _cells_root(td, [CELL_D2], [('D2-a-s1', 'pooled_public', '', 0.25)])
                fx._write_man(root, man, rows[0])
                outd = os.path.join(td, 'out')
                loader = lambda rid, ds, f: d
                os.makedirs(os.path.join(outd, 'p4-D2-a-s1.partial'))
                open(os.path.join(outd, 'p4-D2-a-s1.partial', 'junk'), 'w').write('x')          # stale crash leftover
                E.run_cell(root, 'D2-a-s1', loader, out_root=outd)
                rd = os.path.join(outd, 'p4-D2-a-s1')
                self.assertFalse(os.path.exists(rd + '.partial'))
                files = ED.run_extras(root, 'D2-a-s1', loader, out_root=outd)
                snap = {f: open(f, 'rb').read() for f in files}
                os.remove(os.path.join(rd, 'extras_run_c3d_c3e_bar11_table1.json'))             # as if the crash came before the record
                os.remove(os.path.join(rd, 'c3d_mBRSET.csv'))
                ED.run_extras(root, 'D2-a-s1', loader, out_root=outd)
                for f in files:
                    self.assertEqual(snap[f], open(f, 'rb').read(), f)
                rec = json.load(open(os.path.join(rd, 'extras_run_c3d_c3e_bar11_table1.json')))
                self.assertTrue(any('skip complete' in x for x in rec['resumed']))
                with self.assertRaises(FileExistsError):
                    ED.run_extras(root, 'D2-a-s1', loader, out_root=outd)
        finally:
            ET.C3D_REPS = old

    # RA-02 (Addendum A1 s.4)
    def test_ra02_paired_differences_against_a_hand_computation(self):
        sc, ref = synth(1500, 300, 17)
        t0 = t0_at(sc, ref, 5)
        fixed = dict(youden=0.4, default05=0.0)
        rng = np.random.default_rng(3)
        idx = rng.integers(0, len(sc), len(sc))                      # one hand-made resample
        stb = E.Stratum(sc[idx], ref[idx])
        n, M = 250, 600
        r = EB.resample_stats(stb, t0, n, E.Seeder(1, 2), 4, M, fixed)
        for k in EB.PAIRED:
            self.assertIn(k, EB.STATS)
        self.assertEqual(len(EB.PAIRED), 9)
        # hand computation from raw arrays (no engine Stratum functions): same inner draws, certified only
        rep = E.draw_reps(stb, n, M, E.Seeder(1, 2), 1004)
        c = rep.cert
        s_b, y_b = sc[idx], ref[idx]
        N_b, K_b = len(s_b), int(y_b.sum())
        pi_b = K_b / N_b
        S = lambda t: float(np.mean(s_b[y_b] >= t))
        Qb = lambda t: 1000.0 * float(np.mean(s_b >= t))
        mm = lambda t: 1000.0 * pi_b * (1.0 - S(t))
        tp1 = np.minimum(t0, rep.tc[c])
        tp2 = rep.tc[c]
        m_p1 = float(np.mean([mm(t) for t in tp1]))
        m_p2 = float(np.mean([mm(t) for t in tp2]))
        q_p1 = float(np.mean([Qb(t) for t in tp1]))
        xs = np.sort(s_b[y_b])
        ok = [x for x in xs if 10 * np.sum(s_b[y_b] >= x) >= 9 * K_b]
        t_orc = max(ok)
        self.assertAlmostEqual(r['d_miss_p1_t0'], m_p1 - mm(t0), places=9)
        self.assertAlmostEqual(r['d_miss_p1_p2'], m_p1 - m_p2, places=9)
        self.assertAlmostEqual(r['d_ref_p1_youd'], q_p1 - Qb(0.4), places=9)
        self.assertAlmostEqual(r['d_miss_p1_youd'], m_p1 - mm(0.4), places=9)
        self.assertAlmostEqual(r['d_ref_p1_d05'], q_p1 - Qb(0.0), places=9)
        self.assertAlmostEqual(r['d_miss_p1_d05'], m_p1 - mm(0.0), places=9)
        self.assertAlmostEqual(r['d_ref_p1_all'], q_p1 - 1000.0, places=9)
        self.assertAlmostEqual(r['d_miss_p1_none'], m_p1 - 1000.0 * pi_b, places=9)
        self.assertAlmostEqual(r['d_miss_p1_orc'], m_p1 - mm(t_orc), places=9)
        self.assertLessEqual(r['d_miss_p1_t0'], 1e-9)                 # P1 only lowers t0: it cannot add missed referrals
        r2 = EB.resample_stats(stb, t0, n, E.Seeder(1, 2), 4, M, None)  # no source thresholds: those four stay NaN, the rest unchanged
        self.assertTrue(all(np.isnan(r2[k]) for k in ('d_ref_p1_youd', 'd_miss_p1_youd', 'd_ref_p1_d05', 'd_miss_p1_d05')))
        self.assertEqual(r2['d_miss_p1_orc'], r['d_miss_p1_orc'])
        arr, _ = EB.bootstrap_stratum(sc, ref, t0, [250], 1, 2, 6, 100, fixed)
        for k in EB.PAIRED:
            lo, hi, nv = EB.percentile_interval(arr[250][k])
            self.assertTrue(nv > 0 and lo <= hi, k)

    # FC-04
    def test_fc04_k1_k4_k5_verdict_rules(self):
        mk = lambda rows: dict(run=dict(populations=[]), eng={'mBRSET': rows}, boot={}, dir='')
        ok = mk([_eng_row('P2_exact', 100, True, True), _eng_row('P1_exact', 100, True, True), _eng_row('P2_rand', 100, True, False)])
        self.assertEqual(SM.k1_verdict({'a': ok})['verdict'], 'PASS')                       # randomized rule is not a K1 outcome
        bad = mk([_eng_row('P2_exact', 100, True, True), _eng_row('P1_exact', 200, True, False)])
        v = SM.k1_verdict({'a': ok, 'b': bad})
        self.assertEqual((v['verdict'], v['n_fail'], v['failures'][0]['cell_id']), ('FAIL', 1, 'b'))
        self.assertEqual(SM.k1_verdict({'a': mk([_eng_row('P2_exact', 30, False, None)])})['verdict'], 'NOT_EVALUABLE')
        # K4: median over seeds within a backbone decides, not an any-cell maximum
        c = lambda bb, s: _fake_cell(bb, [('mBRSET', s, s - 0.03, 500, 100)])
        below = {'a': c('x', 0.85), 'b': c('x', 0.86), 'c': c('x', 0.97)}                  # median 0.86 < 0.90
        k4 = SM.k4_reading(below)
        self.assertEqual((k4['state'], k4['first_sentence_holds']), ('FIRST_SENTENCE_HOLDS', True))
        self.assertEqual(SM.k4_reading({'a': c('x', 0.85), 'b': c('x', 0.97), 'c': c('x', 0.98)})['state'], 'NEITHER_SENTENCE_HOLDS')
        self.assertEqual(SM.k4_reading({'a': c('x', 0.99), 'b': c('x', 0.98)})['state'], 'PRODUCERS_RISK_ONLY')
        self.assertEqual(SM.k4_reading({'a': c('x', 0.93), 'b': c('x', 0.94)})['state'], 'NEITHER_SENTENCE_HOLDS')   # LB 0.90 < 0.95
        self.assertEqual(SM.k4_reading({})['state'], 'NOT_EVALUABLE')
        # K5: DeepDRiD and mBRSET by stratum; BRSET passes if at least one camera passes (K * floor(N/2) / N >= 60)
        good = _fake_cell('x', [('DeepDRiD', .9, .9, 400, 130), ('mBRSET', .9, .9, 1000, 300), ('BRSET-Canon', .9, .9, 500, 50),
                                ('BRSET-Nikon', .9, .9, 500, 130)])
        self.assertEqual(SM.k5_verdict({'g': good})['verdict'], 'PASS')
        weak = _fake_cell('x', [('DeepDRiD', .9, .9, 400, 100), ('mBRSET', .9, .9, 1000, 300), ('BRSET-Canon', .9, .9, 500, 130)])
        k5 = SM.k5_verdict({'g': good, 'w': weak})
        self.assertEqual((k5['verdict'], k5['cells_failing']), ('FAIL', ['w']))               # DeepDRiD 100 * 200 / 400 = 50 < 60

    def test_fc04_metadata_json_reader_and_extras_digest(self):
        with tempfile.TemporaryDirectory() as td:
            mj = os.path.join(td, 'meta.json')
            json.dump({'mBRSET': dict(camera='hand-held', country='Brazil', grading_scheme='ICDR', leakage_screen='clean',
                                      ungradable=7)}, open(mj, 'w'))
            meta, ung, sha = IO.read_metadata_json(mj)
            self.assertEqual((meta['mBRSET']['country'], ung['mBRSET'], sha), ('Brazil', 7, S.sha_file(mj)))
            json.dump({'Atlantis': {}}, open(os.path.join(td, 'bad1.json'), 'w'))
            json.dump({'mBRSET': {'colour': 'x'}}, open(os.path.join(td, 'bad2.json'), 'w'))
            for n in ('bad1.json', 'bad2.json'):
                with self.assertRaises(ValueError):
                    IO.read_metadata_json(os.path.join(td, n))
            d = _bank_frame()
            d = d[d['dataset'] != 'ddr']
            fx, root, man, rows = _cells_root(os.path.join(td, 'r'), [CELL_D2], [('D2-a-s1', 'pooled_public', '', 0.25)])
            fx._write_man(root, man, rows[0])
            outd = os.path.join(td, 'out')
            E.run_cell(root, 'D2-a-s1', lambda rid, ds, f: d, out_root=outd)
            ED.run_extras(root, 'D2-a-s1', lambda rid, ds, f: d, out_root=outd, which=('table1',), metadata_json=mj)
            rd = os.path.join(outd, 'p4-D2-a-s1')
            t1 = {r['stratum']: r for r in csv.DictReader(open(os.path.join(rd, 'table1.csv'), newline=''))}
            self.assertEqual((t1['mBRSET']['country'], t1['mBRSET']['ungradable'], t1['DeepDRiD']['country']), ('Brazil', '7', 'not supplied'))
            self.assertEqual(json.load(open(os.path.join(rd, 'extras_run_table1.json')))['metadata_json_sha256'], sha)

    def test_engine_run_d4_needs_restricted_parquet(self):
        import engine_run
        with tempfile.TemporaryDirectory() as td:
            fx, root, man, rows = _cells_root(td, ['D4-a-f2,brset_src_cv,a,0,2,..\shared\scorebank\runs\r0,present'],
                                              [('D4-a-f2', 'brset_src_cv', '2', 0.25)])
            scf = os.path.join(td, 'sc.csv')
            open(scf, 'w').write('x')
            fx._write_man(root, man, rows[0], scrow=False, extra_lines=['STRATACOUNTS D4-a-f2 ' + S.sha_file(scf)])
            with self.assertRaises(PermissionError):
                engine_run.run_pipeline(root, 'D4-a-f2', os.path.join(td, 'x.parquet'), None, scf, os.path.join(td, 'o'))
            self.assertFalse(os.path.exists(os.path.join(td, 'o')))

    # FC-02, FC-04, FC-05, FC-06 together: the CLI end to end on a tiny synthetic parquet
    def test_engine_run_cli_end_to_end_resume_and_summary(self):
        import engine_run
        d = _bank_frame()
        old = (EB.PRIMARY_B, EB.PRIMARY_M_INNER, ET.C3D_REPS)
        EB.PRIMARY_B, EB.PRIMARY_M_INNER, ET.C3D_REPS = 3, 20, 15
        try:
            with tempfile.TemporaryDirectory() as td:
                cells = [CELL_D2, 'D2-a-s2,pooled_public,a,2,,..\\shared\\scorebank\\runs\\r1,pending']
                fx, root, man, rows = _cells_root(td, cells, [('D2-a-s1', 'pooled_public', '', 0.25)])
                pq = os.path.join(td, 'scores.parquet')
                d.to_parquet(pq)
                scf = os.path.join(td, 'strata_counts.csv')
                open(scf, 'w').write('stratum,N\nmBRSET,120\n')
                fx._write_man(root, man, rows[0], scrow=False, extra_lines=['STRATACOUNTS D2-a-s1 ' + S.sha_file(scf)])
                mj = os.path.join(td, 'meta.json')
                json.dump({'mBRSET': dict(camera='hand-held', country='Brazil')}, open(mj, 'w'))
                outr = os.path.join(td, 'runs')
                open(os.path.join(td, 'other.csv'), 'w').write('different')
                with self.assertRaises(PermissionError):                              # digest differs from the manifest row
                    engine_run.run_pipeline(root, 'D2-a-s1', pq, None, os.path.join(td, 'other.csv'), outr)
                self.assertFalse(os.path.exists(outr))
                bad = d.copy()
                bad.loc[bad.index[bad['dataset'] == 'brset'][0], 'split_role'] = 'select'
                bpq = os.path.join(td, 'bad.parquet')
                bad.to_parquet(bpq)
                with self.assertRaises(PermissionError):                              # schema check before any output
                    engine_run.run_pipeline(root, 'D2-a-s1', bpq, None, scf, outr)
                self.assertFalse(os.path.exists(outr))
                logs = []
                final = engine_run.run_pipeline(root, 'D2-a-s1', pq, None, scf, outr, metadata_json=mj, primary=True, log=logs.append)
                self.assertEqual(os.path.basename(final), 'p4-D2-a-s1')
                for f in ('run.json', 'engine_mBRSET.csv', 'bootstrap_mBRSET.csv', 'bootstrap_run.json', 'c3d_mBRSET.csv',
                          'c3e_DeepDRiD.csv', 'bar11_BRSET-Canon.csv', 'table1.csv', 'cell_readout.json'):
                    self.assertTrue(os.path.exists(os.path.join(final, f)), f)
                self.assertTrue(os.path.exists(os.path.join(outr, 'p4-D2-a-s1.fixed.json')))
                run = json.load(open(os.path.join(final, 'run.json')))
                self.assertEqual((run['stratacounts_sha256'], run['scores_file_sha256']), (S.sha_file(scf), S.sha_file(pq)))
                self.assertEqual(run['fixed_json_sha256'], S.sha_file(os.path.join(outr, 'p4-D2-a-s1.fixed.json')))
                ro = json.load(open(os.path.join(final, 'cell_readout.json')))
                self.assertIn('K1', ro)
                self.assertEqual(ro['K5']['verdict'], 'FAIL')                          # about 36 referable of 120: K5 not met
                self.assertEqual(ro['H3']['status'], 'read')
                snap = {f: open(os.path.join(final, f), 'rb').read() for f in os.listdir(final)}
                for f in ('bootstrap_mBRSET.csv', 'c3d_mBRSET.csv', 'cell_readout.json', 'extras_run_c3d_c3e_bar11_table1.json'):
                    os.remove(os.path.join(final, f))                                 # a crash: resume without manual cleanup
                engine_run.run_pipeline(root, 'D2-a-s1', pq, None, scf, outr, metadata_json=mj, primary=True, log=logs.append)
                for f in ('bootstrap_mBRSET.csv', 'c3d_mBRSET.csv', 'cell_readout.json'):
                    self.assertEqual(snap[f], open(os.path.join(final, f), 'rb').read(), f)
                sd = os.path.join(td, 'summary')
                out = engine_run.SM.summarize(root, outr, sd, primary_cell='D2-a-s1')
                self.assertEqual((out['n_declared'], out['n_analysed'], out['missing_cells']), (2, 1, ['D2-a-s2']))
                self.assertEqual(out['K5']['verdict'], 'FAIL')
                self.assertIn('K3', out)
                self.assertEqual(out['H3']['status'], 'read')
                for f in ('summary_cells.csv', 'summary_backbones.csv', 'summary_verdicts.json'):
                    self.assertTrue(os.path.exists(os.path.join(sd, f)))
                with self.assertRaises(FileExistsError):
                    engine_run.SM.summarize(root, outr, sd, primary_cell='D2-a-s1')
                with self.assertRaises(ValueError):
                    engine_run.SM.summarize(root, outr, os.path.join(td, 'sd2'), primary_cell='D2-a-s2')
                open(os.path.join(root, 'analysis', 'p3', 'engine.py'), 'a').write('# edited after the run')
                with self.assertRaises(PermissionError):                              # runs on other engine files are not mixed
                    engine_run.SM.summarize(root, outr, os.path.join(td, 'sd3'))
        finally:
            EB.PRIMARY_B, EB.PRIMARY_M_INNER, ET.C3D_REPS = old


def _bank_d4_frame():
    """A D4 fold-2 run as score_bank.py:7-8 writes it: held-out BRSET oof rows of fold 2, that fold's BRSET select rows (source
    validation), and all non-BRSET rows. Returns (open rows, restricted BRSET rows)."""
    d = _image_frame(n_per=120)
    d['run_id'] = 'r0'
    d['oof'] = False
    d['fold'] = -1
    b = d['dataset'] == 'brset'
    even = d['patient_id'].str.extract(r'(\d+)$')[0].astype(float) % 2 == 0
    d = d[~b | even].copy()
    bb = d['dataset'] == 'brset'
    d.loc[bb, ['oof', 'fold', 'split_role']] = [True, 2, 'oof']
    d['oof'] = d['oof'].astype(bool)
    d['image_id'] = ['i%d' % i for i in range(len(d))]
    d['gradable'] = True
    d['has_label'] = True
    rng = np.random.default_rng(5)
    g = rng.integers(0, 5, 150).astype(float)
    sel = pd.DataFrame(dict(dataset='brset', patient_id=['sel-%d' % i for i in range(150)], camera='Canon CR', icdr_grade=g,
                            train_excluded=False, logit_k2=np.where(g >= 2, rng.normal(1.5, 1, 150), rng.normal(-1, 1, 150)),
                            run_id='r0', oof=False, fold=2, split_role='select', image_id=['s%d' % i for i in range(150)],
                            gradable=True, has_label=True))
    allr = pd.concat([d, sel], ignore_index=True)
    return allr[allr['dataset'] != 'brset'], allr[allr['dataset'] == 'brset']


class TestRound3(unittest.TestCase):
    """FC2-01 (bank-style D4 accepted, wrong-fold or in-fold rows refused, end to end), FC2-02 (planning P(k >= 29) cross-check),
    FC2-03 (s.4 departures summary, ledger transcription)."""
    def _patched(self):
        self.old = (EB.OTHER_B, EB.OTHER_M_INNER, EB.PRIMARY_B, EB.PRIMARY_M_INNER, ET.C3D_REPS, EB.POINT_M)
        EB.OTHER_B, EB.OTHER_M_INNER, EB.PRIMARY_B, EB.PRIMARY_M_INNER, ET.C3D_REPS, EB.POINT_M = 3, 20, 3, 20, 15, 600

    def _restore(self):
        EB.OTHER_B, EB.OTHER_M_INNER, EB.PRIMARY_B, EB.PRIMARY_M_INNER, ET.C3D_REPS, EB.POINT_M = self.old

    def test_fc2_01_bank_style_d4_accepted_and_wrong_rows_refused_end_to_end(self):
        import engine_run
        opn, res = _bank_d4_frame()
        E.check_target_schema(pd.concat([opn, res]), 'brset_src_cv', '2')                 # unit level
        self._patched()
        try:
            with tempfile.TemporaryDirectory() as td:
                fx, root, man, rows = _cells_root(td, ['D4-a-f2,brset_src_cv,a,0,2,..\\shared\\scorebank\\runs\\r0,present'],
                                                  [('D4-a-f2', 'brset_src_cv', '2', 0.25)])
                scf = os.path.join(td, 'sc.csv')
                open(scf, 'w').write('x')
                fx._write_man(root, man, rows[0], scrow=False, extra_lines=['STRATACOUNTS D4-a-f2 ' + S.sha_file(scf)])
                po, pr = os.path.join(td, 'open.parquet'), os.path.join(td, 'restricted.parquet')
                opn.to_parquet(po)
                res.to_parquet(pr)
                final = engine_run.run_pipeline(root, 'D4-a-f2', po, pr, scf, os.path.join(td, 'ok'), log=lambda m: None)
                run = json.load(open(os.path.join(final, 'run.json')))
                npat = {p['stratum']: p['N'] for p in run['populations'] if p['aggregator'] == 'max'}
                oof_patients = res[res['oof']]['patient_id'].nunique()
                self.assertEqual(npat['BRSET-Canon'] + npat['BRSET-Nikon'], oof_patients)       # select rows never enter a stratum
                wrong_fold = res.copy()
                j = wrong_fold.index[wrong_fold['oof']][0]
                wrong_fold = pd.concat([wrong_fold, wrong_fold.loc[[j]].assign(fold=3, patient_id='other-fold')])
                in_fold = pd.concat([res, res[~res['oof']].iloc[[0]].assign(split_role='train', patient_id='in-fold-train')])
                for tag, frame in (('wrong_fold', wrong_fold), ('in_fold', in_fold)):
                    pq = os.path.join(td, tag + '.parquet')
                    frame.to_parquet(pq)
                    outr = os.path.join(td, 'out_' + tag)
                    with self.assertRaises(PermissionError, msg=tag):
                        engine_run.run_pipeline(root, 'D4-a-f2', po, pq, scf, outr, log=lambda m: None)
                    self.assertFalse(os.path.exists(outr), tag)
        finally:
            self._restore()

    def test_fc2_02_planning_pcert_check(self):
        self.assertEqual(ET.nearest_plan_pi(0.12), 0.10)
        self.assertEqual(ET.nearest_plan_pi(0.30), 0.25)
        st = E.Stratum(*synth(60000, 12000, 4))                                           # pi = 0.20 = a planning row
        n, M = 140, 40000
        rep = E.draw_reps(st, n, M, E.Seeder(0, 0), 0)
        chk = ET.check_pcert_against_planning(n, 0.2, float(rep.cert.mean()), M)
        self.assertEqual(chk['plan_pi'], 0.2)
        self.assertAlmostEqual(chk['binomial_pcert'], float(binom.sf(28, n, 0.2)), places=12)
        self.assertTrue(chk['within_3se'] and chk['status'] == 'descriptive')
        far = ET.check_pcert_against_planning(n, 0.2, chk['binomial_pcert'] + 0.2, M)
        self.assertFalse(far['within_3se'])
        self.assertNotIn('keep', ' '.join(chk))                                           # P(keep) is not cross-checked

    def test_fc2_03_s4_departures_listed_with_both_numbers(self):
        row = lambda f_pr, f_cr: dict(rule='P2_exact', n='100', flag_pcert_3se='False', flag_V_3se='False', flag_PR_3se=f_pr,
                                      flag_CR_3se=f_cr, p_cert='0.9', p_cert_exact='0.9', V='0.04', V_exact='0.04', p_lower='0.20',
                                      PR_exact='0.10', p_keep='0.5', CR_exact='0.5')
        cells = {'a': dict(run=dict(populations=[]), eng={'mBRSET': [row('True', 'False')]}, boot={}, dir=''),
                 'b': dict(run=dict(populations=[]), eng={'mBRSET': [row('False', 'False')]}, boot={}, dir='')}
        out = SM.s4_departures(cells)
        self.assertEqual((out['n_checked'], out['n_departures']), (8, 1))
        d = out['departures'][0]
        self.assertEqual((d['cell_id'], d['quantity'], d['replicate'], d['exact']), ('a', 'p_lower', 0.20, 0.10))

    def test_fc2_03_ledger_transcription(self):
        import engine_run
        import engine_ledger as EL
        d = _bank_frame(n_per=300)
        self._patched()
        try:
            with tempfile.TemporaryDirectory() as td:
                fx, root, man, rows = _cells_root(td, [CELL_D2], [('D2-a-s1', 'pooled_public', '', 1.5)])
                pq = os.path.join(td, 'scores.parquet')
                d.to_parquet(pq)
                scf = os.path.join(td, 'sc.csv')
                open(scf, 'w').write('x')
                fx._write_man(root, man, rows[0], scrow=False, extra_lines=['STRATACOUNTS D2-a-s1 ' + S.sha_file(scf)])
                outr = os.path.join(td, 'runs')
                final = engine_run.run_pipeline(root, 'D2-a-s1', pq, None, scf, outr, primary=True, log=lambda m: None)
                tb = os.path.join(td, 'tables')
                res = EL.transcribe(root, outr, tb, 'D2-a-s1', 'PREREG_P3_v0.3+A1_v0.2')
                self.assertGreater(res['n_rows'], 50)
                allrows = {}
                for f in ('summary.csv', 'summary_secondary.csv', 'summary_derived.csv', 'summary_exploratory.csv'):
                    raw = open(os.path.join(tb, f), 'rb').read()
                    self.assertNotIn(b'\r', raw)
                    rd = list(csv.DictReader(open(os.path.join(tb, f), newline='', encoding='utf-8')))
                    self.assertEqual(open(os.path.join(tb, f), encoding='utf-8').readline().strip().split(','), EL.COLUMNS)
                    for r in rd:
                        self.assertNotIn(r['key'], allrows)                                  # a key lives in one file only
                        allrows[r['key']] = (f, r)
                self.assertEqual(sum(1 for v in allrows.values() if v[0] == 'summary_exploratory.csv'), 0)
                for k in allrows:
                    self.assertTrue(len(k.split('.')) == 6 and not (set('{}|:') & set(k)), k)
                run = json.load(open(os.path.join(final, 'run.json')))
                eng = {(r['rule'], r['n']): r for r in csv.DictReader(open(os.path.join(final, 'engine_mBRSET.csv'), newline=''))
                       if r['aggregator'] == 'max'}
                boot = {(b['n'], b['stat']): b for b in csv.DictReader(open(os.path.join(final, 'bootstrap_mBRSET.csv'), newline=''))}
                key = [k for k in allrows if k.startswith('delta_p1.mbrset.d2.') and k.endswith('d2-a-s1.nstar')][0]
                f, r = allrows[key]
                n = r['n_used']
                self.assertEqual(f, 'summary.csv')
                self.assertEqual((r['status'], r['label'], r['family_id'], r['hypothesis_id']), ('confirmatory', 'confirmatory', 'F-CONF', 'H2'))
                self.assertEqual(float(r['value']), float(eng[('P1_exact', n)]['delta']))
                self.assertEqual(float(r['ci_low']), float(boot[(n, 'delta_p1')]['lo95']))
                self.assertEqual(float(r['ci_high']), float(boot[(n, 'delta_p1')]['hi95']))
                self.assertEqual((r['p_raw'], r['p_holm'], r['data_year'], r['freeze_hash']), ('', '', 'confirmatory', run['manifest_sha256']))
                self.assertEqual(r['estimand_version'], 'PREREG_P3_v0.3+A1_v0.2')
                k2 = key.replace('delta_p1', 'delta_p2')
                self.assertEqual((allrows[k2][0], allrows[k2][1]['family_id']), ('summary_secondary.csv', 'F-SEC-P2'))
                k3 = key.replace('delta_p1', 'n_pat').replace('nstar', 'cell')
                self.assertEqual((allrows[k3][0], allrows[k3][1]['label'], allrows[k3][1]['value']), ('summary_derived.csv', 'descriptive', '300'))
                kp = key.replace('delta_p1', 'd_miss_p1_t0')                              # paired difference: value = bootstrap point
                self.assertEqual(float(allrows[kp][1]['value']), float(boot[(n, 'd_miss_p1_t0')]['point']))
                self.assertEqual((allrows[kp][0], allrows[kp][1]['family_id']), ('summary_secondary.csv', 'F-SEC-PAIRED'))
                kb = key.replace('delta_p1', 'd_ref_p1_all')
                self.assertEqual((allrows[kb][0], allrows[kb][1]['family_id']), ('summary_derived.csv', 'F-DESC'))
                self.assertTrue(any(k.startswith('delta_p1.mbrset.d2.') and '.primary.' in k for k in allrows))
                self.assertTrue(any(k.startswith('h3_flag.') for k in allrows))
                self.assertTrue(any(k.startswith('s_t0.mbrset.d2.') and k.endswith('d2-a-s1.cell') for k in allrows))
                # append only; duplicate keys refused, nothing changes
                before = {f: open(os.path.join(tb, f), 'rb').read() for f in ('summary.csv', 'summary_secondary.csv', 'summary_derived.csv')}
                again = EL.transcribe(root, outr, tb, 'D2-a-s1', 'PREREG_P3_v0.3+A1_v0.2')            # FC3-02: idempotent
                self.assertEqual((again['n_new'], again['n_identical_skipped']), (0, res['n_rows']))
                self.assertEqual(before, {f: open(os.path.join(tb, f), 'rb').read() for f in before})
                changed, _ = EL.build_rows(root, outr, 'D2-a-s1', 'PREREG_P3_v0.3+A1_v0.2')
                changed[0] = dict(changed[0], value='999')                                              # same key, other value
                with self.assertRaises(FileExistsError):
                    EL.append_rows(tb, changed)
                self.assertEqual(before, {f: open(os.path.join(tb, f), 'rb').read() for f in before})
                # FC3-01: the K4 quantity of the addendum example, the verdict keys and the aggregate provenance (FC3-03)
                sm = engine_run.SM.summarize(root, outr, os.path.join(td, 'sm'), primary_cell='D2-a-s1')
                kst = [k for k in allrows if k.startswith('s_t0.mbrset.d2.') and '.median.' in k]
                self.assertTrue(any('.a.' in k for k in kst) and any('.all.' in k for k in kst), kst)    # per backbone and all
                fk, fr = allrows[[k for k in kst if '.all.' in k][0]]
                self.assertEqual((fk, fr['status'], fr['family_id'], fr['hypothesis_id']), ('summary.csv', 'confirmatory', 'F-CONF', 'K4'))
                self.assertTrue(fr['ci_low'] != '' and fr['ci_high'] != '' and fr['interval_method'] != '')
                self.assertEqual(float(fr['value']), sm['K4']['backbone_median_S_t0']['mBRSET']['a'])
                self.assertEqual(fr['run_id'], 'r0')                                                      # contributing run ids
                self.assertEqual(fr['freeze_hash'], run['manifest_sha256'])
                self.assertTrue(fr['support_rule'].startswith('aggregate of cells: D2-a-s1'))
                code = EL.K4_CODE[sm['K4']['state']]
                self.assertEqual(int(allrows['k4_state.all.d2.all.summary.all'][1]['value']), code)
                self.assertEqual(float(allrows['k4_share_below_090.mbrset.d2.all.summary.all'][1]['value']),
                                 sm['K4']['share_cells_below_090']['mBRSET'])
                self.assertEqual(float(allrows['k4_min_s_t0.mbrset.d2.all.summary.all'][1]['value']), sm['K4']['any_cell_min_S_t0']['mBRSET'])
                self.assertEqual(allrows['k5_pass.all.d2.all.summary.all'][1]['value'], str(int(sm['K5']['verdict'] == 'PASS')))
                self.assertEqual(allrows['s4_departures.all.all.all.summary.all'][1]['value'], str(sm['s4_departures']['n_departures']))
                self.assertEqual(allrows['planning_outside_3se.all.d2.all.summary.all'][1]['value'], str(sm['planning_pcert_check']['n_outside_3se']))
                self.assertEqual(allrows['k3_fires.all.d2.a.primary.nstar'][1]['value'], str(int(sm['K3']['fires'])))
                if sm['K1']['verdict'] == 'NOT_EVALUABLE':
                    self.assertNotIn('k1_pass.all.all.all.summary.all', allrows)
                else:
                    self.assertEqual(allrows['k1_pass.all.all.all.summary.all'][1]['value'], str(int(sm['K1']['verdict'] == 'PASS')))
                    self.assertEqual(allrows['k1_n_fail.all.all.all.summary.all'][1]['value'], str(sm['K1']['n_fail']))
                rows2, _ = EL.build_rows(root, outr, None, 'v')
                new = dict(rows2[0], key='zz.mbrset.d2.all.extra.cell')
                EL.append_rows(tb, [new])
                self.assertTrue(open(os.path.join(tb, new['_file']), 'rb').read().startswith(before[new['_file']]))
                with self.assertRaises(FileExistsError):                                    # duplicate inside one batch
                    EL.append_rows(tb, [dict(new, key='yy.mbrset.d2.all.extra.cell'), dict(new, key='yy.mbrset.d2.all.extra.cell')])
        finally:
            self._restore()


class TestOI017(unittest.TestCase):
    """D-S07-14 / OI-017: one disclosure function for every shared output; no hidden count exactly recoverable."""
    @staticmethod
    def _data(n_g, x0, y, nonref=200):
        """Patients by grade: n_g[g] referable; x0[g] below t0 = 0.0; y[g] of them also below tR = -3.0; plus 200 non-referable."""
        sc, mg = [], []
        for g in (2, 3, 4):
            for i in range(n_g[g]):
                sc.append(-10.0 if i < y[g] else (-1.5 if i < x0[g] else 5.0))
                mg.append(float(g))
        sc += [-1.0] * nonref
        mg += [0.0] * nonref
        mg = np.array(mg)
        return np.array(sc), mg >= 2, mg

    def _shared(self, n_g, x0, y, nonref=200):
        sc, ref, mg = self._data(n_g, x0, y, nonref)
        N, K = len(sc), int(ref.sum())
        raw = ET.fn_audit(sc, ref, mg, {'t0': 0.0, 'tR': -3.0})
        cr = S.counts(pd.DataFrame(dict(stratum='mBRSET', dataset='mbrset', patient_id=np.arange(N), referable=ref, score_max=sc,
                                        score_mean=sc, n_images=1)))
        t1 = ET.table1(cr, {'mBRSET': (sc, ref)}, 0.0, 0)[0]
        f = DS.Facts(N, K, int(sum(x0.values())), 1000.0 * float(np.mean(sc >= 0.0)), raw)
        return N, K, raw, DS.bar11_shared(raw, N)[0], DS.table1_shared(t1, f), f

    @staticmethod
    def _recoverable(n_g, x0, y, N, b11, t1):
        """The attacker's integer program over the unknown counts, from the SHARED outputs only; returns the sensitive true counts (1 to 10)
        that are exactly determined (min == max over every table consistent with what is shown)."""
        from scipy.optimize import milp, LinearConstraint, Bounds
        G = (2, 3, 4)
        names = ['n%d' % g for g in G] + ['x%d_%s' % (g, t) for g in G for t in ('t0', 'tR')]
        idx = {k: i for i, k in enumerate(names)}
        nv = len(names)
        lo, hi = np.zeros(nv), np.full(nv, float(N))
        A, lb, ub = [], [], []

        def eq(coefs, val):
            row = np.zeros(nv)
            for k, c in coefs.items():
                row[idx[k]] += c
            A.append(row); lb.append(val); ub.append(val)

        def cell(var_coefs, shown):
            if isinstance(shown, str) and shown == '<11':
                row = np.zeros(nv)
                for k, c in var_coefs.items():
                    row[idx[k]] += c
                A.append(row); lb.append(1); ub.append(10)
            elif not isinstance(shown, str) and shown != '':
                eq(var_coefs, float(shown))
        for r in b11:
            t = r['threshold']
            if r['grade'] == 'all':
                cell({'n2': 1, 'n3': 1, 'n4': 1}, r['n_referable'])
                cell({'x%d_%s' % (g, t): 1 for g in G}, r['n_missed'])
            else:
                gs = [int(q) for q in r['grade'].split('+')]                     # a merged group '3+4' is the sum of its grades
                cell({'n%d' % g: 1 for g in gs}, r['n_referable'])
                cell({'x%d_%s' % (g, t): 1 for g in gs}, r['n_missed'])
        K_shown = t1.get('K_referable', '')
        cell({'n2': 1, 'n3': 1, 'n4': 1}, K_shown)
        if t1.get('S_t0') not in ('', None) and not isinstance(K_shown, str):
            J = round(K_shown * (1 - float(t1['S_t0'])))                          # S(t0) with K implies the t0 missed total
            eq({'x%d_t0' % g: 1 for g in G}, float(J))
        for g in G:                                                                # structural: x <= n, tR misses <= t0 misses
            for t in ('t0', 'tR'):
                row = np.zeros(nv); row[idx['x%d_%s' % (g, t)]] = 1; row[idx['n%d' % g]] = -1
                A.append(row); lb.append(-np.inf); ub.append(0)
            row = np.zeros(nv); row[idx['x%d_tR' % g]] = 1; row[idx['x%d_t0' % g]] = -1
            A.append(row); lb.append(-np.inf); ub.append(0)
        cons = LinearConstraint(np.array(A), np.array(lb), np.array(ub))
        truth = {'n%d' % g: n_g[g] for g in G}
        truth.update({'x%d_t0' % g: x0[g] for g in G})
        truth.update({'x%d_tR' % g: y[g] for g in G})
        sens = []                                                                  # (label, coefficient dict, true value)
        for g in G:
            sens.append(('n%d' % g, {'n%d' % g: 1}, n_g[g]))
            for t, xs in (('t0', x0), ('tR', y)):
                sens.append(('x%d_%s' % (g, t), {'x%d_%s' % (g, t): 1}, xs[g]))
                sens.append(('c%d_%s' % (g, t), {'n%d' % g: 1, 'x%d_%s' % (g, t): -1}, n_g[g] - xs[g]))
        for t, xs in (('t0', x0), ('tR', y)):
            sens.append(('J_' + t, {'x%d_%s' % (g, t): 1 for g in G}, sum(xs.values())))
            sens.append(('KmJ_' + t, dict({'n%d' % g: 1 for g in G}, **{'x%d_%s' % (g, t): -1 for g in G}), sum(n_g.values()) - sum(xs.values())))
        sens.append(('K', {'n2': 1, 'n3': 1, 'n4': 1}, sum(n_g.values())))
        sens.append(('NmK', {'n2': -1, 'n3': -1, 'n4': -1}, N - sum(n_g.values())))
        bad = []
        for label, co, val in sens:
            if not 0 < val < 11:
                continue
            c = np.zeros(nv)
            for k, v in co.items():
                c[idx[k]] += v
            r1 = milp(c, constraints=cons, integrality=np.ones(nv), bounds=Bounds(lo, hi))
            r2 = milp(-c, constraints=cons, integrality=np.ones(nv), bounds=Bounds(lo, hi))
            if r1.status == 0 and r2.status == 0 and round(r1.fun) == round(-r2.fun):
                bad.append((label, val))
        return bad

    def test_diagnostic_cases_of_the_fix_check(self):
        # K = 500 with exactly 4 referables below t0: the rate S(t0) and its interval must not reach the shared Table 1
        n_g = {2: 200, 3: 200, 4: 100}
        x0, y = {2: 4, 3: 0, 4: 0}, {2: 4, 3: 0, 4: 0}
        N, K, raw, b11, t1, f = self._shared(n_g, x0, y)
        self.assertEqual(raw[-1]['n_missed'], 4)                                    # raw stays exact
        self.assertEqual((t1['S_t0'], t1['S_t0_lo95'], t1['S_t0_lower1']), ('', '', ''))
        self.assertEqual([(r['grade'], r['n_missed']) for r in b11 if r['threshold'] == 't0'], [('2+3+4', '<11'), ('all', 'suppressed')])
        self.assertEqual(self._recoverable(n_g, x0, y, N, b11, t1), [])
        # counts 1, 1, 11 beside a total: both hidden cells equal 1 if the total is shown
        n_g = {2: 1, 3: 1, 4: 11}
        x0, y = {2: 0, 3: 0, 4: 0}, {2: 0, 3: 0, 4: 0}
        N, K, raw, b11, t1, f = self._shared(n_g, x0, y)
        self.assertEqual([(r['grade'], r['n_referable']) for r in b11 if r['threshold'] == 't0'], [('2+3+4', 13), ('all', 13)])   # collapsed
        self.assertEqual(t1['K_referable'], 13)
        self.assertEqual(self._recoverable(n_g, x0, y, N, b11, t1), [])
        # one hidden cell beside a shown total (5, 40, 30): the total and the other cells are withheld
        n_g = {2: 5, 3: 40, 4: 30}
        x0, y = {2: 4, 3: 20, 4: 12}, {2: 2, 3: 10, 4: 5}
        N, K, raw, b11, t1, f = self._shared(n_g, x0, y)
        row = {r['grade']: r for r in b11 if r['threshold'] == 't0'}
        self.assertEqual(sorted(row), ['2+3+4', 'all'])                              # 5 merged into 3, then 4 (x at tR = 5) merged too
        self.assertEqual((row['2+3+4']['n_referable'], row['all']['n_referable']), (75, 75))
        self.assertEqual(self._recoverable(n_g, x0, y, N, b11, t1), [])

    def test_property_no_hidden_count_exactly_recoverable(self):
        rng = np.random.default_rng(2026)
        choices = [0, 1, 2, 3, 5, 8, 10, 11, 12, 15, 25, 40]
        checked = 0
        for trial in range(120):
            n_g = {g: int(rng.choice(choices)) for g in (2, 3, 4)}
            if sum(n_g.values()) == 0:
                continue
            x0 = {g: int(rng.integers(0, n_g[g] + 1)) for g in n_g}
            if rng.random() < 0.4:                                                   # often near the small-number boundary
                x0 = {g: min(n_g[g], int(rng.choice([0, 1, 2, 4, 9, 10, 11, 12]))) for g in n_g}
            y = {g: int(rng.integers(0, x0[g] + 1)) for g in n_g}
            nonref = int(rng.choice([200, 200, 200, 5, 9]))                           # N - K in 1..10 withholds K as well
            N, K, raw, b11, t1, f = self._shared(n_g, x0, y, nonref)
            bad = self._recoverable(n_g, x0, y, N, b11, t1)
            self.assertEqual(bad, [], (n_g, x0, y, nonref))
            checked += 1
            for r in b11:                                                            # rule (2): every shown count is 0 or >= 11
                for col in ('n_referable', 'n_missed'):
                    v = r[col]
                    self.assertTrue(v in ('<11', 'suppressed') or v == 0 or v >= 11, (col, v))
            self.assertTrue(set(r) <= set(DS.ALLOW['bar11']) for r in b11)
        self.assertGreater(checked, 80)

    def test_collapse_first_labelled_merge(self):
        n_g, x0, y = {2: 40, 3: 40, 4: 5}, {2: 15, 3: 15, 4: 2}, {2: 11, 3: 11, 4: 0}
        N, K, raw, b11, t1, f = self._shared(n_g, x0, y)
        t0rows = {r['grade']: r for r in b11 if r['threshold'] == 't0'}
        self.assertEqual(sorted(t0rows), ['2', '3+4', 'all'])                      # grade 4 (5 patients) merged with grade 3
        self.assertEqual((t0rows['3+4']['n_referable'], t0rows['3+4']['n_missed'], t0rows['all']['n_referable']), (45, 17, 85))
        self.assertAlmostEqual(t0rows['3+4']['miss_share'], 17 / 45)                # share and interval recomputed on the merged cell
        lo, hi = E.cp_interval(17, 45)
        self.assertEqual((t0rows['3+4']['lo95'], t0rows['3+4']['hi95']), (lo, hi))
        self.assertEqual(t1['K_referable'], 85)                                     # collapsing avoided withholding K
        self.assertFalse(f.k_withheld)
        self.assertEqual(self._recoverable(n_g, x0, y, N, b11, t1), [])
        # grade 2 hidden merges with grade 3; grade 3 hidden merges with grade 4
        _, _, _, b2, _, _ = self._shared({2: 5, 3: 40, 4: 40}, {2: 0, 3: 0, 4: 0}, {2: 0, 3: 0, 4: 0})
        self.assertEqual(sorted({r['grade'] for r in b2}), ['2+3', '4', 'all'])
        _, _, _, b3, _, _ = self._shared({2: 40, 3: 5, 4: 40}, {2: 0, 3: 0, 4: 0}, {2: 0, 3: 0, 4: 0})
        self.assertEqual(sorted({r['grade'] for r in b3}), ['2', '3+4', 'all'])
        # still hidden after the merge (total K of 8): rule (3) withholds
        _, K8, _, b8, t8, f8 = self._shared({2: 3, 3: 3, 4: 2}, {2: 0, 3: 0, 4: 0}, {2: 0, 3: 0, 4: 0})
        self.assertEqual((t8['disclosure'], 'K_referable' in t8), (DS.LABEL, False))
        self.assertTrue(all(r['n_referable'] in ('<11', 'suppressed') and r['n_missed'] in ('<11', 'suppressed') for r in b8))

    def test_k_derived_backstop_and_inversion_of_nstar_and_vexact(self):
        rng = np.random.default_rng(99)
        recovered_raw = 0
        for trial in range(25):
            N = int(rng.integers(250, 400))
            nonref = int(rng.integers(1, 11))                                         # N - K in 1..10: K is withheld
            K = N - nonref
            f = DS.Facts(N, K, int(K * 0.05), 900.0)
            self.assertTrue(f.k_withheld)
            n_star = R.nstar(K / N)
            n = min(n_star, N // 2)
            vex = R.risks(N, K, int(K * 0.05), n, True)['V']
            cell = dict(cell_id='c', design='pooled_public', backbone='a', seed='0', fold='', stratum='mBRSET', N=N, K=K,
                        prevalence=K / N, n_star=n_star, n_report=n, below_nstar=False, K5_pass=True, S_t0=0.95, S_t0_cp_lo=.9,
                        S_t0_cp_hi=.99, S_t0_cp_lower1=.91, t_star=0.0, p_cert=0.9, delta_p1=5.0, delta_p1_uncond=4.0, delta_p2=3.0,
                        V_p1=0.03, V_p2=0.03, V_exact_p2=vex, k1_pass_p1='True', k1_pass_p2='True', k1_evaluable_p2='True')
            sh = DS.cell_row_shared(cell, f)
            for k in ('n_star', 'n_report', 'below_nstar', 'K5_pass', 'V_exact_p2', 'prevalence', 'S_t0', 't_star'):
                self.assertTrue(k not in sh or sh[k] == '', k)                         # nothing to invert in the shared copy
            self.assertEqual(sorted(sh), sorted(DS.IDS['summary_cells'] + ['disclosure']))     # D-S07-16: identifiers and the label only
            self.assertEqual(sh['disclosure'], DS.LABEL)
            # the attack on the EXACT values works (so the backstop is what protects): n*_s and V_exact pin K to a few values
            by_ns = [k for k in range(1, N) if R.nstar(k / N) == n_star]
            by_v = [k for k in range(1, N) if abs(R.risks(N, k, 0, n, True)['V'] - vex) < 1e-12]
            recovered_raw += int(len(set(by_ns) & set(by_v)) <= 2 and K in by_ns)
            # planning and C3e n lists keep only the fixed grid for a withheld stratum
            for nn in (n_star, 50, 150, 750):
                pr = DS.planning_row_shared(dict(cell_id='c', stratum='mBRSET', prevalence=K / N, plan_pi=.1, n_used=nn,
                                                 binomial_pcert=.5, replicate_pcert=.5, se=.01, within_3se=True, status='descriptive'), f)
                ce = DS.c3e_shared(dict(arm='patient', n=nn, p_cert=.5, V=.03, miss_share_P1=.1, referrals_per_1000=100.0,
                                        images_per_referable_patient=1.5, icc=.3, design_effect=1.2), f)
                self.assertTrue(pr is None and ce is None, nn)                           # no n list and no p_cert of a withheld stratum
            # the ledger drops every K-derived quantity for this stratum
            for q in ('k_ref', 'n_star', 'n_used', 'k5_pass', 'missed_per1000', 'extra_per1000', 'd_miss_p1_t0', 's_t0'):
                self.assertTrue(DS.ledger_withheld(q, f), q)
            for q in ('p_cert', 'delta_p1', 'v_p1', 'n_pat', 'pr', 'cr', 'k3_ratio', 'd_ref_p1_all'):
                self.assertTrue(DS.ledger_withheld(q, f), q)                              # D-S07-16: the p_cert exemption is gone
        self.assertGreater(recovered_raw, 20)                                         # the inversion attack is real on exact values
        # p_cert inversion (D-S07-16): on exact values p_cert at a fixed n narrows K to a few units; a withheld stratum shows no p_cert
        N, n = 400, 150
        narrowed = 0
        for K in range(60, 140, 7):
            pc = R.risks(N, K, 0, n, True)['p_cert']
            cands = [k for k in range(max(1, K - 40), min(N, K + 40)) if abs(R.risks(N, k, 0, n, True)['p_cert'] - pc) < 0.0051]
            narrowed += int(K in cands and len(cands) < 11)
        self.assertGreaterEqual(narrowed, 6)                                          # p_cert narrows K to under 11 values on exact data
        fw = DS.Facts(N, N - 6, 5, 900.0)
        for fn, rowd in ((DS.cell_row_shared, dict(cell_id='c', design='d', backbone='a', seed='0', fold='', stratum='mBRSET', N=N, K=N - 6,
                                                   p_cert=pc, delta_p1=1.0)),):
            self.assertNotIn('p_cert', fn(rowd, fw))


    def test_allowlist_drops_unknown_fields_and_rates_follow_derived_counts(self):
        row = dict(stratum='mBRSET', N_patients=500, K_referable=200, prevalence=0.4, images_per_patient=1.0, n_star=100,
                   n_star_above_pool=False, K5_pass=True, S_t0=0.97, S_t0_lo95=0.9, S_t0_hi95=0.99, S_t0_lower1=0.92,
                   ref_ties_at_t0=3, camera='h', country='x', grading_scheme='g', leakage_screen='l', ungradable=7,
                   both_camera_brset='', patient_id='LEAK', t_star=0.123)
        out = DS.table1_shared(row, DS.Facts(500, 200, 6, 700.0))                 # J = 6 missed referables: S(t0) withheld
        self.assertNotIn('patient_id', out)
        self.assertNotIn('t_star', out)
        self.assertEqual((out['S_t0'], out['S_t0_lo95'], out['ref_ties_at_t0'], out['ungradable']), ('', '', '<11', '<11'))
        self.assertEqual(out['K_referable'], 200)                                 # K itself is not hidden
        out2 = DS.table1_shared(row, DS.Facts(500, 200, 60, 700.0))               # J = 60, K - J = 140: S(t0) shown
        self.assertEqual(out2['S_t0'], 0.97)
        out3 = DS.table1_shared(row, DS.Facts(500, 495, 60, 700.0))               # N - K = 5: K, prevalence and n*_s withheld
        self.assertEqual((sorted(out3), out3['disclosure']), (sorted(DS.IDS['table1'] + ['disclosure']), DS.LABEL))   # whole stratum
        out4 = DS.table1_shared(row, DS.Facts(500, 200, 60, 4.0))                 # flagged count 2 at t0: q_t0 rate is withheld
        self.assertTrue(DS.Facts(500, 200, 60, 4.0).q_withheld)
        self.assertEqual(DS.count(5), '<11')
        self.assertEqual(DS.count(0), 0)
        self.assertEqual(DS.count(40, withheld=True), 'suppressed')
        k4 = dict(state='x', backbone_median_S_t0={'mBRSET': {'a': 0.9}, 'DeepDRiD': {'a': 0.9}}, any_cell_min_S_t0={'mBRSET': .8, 'DeepDRiD': .8},
                  share_cells_below_090={'mBRSET': .5})
        sh = DS.k4_shared(k4, {'mBRSET'})
        self.assertEqual((sorted(sh['backbone_median_S_t0']), sorted(sh['any_cell_min_S_t0'])), (['DeepDRiD'], ['DeepDRiD']))
        bb = DS.backbone_shared([dict(backbone='a', stratum='mBRSET', n_seeds=3, delta_p1_median=1, delta_p1_min=0, delta_p1_max=2,
                                      p_cert_median=1, p_cert_min=1, p_cert_max=1, S_t0_median=.9, S_t0_min=.8, S_t0_max=.95, extra='x')],
                                {('a', 'mBRSET'): True})[0]
        self.assertEqual((bb['S_t0_median'], bb['S_t0_min'], bb['delta_p1_median']), ('', '', 1))
        self.assertNotIn('extra', bb)

    def test_ledger_withholds_k_derived_rows_of_a_small_stratum(self):
        import engine_run
        import engine_ledger as EL
        d = _bank_frame(n_per=300)
        old = (EB.OTHER_B, EB.OTHER_M_INNER, EB.PRIMARY_B, EB.PRIMARY_M_INNER, ET.C3D_REPS, EB.POINT_M)
        EB.OTHER_B, EB.OTHER_M_INNER, EB.PRIMARY_B, EB.PRIMARY_M_INNER, ET.C3D_REPS, EB.POINT_M = 3, 20, 3, 20, 15, 600
        try:
            with tempfile.TemporaryDirectory() as td:
                fx, root, man, rows = _cells_root(td, [CELL_D2], [('D2-a-s1', 'pooled_public', '', 1.5)])
                pq = os.path.join(td, 'scores.parquet')
                d.to_parquet(pq)
                scf = os.path.join(td, 'sc.csv')
                open(scf, 'w').write('x')
                fx._write_man(root, man, rows[0], scrow=False, extra_lines=['STRATACOUNTS D2-a-s1 ' + S.sha_file(scf)])
                outr = os.path.join(td, 'runs')
                final = engine_run.run_pipeline(root, 'D2-a-s1', pq, None, scf, outr, log=lambda m: None)
                before, _ = EL.build_rows(root, outr, None, 'v')
                kb = {r['key'] for r in before}
                self.assertTrue(any(k.startswith('k_ref.mbrset.') for k in kb))
                self.assertTrue(any(k.startswith('s_t0.mbrset.') for k in kb))
                rj = os.path.join(final, 'run.json')
                run = json.load(open(rj))
                for pop in run['populations']:
                    if pop['stratum'] == 'mBRSET' and pop['aggregator'] == 'max':
                        pop['J'] = 4                                           # tampered synthetic: 4 referables below t0
                json.dump(run, open(rj, 'w'))
                after, skipped = EL.build_rows(root, outr, None, 'v')
                ka = {r['key'] for r in after}
                self.assertFalse(any(k.startswith('s_t0.mbrset.') for k in ka))           # S(t0) and its aggregates withheld
                self.assertTrue(any(k.startswith('k_ref.mbrset.') for k in ka))           # K itself is still a shown count
                self.assertTrue(any(k.startswith('s_t0.deepdrid.') for k in ka))          # other strata unaffected
                self.assertTrue(any('D-S07-14' in x for x in skipped))
                for pop in run['populations']:
                    if pop['stratum'] == 'mBRSET' and pop['aggregator'] == 'max':
                        pop['K'] = 8
                json.dump(run, open(rj, 'w'))
                after2, _ = EL.build_rows(root, outr, None, 'v')
                ka2 = {r['key'] for r in after2}
                for q in ('k_ref', 'n_star', 's_t0', 'missed_per1000', 'extra_per1000', 'd_miss_p1_t0'):
                    self.assertFalse(any(k.startswith(q + '.mbrset.') for k in ka2), q)
                self.assertFalse(any(k.startswith(q + '.mbrset.') for k in ka2 for q in ('n_pat', 'p_cert', 'delta_p1', 'v_p2', 'pr', 'cr')))
                self.assertTrue(any(k.startswith('withheld.mbrset.') for k in ka2))      # only the label row remains (D-S07-16)
                self.assertTrue(any(k.startswith('delta_p1.deepdrid.') for k in ka2))
                self.assertEqual([r['value'] for r in after2 if r['key'].startswith('withheld.mbrset.')], [DS.LABEL])
                self.assertFalse(any('mbrset' in k and k.split('.')[0] in ('delta_p1', 'p_cert', 's_t0', 'k4_min_s_t0') for k in ka2))
                # D-S07-17: the verdicts are computed from ALL strata and shown with a note; no per-stratum value of the withheld stratum
                rows2 = {r['key']: r for r in after2}
                sm = engine_run.SM.summarize(root, outr, os.path.join(td, 'sm'))
                self.assertNotEqual(sm['K4']['state'], DS.LABEL)
                self.assertNotEqual(sm['K5']['verdict'], DS.LABEL)
                self.assertEqual(sm['K4']['note'], '1 of 4 strata withheld for disclosure (OI-017)')
                self.assertEqual(sm['K5']['note'], sm['K4']['note'])
                self.assertEqual(sm['K1']['note'], sm['K4']['note'])
                self.assertNotIn('mBRSET', sm['K4']['backbone_median_S_t0'])
                self.assertNotIn('mBRSET', sm['K4']['any_cell_min_S_t0'])
                self.assertIn('DeepDRiD', sm['K4']['any_cell_min_S_t0'])
                self.assertEqual(sm['whole_stratum_withheld'], {'mBRSET': DS.LABEL})
                self.assertNotIn('mBRSET', sm['delta_p1_ge_10_share_of_d2_cells_at_nstar'])           # FC6-01
                self.assertIn('DeepDRiD', sm['delta_p1_ge_10_share_of_d2_cells_at_nstar'])
                k4row = rows2['k4_state.all.d2.all.summary.all']
                self.assertEqual(int(k4row['value']), EL.K4_CODE[sm['K4']['state']])
                self.assertIn('1 of 4 strata withheld for disclosure (OI-017)', k4row['description'])
                self.assertIn('1 of 4 strata withheld for disclosure (OI-017)', rows2['k5_pass.all.d2.all.summary.all']['description'])
                self.assertFalse(any(k.startswith('k4_min_s_t0.mbrset.') or k.startswith('k4_share_below_090.mbrset.') for k in ka2))
        finally:
            EB.OTHER_B, EB.OTHER_M_INNER, EB.PRIMARY_B, EB.PRIMARY_M_INNER, ET.C3D_REPS, EB.POINT_M = old


if __name__ == '__main__':
    unittest.main(verbosity=2)
