r"""FR-A-S13 exploratory analyses X-20..X-24 (research\plan\EXPLORATORY.md; ML_AUDIT_MLs12 M01, M02, M05, M06).
Frozen D2 scores only; trains nothing; replaces no frozen row. Rules reused from the frozen code: source filter and t0 rule from
analysis\p3\make_t0.py (t0_from_values), patient tables from analysis\p3\strata_counts.py (assign_strata, patient max), refer if
score >= threshold.

Outputs: runs\p5-expl-mlaudit\raw.csv (local only, git-ignored: exact values for every stratum) and
tables\summary_exploratory.csv (shared): open-data values in full; credentialed (BRSET, mBRSET) changes only as a band of the
seed median (OI-017/OI-022), value column blank.
Usage: python analysis\p5\expl_mlaudit.py   (about 5-10 CPU minutes)"""
import csv, os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
FAM = os.path.dirname(ROOT)
sys.path.insert(0, os.path.join(ROOT, 'analysis', 'p3'))
import make_t0 as MT          # noqa: E402
import strata_counts as SC    # noqa: E402

SB = os.path.join(FAM, 'shared', 'scorebank')
BACKBONES = ('convnext_tiny', 'effv2s', 'dinov2_vitb14', 'retfound')
CRED = ('BRSET-Canon', 'BRSET-Nikon', 'mBRSET')
COLS = ['dataset', 'image_id', 'patient_id', 'camera', 'icdr_grade', 'gradable', 'has_label', 'train_excluded', 'split_role',
        'logit_k2', 'run_id', 'oof', 'fold']
OUT_RAW = os.path.join(ROOT, 'runs', 'p5-expl-mlaudit')
TAUS_SRC = (0.90, 0.85)
TAUS_TGT = (0.95, 0.90, 0.85)
RS = (0.05, 0.10, 0.20)


def load(bb):
    a = pd.read_parquet(os.path.join(SB, 'scores', f'{bb}__pooled_public.parquet'), columns=COLS)
    b = pd.read_parquet(os.path.join(SB, 'data_restricted', 'scores', f'{bb}__pooled_public.parquet'), columns=COLS)
    d = pd.concat([a, b], ignore_index=True)
    d['image_id'] = d['image_id'].astype(str)
    return d


def src_rows(g, role, datasets):
    s = g[(g['split_role'] == role) & g['dataset'].isin(datasets)]
    return s[(~s['train_excluded'].astype(bool)) & s['icdr_grade'].notna() & s['gradable'].astype(bool) &
             s['has_label'].astype(bool)]


def t0_of(s):
    return MT.t0_from_values(s.loc[s['icdr_grade'] >= 2, 'logit_k2'].to_numpy())[0]


def sens_ref(pt, t):
    x, y = pt['score_max'].to_numpy(), pt['referable'].to_numpy(bool)
    return float(np.mean(x[y] >= t)), float(np.mean(x >= t))


def auc(x, y):
    from scipy.stats import rankdata
    r = rankdata(x)
    n1, n0 = y.sum(), (~y).sum()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def smd(a, b):
    sp = np.sqrt((np.var(a, ddof=1) + np.var(b, ddof=1)) / 2)
    return float((np.mean(b) - np.mean(a)) / sp)


def pairs():
    p = pd.read_csv(os.path.join(SB, 'dup', 'dup_pairs_open.csv'), low_memory=False, dtype={'id_a': str, 'id_b': str})
    p2 = p.rename(columns={c: c[:-1] + ('b' if c.endswith('a') else 'a') for c in p.columns if c.endswith(('_a', '_b'))})
    return pd.concat([p, p2], ignore_index=True)   # both orientations: a is the image of interest, b its partner


def main():
    os.makedirs(OUT_RAW, exist_ok=True)
    P = pairs()
    srcset = ('ddr', 'aptos2019')
    # X-20: source select images with a train partner at SSIM >= tau
    sp = P[P['ds_a'].isin(srcset) & (P['split_a'] == 'valid') & P['ds_b'].isin(srcset) & (P['split_b'] == 'train')]
    drop_src = {tau: set(zip(sp.loc[sp['ssim'] >= tau, 'ds_a'], sp.loc[sp['ssim'] >= tau, 'id_a'])) for tau in TAUS_SRC}
    # X-21: DeepDRiD images with a DDR/APTOS train or valid partner at SSIM >= tau
    tp = P[(P['ds_a'] == 'deepdrid') & P['ds_b'].isin(srcset) & P['split_b'].isin(['train', 'valid'])]
    drop_dd = {tau: set(tp.loc[tp['ssim'] >= tau, 'id_a']) for tau in TAUS_TGT}
    raw = []

    def put(key, bb, run, stratum, value, note=''):
        raw.append(dict(key=key, backbone=bb, run_id=run, stratum=stratum, value=value, note=note))

    rng = np.random.default_rng(np.random.SeedSequence([2026, 11, 26, 13]))
    for bb in BACKBONES:
        d = load(bb)
        for run in sorted(d['run_id'].unique()):
            g = d[d['run_id'] == run]
            sel = src_rows(g, 'select', srcset)
            t0 = t0_of(sel)
            put('t0_frozen_recomputed', bb, run, 'source', t0)
            pt, _ = SC.assign_strata(g[g['dataset'].isin(['deepdrid', 'brset', 'mbrset'])])
            base = {s: sens_ref(q, t0) for s, q in pt.groupby('stratum')}
            for s, (S, R) in base.items():
                put('S_t0', bb, run, s, S); put('refrate_t0', bb, run, s, R)
                put('N', bb, run, s, int((pt['stratum'] == s).sum()))
                put('K', bb, run, s, int(pt.loc[pt['stratum'] == s, 'referable'].sum()))
            # X-20
            for tau in TAUS_SRC:
                keep = ~pd.Series(list(zip(sel['dataset'], sel['image_id'])), index=sel.index).isin(drop_src[tau])
                s2 = sel[keep]
                t1 = t0_of(s2)
                put(f'x20.n_select_dropped.tau{tau:.2f}', bb, run, 'source', int((~keep).sum()))
                put(f'x20.n_select_ref_dropped.tau{tau:.2f}', bb, run, 'source', int(((~keep) & (sel['icdr_grade'] >= 2)).sum()))
                put(f'x20.dt0.tau{tau:.2f}', bb, run, 'source', t1 - t0)
                for s, q in pt.groupby('stratum'):
                    S, R = sens_ref(q, t1)
                    put(f'x20.dS.tau{tau:.2f}', bb, run, s, S - base[s][0]); put(f'x20.dR.tau{tau:.2f}', bb, run, s, R - base[s][1])
            # X-21 (DeepDRiD, open)
            dd = g[g['dataset'] == 'deepdrid']
            ptd = pt[pt['stratum'] == 'DeepDRiD']
            put('x21.auc.base', bb, run, 'DeepDRiD', auc(ptd['score_max'].to_numpy(), ptd['referable'].to_numpy(bool)))
            for tau in TAUS_TGT:
                bad = set(dd.loc[dd['image_id'].isin(drop_dd[tau]), 'patient_id'])
                q = ptd[~ptd['patient_id'].isin(bad)]
                S, R = sens_ref(q, t0)
                put(f'x21.n_patients_removed.tau{tau:.2f}', bb, run, 'DeepDRiD', int(len(ptd) - len(q)))
                put(f'x21.n_ref_patients_removed.tau{tau:.2f}', bb, run, 'DeepDRiD', int(ptd['referable'].sum() - q['referable'].sum()))
                put(f'x21.dS.tau{tau:.2f}', bb, run, 'DeepDRiD', S - base['DeepDRiD'][0])
                put(f'x21.dR.tau{tau:.2f}', bb, run, 'DeepDRiD', R - base['DeepDRiD'][1])
                put(f'x21.dauc.tau{tau:.2f}', bb, run, 'DeepDRiD',
                    auc(q['score_max'].to_numpy(), q['referable'].to_numpy(bool)) - auc(ptd['score_max'].to_numpy(), ptd['referable'].to_numpy(bool)))
            # X-22 (M05)
            it = src_rows(g, 'internal_test', ('ddr', 'aptos2019', 'idrid'))
            xr = it.loc[it['icdr_grade'] >= 2, 'logit_k2'].to_numpy()
            put('x22.S_internaltest_at_t0', bb, run, 'source', float(np.mean(xr >= t0)))
            put('x22.S_select_at_t0', bb, run, 'source', float(np.mean(sel.loc[sel['icdr_grade'] >= 2, 'logit_k2'].to_numpy() >= t0)))
            for ds_ in ('ddr', 'aptos2019', 'idrid'):
                for role, frame in (('internaltest', it), ('select', sel)):
                    xs = frame.loc[(frame['dataset'] == ds_) & (frame['icdr_grade'] >= 2), 'logit_k2'].to_numpy()
                    if len(xs):
                        put(f'x22.S_{role}_at_t0.by_dataset', bb, run, f'source_{ds_}', float(np.mean(xs >= t0)))
                        put(f'x22.n_ref_{role}.by_dataset', bb, run, f'source_{ds_}', int(len(xs)))
            t_it = t0_of(it)
            put('x22.dt0_internaltest', bb, run, 'source', t_it - t0)
            for s, q in pt.groupby('stratum'):
                S, R = sens_ref(q, t_it)
                put('x22.dS', bb, run, s, S - base[s][0]); put('x22.dR', bb, run, s, R - base[s][1])
            # X-23 (M01): image-level SMD, target stratum vs source select
            img = g[g['dataset'].isin(['deepdrid', 'brset', 'mbrset']) & (~g['train_excluded'].astype(bool)) & g['icdr_grade'].notna()].copy()
            img['stratum'] = np.where(img['dataset'] == 'deepdrid', 'DeepDRiD', np.where(img['dataset'] == 'mbrset', 'mBRSET',
                                      img['camera'].map(SC.CAM)))
            for lab, f in (('g0', lambda x: x == 0), ('ref', lambda x: x >= 2)):
                a = sel.loc[f(sel['icdr_grade']), 'logit_k2'].to_numpy()
                for s, q in img[img['stratum'].notna()].groupby('stratum'):
                    b = q.loc[f(q['icdr_grade']), 'logit_k2'].to_numpy()
                    put(f'x23.smd.{lab}', bb, run, s, smd(a, b) if len(b) > 1 else float('nan'))
            # X-24 (M02, DeepDRiD open)
            ddi = dd[(~dd['train_excluded'].astype(bool)) & dd['icdr_grade'].notna()]
            pid = ddi['patient_id'].to_numpy(); gr = ddi['icdr_grade'].to_numpy(); sc = ddi['logit_k2'].to_numpy()
            codes, inv = np.unique(pid, return_inverse=True)
            smax = np.full(len(codes), -np.inf); np.maximum.at(smax, inv, sc)
            for r in RS:
                out = []
                for _ in range(200):
                    g2 = gr.copy(); flip = np.isin(gr, (1, 2)) & (rng.random(len(gr)) < r)
                    g2[flip] = 3 - g2[flip]
                    ref = np.zeros(len(codes), bool); np.logical_or.at(ref, inv, g2 >= 2)
                    out.append(np.mean(smax[ref] >= t0))
                put(f'x24.dS.r{r:.2f}', bb, run, 'DeepDRiD', float(np.mean(out)) - base['DeepDRiD'][0])
        print(bb, 'done', flush=True)
    raw_df = pd.DataFrame(raw)
    raw_df.to_csv(os.path.join(OUT_RAW, 'raw.csv'), index=False)
    write_shared(raw_df)


def band(v):
    if v == 0:
        return '0'
    a, sgn = abs(v), ('+' if v > 0 else '-')
    return sgn + ('<0.01' if a < 0.01 else '0.01-0.03' if a <= 0.03 else '>0.03')


SKIP = ('S_t0', 'refrate_t0', 'N', 'K', 't0_frozen_recomputed')   # levels: already in the frozen ledger, not repeated here


def write_shared(raw):
    hdr = open(os.path.join(ROOT, 'tables', 'summary.csv'), encoding='utf8').readline().strip().split(',')
    rows = []
    for (key, bb, st), g in raw.groupby(['key', 'backbone', 'stratum']):
        if key in SKIP or (key.startswith('x2') and '.n_' in key and st in CRED):
            continue
        v = g['value'].astype(float).to_numpy()
        med, lo, hi = float(np.median(v)), float(np.min(v)), float(np.max(v))
        cred = st in CRED and not key.startswith('x23')
        r = {h: '' for h in hdr}
        r.update(key=f'expl.{key}.{st.lower().replace("-", "_")}.d2.{bb}', status='exploratory', label='exploratory',
                 family_id='F-EXPL-S13', cohort=st, design='pooled_public', backbone=bb, seed='median', aggregator='max',
                 unit='difference' if '.d' in key else 'value', source_file='runs/p5-expl-mlaudit/raw.csv',
                 estimand_version='EXPLORATORY X-20..X-24 (FR-A-S13)', data_year='exploratory', rounding='3',
                 description=('seed median, band only (OI-017/OI-022): ' + band(round(med, 6))) if cred else
                 f'seed median over {len(v)} seeds; ci columns hold seed min and max (not an interval)')
        if not cred:
            r.update(value=f'{med:.4f}', ci_low=f'{lo:.4f}', ci_high=f'{hi:.4f}', interval_method='seed_range')
        rows.append(r)
    with open(os.path.join(ROOT, 'tables', 'summary_exploratory.csv'), 'w', newline='', encoding='utf8') as f:
        w = csv.DictWriter(f, fieldnames=hdr); w.writeheader(); w.writerows(rows)
    print('shared rows', len(rows))


if __name__ == '__main__':
    main()
