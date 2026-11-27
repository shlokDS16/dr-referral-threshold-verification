"""X-28 (post hoc, open data): image-level versus patient-maximum calibration in the DeepDRiD-source graders (deepdrid_src runs).
Same select patients, frozen t0 formula; evaluation on internal_test patients with the patient-maximum decision.
Gate: no patient in both splits. Paper B (analysis, src, runs, tables, paper) is scanned for 'deepdrid_src' before use."""
import sys, os, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s21common as C
import numpy as np
import pandas as pd
import make_t0 as MT

NAME = 's21-x28-unit'
B = 2000
COLS = ['dataset', 'patient_id', 'image_id', 'split_role', 'run_id', 'train_excluded', 'icdr_grade', 'gradable', 'logit_k2']
MEAS = (('s_img', 3, 'probability', 'patient sensitivity, threshold set on images'),
        ('s_pat', 3, 'probability', 'patient sensitivity, threshold set on patient maxima'),
        ('ds', 3, 'probability', 'sensitivity difference, patient-maximum minus image threshold'),
        ('q_img', 0, 'referrals per 1,000 screened', 'patients referred per 1,000, image threshold'),
        ('q_pat', 0, 'referrals per 1,000 screened', 'patients referred per 1,000, patient-maximum threshold'),
        ('dq', 0, 'referrals per 1,000 screened', 'referral difference, patient-maximum minus image threshold'))


def paperb_hits():
    hits = []
    for sub in ('analysis', 'src', 'runs', 'tables', 'paper'):
        for dp, _, files in os.walk(os.path.join(C.FAM, 'paperB', sub)):
            for f in files:
                if os.path.splitext(f)[1].lower() in ('.py', '.csv', '.json', '.md', '.tex', '.txt', '.log', '.yaml', '.yml'):
                    p = os.path.join(dp, f)
                    with open(p, 'rb') as fh:
                        if b'deepdrid_src' in fh.read():
                            hits.append(os.path.relpath(p, C.FAM))
    return hits


def main():
    run = C.Run(NAME)
    hits = paperb_hits()
    run.log('paperB files mentioning deepdrid_src: %d' % len(hits))
    if hits:
        run.write_json('paperb_hits.json', hits)
        run.close(__file__, passed=False)
        raise SystemExit('Paper B refers to deepdrid_src: stop and tell the lead')
    files = sorted(glob.glob(os.path.join(C.SB, 'scores', '*__deepdrid_src.parquet')))
    out, ids_eval, boot_idx = [], None, None
    for f in files:
        bb = os.path.basename(f).split('__')[0]
        d = pd.read_parquet(f, columns=COLS)
        d = d[(d['dataset'] == 'deepdrid') & d['split_role'].isin(['select', 'internal_test'])]
        for rid, g in d.groupby('run_id', sort=True):
            both = set(g.loc[g['split_role'] == 'select', 'patient_id']) & set(g.loc[g['split_role'] == 'internal_test', 'patient_id'])
            if both:
                run.log('patient in both splits: stop')
                run.close(__file__, files, passed=False)
                raise SystemExit(1)
            g = g[(~g['train_excluded'].astype(bool)) & g['icdr_grade'].notna() & g['gradable'].astype(bool)]
            sel, ev = g[g['split_role'] == 'select'], g[g['split_role'] == 'internal_test']
            t_img = MT.t0_from_values(sel.loc[sel['icdr_grade'] >= 2, 'logit_k2'].to_numpy())[0]
            ps = sel.groupby('patient_id').agg(sc=('logit_k2', 'max'), mg=('icdr_grade', 'max'))
            t_pat = MT.t0_from_values(ps.loc[ps['mg'] >= 2, 'sc'].to_numpy())[0]
            pe = ev.groupby('patient_id').agg(sc=('logit_k2', 'max'), mg=('icdr_grade', 'max')).sort_index()
            if ids_eval is None:
                ids_eval = list(pe.index)
                N = len(ids_eval)
                boot_idx = np.random.default_rng(np.random.SeedSequence([20261127, 28])).integers(0, N, (B, N))
            assert list(pe.index) == ids_eval, 'evaluation patients differ between runs'
            x, y = pe['sc'].to_numpy(), (pe['mg'] >= 2).to_numpy()
            ai, ap = x >= t_img, x >= t_pat
            xb_y = y[boot_idx]
            den = xb_y.sum(1)
            assert (den > 0).all()
            val = dict(s_img=ai[y].mean(), s_pat=ap[y].mean(), q_img=1000 * ai.mean(), q_pat=1000 * ap.mean())
            val['ds'] = val['s_pat'] - val['s_img']
            val['dq'] = val['q_pat'] - val['q_img']
            bsv = dict(s_img=(ai[boot_idx] & xb_y).sum(1) / den, s_pat=(ap[boot_idx] & xb_y).sum(1) / den,
                       q_img=1000 * ai[boot_idx].mean(1), q_pat=1000 * ap[boot_idx].mean(1))
            bsv['ds'] = bsv['s_pat'] - bsv['s_img']
            bsv['dq'] = bsv['q_pat'] - bsv['q_img']
            out.append(dict(backbone=bb, run_id=rid, t_img=t_img, t_pat=t_pat, K_sel_img=int((sel['icdr_grade'] >= 2).sum()),
                            K_sel_pat=int((ps['mg'] >= 2).sum()), N_eval=len(pe), K_eval=int(y.sum()), val=val, boot=bsv))
    pm = '95% percentile of the seed median, patient bootstrap B=2000'
    rows = []
    bbs = [b for b in C.BACKBONES if any(o['backbone'] == b for o in out)]
    for bb in bbs:
        v = [o for o in out if o['backbone'] == bb]
        for key, rnd, unit, what in MEAS:
            a = [float(o['val'][key]) for o in v]
            rows.append(C.row('expl.s21.x28.%s.%s' % (key, bb), float(np.median(a)), NAME, 'X-28', what + ', seed median [range]', rnd,
                              unit, lo=min(a), hi=max(a), method='seed range [min, max]', backbone=bb, seed='median'))
            m = np.median(np.stack([o['boot'][key] for o in v]), axis=0)
            lo, hi = np.percentile(m, [2.5, 97.5])
            rows.append(C.row('expl.s21.x28.boot.%s.%s' % (key, bb), float(np.median(a)), NAME, 'X-28', what + ', seed median [bootstrap]',
                              rnd, unit, lo=lo, hi=hi, method=pm, backbone=bb, seed='median'))
    ds = [float(o['val']['ds']) for o in out]
    dq = [float(o['val']['dq']) for o in out]
    f0 = out[0]
    for key, val, rnd, unit, what in (
            ('n_runs', len(out), 0, 'runs', 'DeepDRiD-source runs'),
            ('n_runs_ds_pos', sum(a > 1e-12 for a in ds), 0, 'runs', 'runs where the patient-maximum threshold gave higher sensitivity'),
            ('n_runs_ds_neg', sum(a < -1e-12 for a in ds), 0, 'runs', 'runs where it gave lower sensitivity'),
            ('n_runs_ds_zero', sum(abs(a) <= 1e-12 for a in ds), 0, 'runs', 'runs with equal sensitivity'),
            ('n_runs_dq_pos', sum(a > 1e-9 for a in dq), 0, 'runs', 'runs where it referred more patients'),
            ('n_runs_dq_neg', sum(a < -1e-9 for a in dq), 0, 'runs', 'runs where it referred fewer patients'),
            ('n_runs_dq_zero', sum(abs(a) <= 1e-9 for a in dq), 0, 'runs', 'runs with equal referrals'),
            ('n_cal_ref_images', f0['K_sel_img'], 0, 'images', 'referable calibration images'),
            ('n_cal_ref_patients', f0['K_sel_pat'], 0, 'patients', 'referable calibration patients'),
            ('n_eval_patients', f0['N_eval'], 0, 'patients', 'evaluation patients'),
            ('n_eval_ref_patients', f0['K_eval'], 0, 'patients', 'referable evaluation patients')):
        rows.append(C.row('expl.s21.x28.%s' % key, val, NAME, 'X-28', what + ' (open data)', rnd, unit))
    assert len({(o['K_sel_img'], o['K_sel_pat'], o['N_eval'], o['K_eval']) for o in out}) == 1
    import csv
    with open(os.path.join(run.dir, 'open_runs.csv'), 'w', newline='') as fh:
        w = csv.writer(fh, lineterminator='\n')
        w.writerow(['run_id', 'backbone', 't_img', 't_pat'] + [m[0] for m in MEAS])
        for o in out:
            w.writerow([o['run_id'], o['backbone'], o['t_img'], o['t_pat']] + [o['val'][m[0]] for m in MEAS])
    run.close(__file__, files, extra=dict(paperB_deepdrid_src_hits=0), rows=rows)


if __name__ == '__main__':
    main()
