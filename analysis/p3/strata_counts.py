"""Stratum patient counts, K5 check and n*_s (PREREG_P3.md s.2, s.6, s.7). v0.3.
THIS SCRIPT READS TARGET LABELS: it is the first CONFIRMATORY read of a target label for a cell (the pilot read target labels
exploratorily; PREREG_P3.md s.2). It refuses to run unless FREEZE_MANIFEST.md carries, as parsed rows, the sha256 of
PREREG_P3.md, CELLS_DECLARED.csv, T0_VALUES.csv, make_t0.py, risk_exact.py and this file, AND a committed t0 row for the cell
(T0ROW <cell_id> <row_sha256>), and the t0 row it finds in T0_VALUES.csv or T0_LATE.csv re-hashes to that digest.
Manifest line formats (one per line, whitespace separated):  FILE <relative path> <sha256>   |   T0ROW <cell_id> <row_sha256>
Strata: DeepDRiD ('deepdrid'), BRSET Canon and Nikon (camera 'Canon CR', 'NIKON NF5050'), mBRSET ('mbrset').
Included images: icdr_grade not NA and train_excluded False. Patient referable = any included image grade >= 2.
BRSET patients with included images on both cameras: assigned to the camera with the majority of their included images, ties to
Canon; the patient's label uses only the assigned camera's images (count printed as 'fewer than 11' when < 11).
D4 cell: the BRSET population is the cell's out-of-fold patients (oof True, fold == cell fold); DeepDRiD and mBRSET are full strata.
K5 per stratum: expected referable count in the largest draw, K * floor(N/2) / N >= 60. BRSET passes if at least one camera stratum passes.
n*_s > floor(N/2): flagged 'n_star_above_pool'; the paper then reports Delta at floor(N/2) (PREREG_P3.md s.2).
"""
import sys, os, csv, hashlib, argparse
sys.path.append(r"<HOME>\AppData\Roaming\Python\Python314\site-packages")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from risk_exact import nstar
import make_t0

CAM = {'Canon CR': 'BRSET-Canon', 'NIKON NF5050': 'BRSET-Nikon'}
REQUIRED_FILES = ['research/prereg/PREREG_P3.md', 'research/prereg/CELLS_DECLARED.csv', 'research/prereg/T0_VALUES.csv',
                  'analysis/p3/make_t0.py', 'analysis/p3/risk_exact.py', 'analysis/p3/strata_counts.py']


def assign_strata(d, fold=None):
    """d: image rows (dataset, patient_id, camera, icdr_grade, train_excluded, logit_k2, oof, fold). fold given: D4 cell, BRSET
    rows restricted to the out-of-fold rows of that fold. Returns the patient table and the number of both-camera patients."""
    d = d[(~d['train_excluded']) & d['icdr_grade'].notna()].copy()
    if fold is not None:
        d = d[(d['dataset'] != 'brset') | (d['oof'] & (d['fold'] == int(fold)))]
    d['stratum'] = None
    d.loc[d['dataset'] == 'deepdrid', 'stratum'] = 'DeepDRiD'
    d.loc[d['dataset'] == 'mbrset', 'stratum'] = 'mBRSET'
    b = d['dataset'] == 'brset'
    d.loc[b, 'stratum'] = d.loc[b, 'camera'].map(CAM)
    d = d[d['stratum'].notna()]
    n_both = 0
    br = d[d['dataset'] == 'brset']
    if len(br):
        cnt = br.groupby(['patient_id', 'stratum']).size().unstack(fill_value=0)
        for col in ('BRSET-Canon', 'BRSET-Nikon'):
            if col not in cnt:
                cnt[col] = 0
        both = cnt[(cnt['BRSET-Canon'] > 0) & (cnt['BRSET-Nikon'] > 0)]
        n_both = len(both)
        keep = np.where(both['BRSET-Nikon'] > both['BRSET-Canon'], 'BRSET-Nikon', 'BRSET-Canon')  # ties to Canon
        amap = dict(zip(both.index, keep))
        drop = br['patient_id'].isin(amap) & (br['stratum'] != br['patient_id'].map(amap))
        d = d.drop(br.index[drop.to_numpy()])
    g = d.groupby(['stratum', 'dataset', 'patient_id'])
    pt = g.agg(referable=('icdr_grade', lambda s: bool((s >= 2).any())), score_max=('logit_k2', 'max'),
               score_mean=('logit_k2', 'mean'), n_images=('icdr_grade', 'size')).reset_index()
    return pt, n_both


def counts(pt):
    rows = []
    for s, g in pt.groupby('stratum'):
        N, K = len(g), int(g['referable'].sum())
        half = N // 2
        pi = K / N
        ns = nstar(pi) if 0 < pi < 1 else None
        rows.append(dict(stratum=s, N_patients=N, K_referable=K, prevalence=pi, images_per_patient=g['n_images'].mean(),
                         pool_floor_half=half, expected_referable_in_pool=K * half / N, K5_pass=bool(K * half / N >= 60),
                         n_star='' if ns is None else ns, n_star_above_pool='' if ns is None else bool(ns > half)))
    return rows


def k5_cohorts(rows):
    """Cohort-level K5: DeepDRiD, mBRSET by their stratum; BRSET passes if at least one camera stratum passes."""
    ok = {r['stratum']: r['K5_pass'] for r in rows}
    return {'DeepDRiD': ok.get('DeepDRiD', False), 'mBRSET': ok.get('mBRSET', False),
            'BRSET': bool(ok.get('BRSET-Canon', False) or ok.get('BRSET-Nikon', False))}


def both_text(n):
    return 'fewer than 11' if n < 11 else str(n)


def parse_manifest(path):
    files, t0rows = {}, {}
    with open(path) as fh:
        for line in fh:
            t = line.split()
            if len(t) == 3 and t[0] == 'FILE':
                files[t[1].replace('\\', '/')] = t[2]
            elif len(t) == 3 and t[0] == 'T0ROW':
                t0rows[t[1]] = t[2]
    return files, t0rows


def sha_file(p):
    with open(p, 'rb') as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def check_freeze(manifest_path, root, cell_id, t0_files):
    """Refuse unless every required file hash and the cell's committed t0 row digest are manifest rows and match."""
    files, t0rows = parse_manifest(manifest_path)
    for rel in REQUIRED_FILES:
        if rel not in files:
            raise PermissionError('not a FILE row in FREEZE_MANIFEST: %s' % rel)
        if sha_file(os.path.join(root, rel)) != files[rel]:
            raise PermissionError('hash mismatch: %s' % rel)
    if cell_id not in t0rows:
        raise PermissionError('no committed t0 row (T0ROW) for cell %s' % cell_id)
    found = None
    for tf in t0_files:
        if os.path.exists(tf):
            with open(tf, newline='') as fh:
                for r in csv.DictReader(fh):
                    if r['cell_id'] == cell_id:
                        found = r
    if found is None:
        raise PermissionError('no t0 row for cell %s in %s' % (cell_id, t0_files))
    if make_t0.row_hash(found) != found['row_sha256'] or found['row_sha256'] != t0rows[cell_id]:
        raise PermissionError('t0 row for %s does not match its committed digest' % cell_id)
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cell', required=True)
    ap.add_argument('--root', required=True, help='paperA folder')
    ap.add_argument('--scores', required=True)
    ap.add_argument('--restricted')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    root = os.path.abspath(a.root)
    pre = os.path.join(root, 'research', 'prereg')
    check_freeze(os.path.join(pre, 'FREEZE_MANIFEST.md'), root, a.cell,
                 [os.path.join(pre, 'T0_VALUES.csv'), os.path.join(pre, 'T0_LATE.csv')])
    with open(os.path.join(pre, 'CELLS_DECLARED.csv'), newline='') as fh:
        c = [x for x in csv.DictReader(fh) if x['cell_id'] == a.cell][0]
    rid = os.path.basename(c['source_run_dir'].replace('\\', '/'))
    cols = ['dataset', 'patient_id', 'camera', 'icdr_grade', 'train_excluded', 'logit_k2', 'run_id', 'oof', 'fold']
    frames = [pd.read_parquet(a.scores, columns=cols)]
    if a.restricted:
        frames.append(pd.read_parquet(a.restricted, columns=cols))
    d = pd.concat([f[f['run_id'] == rid] for f in frames])
    fold = c['fold'] if c['design'] == 'brset_src_cv' else None
    pt, n_both = assign_strata(d, fold)
    rows = counts(pt)
    for r in rows:
        r['cell_id'] = a.cell
    with open(a.out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    print('both-camera BRSET patients:', both_text(n_both), '| K5 cohorts:', k5_cohorts(rows))


if __name__ == '__main__':
    main()
