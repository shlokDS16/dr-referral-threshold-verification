"""t0 per design x backbone x seed [x fold] from SOURCE scores only (PREREG_P3.md s.7). v0.3.
Rule: included rows have train_excluded False, icdr_grade not NA, gradable True, has_label True.
D2: source rows = split_role 'select' rows of the allow-listed datasets ddr and aptos2019 (image level, no patient ids).
    K = referable rows (grade >= 2); x_(1) <= ... <= x_(K) their logit_k2; t0 = x_(K // 10 + 1).
D4: source rows = the fold model's BRSET `select` rows (patient-disjoint from that fold's out-of-fold patients), patient level:
    patient score = max logit_k2 over included images, patient referable = any included grade >= 2; same formula on patients.
    Allow-list: dataset brset, split_role 'select', oof False, fold == the cell's fold. The cell's evaluation fold (oof True) is
    never returned; a returned row that violates the allow-list raises PermissionError.
The allow-list is applied as a read-time parquet filter; no target row is returned to this script (the reader may decode whole row
groups internally). select_rows_sha256 hashes the used (id, score) pairs, so it does not go stale when later runs are appended to
the same file.
Modes: --declared/--out writes T0_VALUES.csv for the cells present at the freeze; --cell ID --append T0_LATE.csv appends ONE row for a
cell that landed later (refuses a duplicate). Each row carries row_sha256 (sha256 of its other fields); the controller commits that
digest in FREEZE_MANIFEST.md (T0ROW line) BEFORE strata_counts.py or any evaluation-label read for that cell.
"""
import sys, os, csv, hashlib, argparse
sys.path.append(r"<HOME>\AppData\Roaming\Python\Python314\site-packages")
import numpy as np
import pyarrow.parquet as pq
import pyarrow.compute as pc

ALLOW = {'pooled_public': ('ddr', 'aptos2019'), 'brset_src_cv': ('brset',)}
COLS = ['dataset', 'split_role', 'run_id', 'fold', 'oof', 'image_id', 'train_excluded', 'icdr_grade', 'gradable', 'has_label',
        'logit_k2', 'patient_id']
FIELDS = ['cell_id', 'design', 'backbone', 'seed', 'fold', 'run_id', 't0', 'unit', 'n_referable_source_units', 'n_source_units',
          'n_select_rows_before_filters', 'select_rows_sha256', 'scores_file_sha256', 'row_sha256']


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def t0_from_values(x_ref):
    """x_ref: scores of referable source units. Returns (t0, K); t0 = the (K // 10 + 1)-th smallest."""
    x = np.sort(np.asarray(x_ref, dtype='float64'))
    K = len(x)
    if K < 10:
        raise ValueError('fewer than 10 referable source units')
    return float(x[K // 10]), K


t0_from_rows = t0_from_values  # v0.2 name


def _digest(pairs):
    h = hashlib.sha256()
    for a, b in sorted(pairs, key=lambda t: str(t[0])):
        h.update(('%s|%r\n' % (a, float(b))).encode())
    return h.hexdigest()


def source_t0(parquet_path, design, run_id, fold=None, allow=None):
    allow = ALLOW[design] if allow is None else allow
    if design not in ALLOW or not set(allow) <= set(ALLOW[design]):
        raise PermissionError('dataset allow-list violated: %s' % (allow,))
    flt = (pc.field('split_role') == 'select') & pc.field('dataset').isin(list(allow)) & (pc.field('run_id') == run_id)
    if design == 'brset_src_cv':
        if fold is None or fold == '':
            raise ValueError('D4 needs the cell fold')
        flt = flt & (~pc.field('oof')) & (pc.field('fold') == int(fold))
    d = pq.read_table(parquet_path, columns=COLS, filters=flt).to_pandas()
    if len(d):
        bad = (not set(d['dataset']) <= set(allow)) or (not (d['split_role'] == 'select').all())
        if design == 'brset_src_cv':
            bad = bad or bool(d['oof'].any()) or bool((d['fold'] != int(fold)).any())
        if bad:
            raise PermissionError('non-source rows returned')
    n_all = len(d)
    d = d[(~d['train_excluded']) & d['icdr_grade'].notna() & d['gradable'] & d['has_label']]
    if design == 'pooled_public':
        ref = d.loc[d['icdr_grade'] >= 2, 'logit_k2'].to_numpy()
        used = list(zip(d['image_id'], d['logit_k2']))
        n_units, unit = len(d), 'image'
    else:
        g = d.groupby('patient_id').agg(sc=('logit_k2', 'max'), mg=('icdr_grade', 'max'))
        ref = g.loc[g['mg'] >= 2, 'sc'].to_numpy()
        used = list(zip(g.index, g['sc']))
        n_units, unit = len(g), 'patient'
    t0, K = t0_from_values(ref)
    return dict(t0=t0, K=K, n_units=n_units, n_all=n_all, unit=unit, digest=_digest(used))


def row_hash(row):
    h = hashlib.sha256()
    for k in FIELDS[:-1]:
        h.update(('%s=%s;' % (k, row[k])).encode())
    return h.hexdigest()


def cell_row(c, scores_dir, restricted_dir):
    rid = os.path.basename(c['source_run_dir'].replace('\\', '/'))
    base = '%s__%s.parquet' % (c['backbone'], c['design'])
    if c['design'] == 'pooled_public':
        path = os.path.join(scores_dir, base)
        r = source_t0(path, c['design'], rid)
    else:
        if not restricted_dir:
            raise PermissionError('D4 needs --restricted-dir (credentialed BRSET source rows; local run, aggregates only)')
        path = os.path.join(restricted_dir, base)
        r = source_t0(path, c['design'], rid, fold=c['fold'])
    row = dict(cell_id=c['cell_id'], design=c['design'], backbone=c['backbone'], seed=c['seed'], fold=c['fold'], run_id=rid,
               t0=repr(r['t0']), unit=r['unit'], n_referable_source_units=r['K'], n_source_units=r['n_units'],
               n_select_rows_before_filters=r['n_all'], select_rows_sha256=r['digest'], scores_file_sha256=sha256(path))
    row['row_sha256'] = row_hash(row)
    return row


def write_rows(path, rows, append=False):
    new = not (append and os.path.exists(path))
    with open(path, 'a' if append else 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, lineterminator='\n')
        if new:
            w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--declared', required=True)
    ap.add_argument('--scores-dir', required=True)
    ap.add_argument('--restricted-dir')
    ap.add_argument('--out')
    ap.add_argument('--cell')
    ap.add_argument('--append')
    a = ap.parse_args()
    with open(a.declared, newline='') as fh:
        cells = list(csv.DictReader(fh))
    if a.cell:
        if not a.append:
            raise SystemExit('--cell needs --append T0_LATE.csv')
        c = [x for x in cells if x['cell_id'] == a.cell]
        if len(c) != 1:
            raise SystemExit('cell not declared: %s' % a.cell)
        if os.path.exists(a.append):
            with open(a.append, newline='') as fh:
                if any(r['cell_id'] == a.cell for r in csv.DictReader(fh)):
                    raise SystemExit('t0 row for %s already exists (rows are never rewritten)' % a.cell)
        row = cell_row(c[0], a.scores_dir, a.restricted_dir)
        write_rows(a.append, [row], append=True)
        print('appended', a.cell, 'row_sha256', row['row_sha256'])
        return
    if not a.out:
        raise SystemExit('--out needed')
    rows = [cell_row(c, a.scores_dir, a.restricted_dir) for c in cells if c['status_at_freeze'] == 'present']
    write_rows(a.out, rows)
    print('wrote', len(rows), 'rows to', a.out)


if __name__ == '__main__':
    main()
