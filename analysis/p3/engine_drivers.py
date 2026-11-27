"""P4 analysis engine, part 5: drivers and readers that run on real cells (PREREG_P3.md s.5 K3, s.9 C3d, C3e, BAR-11, Table 1, H3;
ENGINE_SPEC_P4.md s.5). Each driver runs the freeze check FIRST (engine.check_freeze_engine: FILE rows for every analysis/p3/*.py,
T0ROW, STRATACOUNTS row) and refuses to overwrite an output. CPU only; python -I. Aggregates only; patient counts of 1 to 10
print as '<11'.

Seeds (D-S07-3): C3d, C3e and BAR-11 use SeedSequence([SEED0, stratum index, cell index, driver id]) with driver ids 1, 2, 3, so no
driver shares a stream with an engine cell. All indices are 0-based.
The BAR-11 threshold t_R is NOT chosen here: run_extras takes it as an argument (`extra_thresholds`); see ENGINE_FIX_LEs7.md,
questions for the controller.
"""
import sys, os, csv, json, time
sys.path.append(r"<HOME>\AppData\Roaming\Python\Python314\site-packages")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import engine as E
import engine_boot as EB
import engine_io as IO
import engine_tables as ET
import strata_counts as SC


def _context(root, cell_id, stratacounts_path=None):
    """Freeze check, then the cell's declared row. Returns a dict (t0, t0row, cell_index, run_id, design, fold, pre)."""
    root = os.path.abspath(root)
    pre = os.path.join(root, 'research', 'prereg')
    t0, t0row = E.check_freeze_engine(os.path.join(pre, 'FREEZE_MANIFEST.md'), root, cell_id,
                                      [os.path.join(pre, 'T0_VALUES.csv'), os.path.join(pre, 'T0_LATE.csv')],
                                      stratacounts_path=stratacounts_path)
    with open(os.path.join(pre, 'CELLS_DECLARED.csv'), newline='') as fh:
        cells = list(csv.DictReader(fh))
    idx = [i for i, c in enumerate(cells) if c['cell_id'] == cell_id]
    if len(idx) != 1:
        raise PermissionError('cell not declared: %s' % cell_id)
    c = cells[idx[0]]
    return dict(root=root, pre=pre, t0=t0, t0row=t0row, cell_index=idx[0], run_id=os.path.basename(c['source_run_dir'].replace(chr(92), '/')),
                design=c['design'], fold=c['fold'] if c['design'] == 'brset_src_cv' else None)


# ---------------------------------------------------------------------------------------------------------------- fixed thresholds
def write_cell_fixed_thresholds(root, cell_id, parquet_path, out_path, reader=None, stratacounts_path=None):
    """Source-only Youden and default-0.5 thresholds of one cell (engine_tables.source_fixed_thresholds, make_t0 allow-list), written
    as the per-stratum JSON that engine.py --fixed-json reads (engine_io.read_fixed_json). Runs the freeze check first."""
    cx = _context(root, cell_id, stratacounts_path)
    thr = ET.source_fixed_thresholds(parquet_path, cx['design'], cx['run_id'], cx['fold'], reader=reader)
    IO.write_fixed_json(out_path, cell_id, thr, E.STRATA)
    return thr


# ---------------------------------------------------------------------------------------------------------------- extras driver
def p1_median_threshold(score, ref, t0, stratum_index, cell_index, n):
    """D-S07-5 (FC-01): the MEDIAN of t_R = min(t0, t_c) over the certified P1_exact replicates at n of the engine's OWN seeded
    replicate set (engine.replicate_set with Seeder(stratum_index, cell_index): the same blocks, top-ups and M_delta as run_n,
    no new draws; certificates of the first M_delta replicates, the set Delta and Q_cert use). Returns (median, n_certified);
    the median is NaN when there is no certificate."""
    st = E.Stratum(score, ref)
    rep, Mp, Md, _, _ = E.replicate_set(st, t0, n, E.Seeder(stratum_index, cell_index))
    c = rep.cert[:Md]
    if not c.any():
        return float('nan'), 0
    return float(np.median(np.minimum(t0, rep.tc[:Md][c]))), int(c.sum())


def p1_thresholds(score, ref, t0, stratum_index, cell_index, n):
    """The certified P1_exact thresholds themselves (same set as p1_median_threshold); used by the test against Q_cert."""
    st = E.Stratum(score, ref)
    rep, Mp, Md, _, _ = E.replicate_set(st, t0, n, E.Seeder(stratum_index, cell_index))
    c = rep.cert[:Md]
    return np.minimum(t0, rep.tc[:Md][c])


def nstar_or_cap(N, K):
    """n*_s, or floor(N/2) when n*_s is above the cap (the row reported as 'below n*_s'); None if prevalence is 0 or 1."""
    ns = E.n_grid_nominal(N, K)[1]
    return None if ns is None else min(ns, N // 2)


def _write_record(out_dir, name, cx, d, extra=None):
    p = os.path.join(out_dir, name)
    if os.path.exists(p):
        raise FileExistsError(p)
    rec = dict(cell_id=cx['t0row']['cell_id'], cell_index=cx['cell_index'], t0=cx['t0'], t0_row_sha256=cx['t0row']['row_sha256'],
               engine_files={rel: SC.sha_file(os.path.join(cx['root'], rel)) for rel in E.engine_files(cx['root'])},
               manifest_sha256=SC.sha_file(os.path.join(cx['pre'], 'FREEZE_MANIFEST.md')),
               stratacounts_sha256=cx['t0row']['stratacounts_sha256'], target_rows_sha256=E.used_rows_sha256(d, cx['fold']),
               date=time.strftime('%a %b %d %H:%M:%S %Z %Y'))
    rec.update(extra or {})
    with open(p + '.part', 'w') as fh:
        json.dump(rec, fh, indent=1)
    os.replace(p + '.part', p)


def _once(path, writer, log):
    """Resumable output (FC-06): a complete file (written atomically) is kept and skipped, a missing one is written."""
    if os.path.exists(path):
        log.append('skip complete: ' + os.path.basename(path))
        return False
    writer(path)
    return True


def run_extras(root, cell_id, loader, out_root=None, which=('c3d', 'c3e', 'bar11', 'table1'), metadata=None, ungradable=None,
               extra_thresholds=None, stratacounts_path=None, metadata_json=None):
    """C3d, C3e, BAR-11 and Table 1 for one cell, written into runs/p4-<cell_id>/ (the engine run directory must exist).
    BAR-11 audits t0 and, per stratum, the D-S07-5 median t_R of the certified P1_exact replicates at n*_s (floor(N/2) when
    below n*_s), computed here from the engine's own replicate set; `extra_thresholds` (name -> {stratum: t}) may add more.
    `metadata_json` (D-S07-7 b) is read by engine_io.read_metadata_json and its sha256 is stored in the completion record.
    Resumable: complete outputs are skipped; the completion record `extras_run_*.json` is written LAST and a rerun after it
    exists is refused (FileExistsError). Returns the list of output files."""
    cx = _context(root, cell_id, stratacounts_path)
    out_dir = os.path.join(out_root or os.path.join(cx['root'], 'runs'), 'p4-' + cell_id)
    if not os.path.isdir(out_dir):
        raise SystemExit('run engine.py first: %s' % out_dir)
    rec_name = 'extras_run_%s.json' % '_'.join(which)
    if os.path.exists(os.path.join(out_dir, rec_name)):
        raise FileExistsError(os.path.join(out_dir, rec_name))
    meta_sha = None
    if metadata_json:
        metadata, ungradable, meta_sha = IO.read_metadata_json(metadata_json)
    d = loader(cx['run_id'], cx['design'], cx['fold'])
    E.check_target_schema(d, cx['design'], cx['fold'])
    tables, n_both = E.patient_tables(d, cx['fold'])
    img = E.image_rows_by_stratum(d, cx['fold'])
    t0, ci, files, log, tR = cx['t0'], cx['cell_index'], [], [], {}
    for name, (score, ref) in tables['max'].items():
        si = E.STRATA.index(name)
        if 'c3d' in which:
            f = os.path.join(out_dir, 'c3d_%s.csv' % name)
            _once(f, lambda p: ET.write_csv(p, ET.c3d_audit(score, ref, t0, si, ci)), log)
            files.append(f)
        if 'c3e' in which:
            g = img[img['stratum'] == name]
            n_list = E.n_grid(len(score), int(np.sum(ref)))[0]

            def w_c3e(p):
                out = ET.c3e_replication(g['logit_k2'].to_numpy('float64'), (g['icdr_grade'] >= 2).to_numpy(),
                                         g['patient_id'].astype(str).to_numpy(), n_list, t0, si, ci)
                ET.write_csv(p, [dict(r, images_per_referable_patient=out['images_per_referable_patient'], icc=out['icc'],
                                      design_effect=out['design_effect']) for r in out['rows']])
            f = os.path.join(out_dir, 'c3e_%s.csv' % name)
            _once(f, w_c3e, log)
            files.append(f)
        if 'bar11' in which:
            f = os.path.join(out_dir, 'bar11_%s.csv' % name)
            if not os.path.exists(f):
                sc, rf, mg = ET.patient_arrays_from_images(img, name)
                thr = {'t0': t0}
                n_r = nstar_or_cap(len(score), int(np.sum(ref)))
                if n_r is not None:
                    med, ncert = p1_median_threshold(score, ref, t0, si, ci, n_r)
                    tR[name] = dict(n=n_r, median_tR=med, n_certified=ncert)
                    if med == med:
                        thr['tR_P1_median_at_nstar'] = med
                for k, v in (extra_thresholds or {}).items():
                    if name in v:
                        thr[k] = v[name]
                ET.write_csv(f, ET.fn_audit(sc, rf, mg, thr))
            else:
                log.append('skip complete: ' + os.path.basename(f))
            files.append(f)
    if 'table1' in which:
        f = os.path.join(out_dir, 'table1.csv')

        def w_t1(p):
            pt, _ = SC.assign_strata(d, cx['fold'])
            ET.write_csv(p, ET.table1(SC.counts(pt), tables['max'], t0, n_both, ungradable, metadata))
        _once(f, w_t1, log)
        files.append(f)
    _write_record(out_dir, rec_name, cx, d, dict(which=list(which), metadata_json_sha256=meta_sha, tR_bar11=tR, resumed=log))
    return files


# ---------------------------------------------------------------------------------------------------------------- K3 and H3 readers
def _read_csv(path):
    with open(path, newline='') as fh:
        return list(csv.DictReader(fh))


def read_boot_interval(run_dir, stratum, n, stat):
    """(lo95, hi95, n_valid) of one statistic at one n from bootstrap_<stratum>.csv."""
    hit = [r for r in _read_csv(os.path.join(run_dir, 'bootstrap_%s.csv' % stratum)) if int(r['n']) == int(n) and r['stat'] == stat]
    if len(hit) != 1:
        raise ValueError('no unique bootstrap row for %s n=%s %s' % (stratum, n, stat))
    return float(hit[0]['lo95']), float(hit[0]['hi95']), int(hit[0]['n_valid'])


def read_k3(run_dir, stratum, n):
    """K3 ratio (ii)/Delta_P1 at (stratum, n): the point ratio from the engine CSV (P1_exact row, primary aggregator max; NaN when
    Delta_P1 < 5 per 1,000) and the outer-bootstrap interval of the per-resample ratio. Returns dict(point, lo95, hi95, n_valid)."""
    rows = [r for r in _read_csv(os.path.join(run_dir, 'engine_%s.csv' % stratum))
            if r['rule'] == 'P1_exact' and r['aggregator'] == 'max' and int(r['n']) == int(n)]
    if len(rows) != 1:
        raise ValueError('no unique P1_exact row for %s n=%s' % (stratum, n))
    r = rows[0]
    point = EB.k3_ratio(float(r['discreteness']), float(r['delta']))
    lo, hi, nv = read_boot_interval(run_dir, stratum, n, 'k3_ratio_p1')
    return dict(point=point, lo95=lo, hi95=hi, n_valid=nv)


def k3_cell_fires(run_dir, n_canon, n_nikon):
    """K3 fires for a cell only if the point ratio exceeds 0.5 in BOTH BRSET cameras (PREREG s.5, s.10)."""
    return EB.k3_fires(read_k3(run_dir, 'BRSET-Canon', n_canon)['point'], read_k3(run_dir, 'BRSET-Nikon', n_nikon)['point'])


def read_h3(run_dir, stratum, n):
    """H3: lower limit of the two-sided 95% interval of Delta_P1 above 10. Refused (ValueError) unless bootstrap_run.json says the cell
    was run as the primary cell with B = 2,000 (PREREG s.9)."""
    with open(os.path.join(run_dir, 'bootstrap_run.json')) as fh:
        br = json.load(fh)
    if not (br.get('primary') and br.get('B') == EB.PRIMARY_B):
        raise ValueError('H3 is read only on the primary cell at B = %d' % EB.PRIMARY_B)
    lo, hi, nv = read_boot_interval(run_dir, stratum, n, 'delta_p1')
    return dict(lo95=lo, hi95=hi, n_valid=nv, h3=EB.h3_flag((lo, hi)))
