"""P4 analysis engine, part 2: outer patient bootstrap, percentile intervals, K3 ratio and H3 flag (PREREG_P3.md s.3 outer bootstrap,
s.5 K3, s.9 H3; ENGINE_SPEC_P4.md s.4). CPU only; python -I.

Patients of the stratum are resampled with replacement (patient-cluster; duplicates create tied scores, which are counted and
reported as `dup_ref_share`); t0 is fixed; the oracle t_s*, S_s and Q_s are recomputed on each resample (a new Stratum), and
M_inner calibration draws are made per resample and n. Primary cell: B = 2,000, M_inner = 1,000; other cells: B = 1,000,
M_inner = 200 (the smaller M_inner adds Monte Carlo noise to each resample value; stated in the exhibit). The primary cell is
NOT chosen here: it is an argument (read by the controller from the file written after the RUN_TABLE re-hash at the cutoff).
"""
import sys, os, csv, json, time
sys.path.append(r"<HOME>\AppData\Roaming\Python\Python314\site-packages")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import engine as E

PRIMARY_B, PRIMARY_M_INNER = 2000, 1000
OTHER_B, OTHER_M_INNER = 1000, 200
# Paired differences of Addendum A1 s.4 (RA-02), names binding; each is the difference of two primitives of the same resample b,
# conditional on a certificate: q = referrals per 1,000, m = missed referable per 1,000 at the resample's own prevalence pi_b.
PAIRED = ('d_miss_p1_t0', 'd_miss_p1_p2', 'd_ref_p1_youd', 'd_miss_p1_youd', 'd_ref_p1_d05', 'd_miss_p1_d05', 'd_ref_p1_all',
          'd_miss_p1_none', 'd_miss_p1_orc')
STATS = ('p_cert', 'delta_p1', 'delta_p2', 'offset_p1', 'disc_p1', 'info_p1', 'offset_p2', 'disc_p2', 'info_p2', 'PR', 'CR', 'V',
         'k3_ratio_p1') + PAIRED
K3_FLOOR, K3_RATIO, H3_LIMIT = 5.0, 0.5, 10.0
_BOOT_SEED_N = 900000                      # n slot of the resample-index stream; draws use the real n with block 1000 + b


def settings(is_primary):
    return (PRIMARY_B, PRIMARY_M_INNER) if is_primary else (OTHER_B, OTHER_M_INNER)


def resample_stats(stb, t0, n, seeder, b, M_inner, fixed=None):
    """Point statistics of one resample at one n (same definitions as engine.rep_rows). PR and CR are the replicate
    frequencies P(cert and t_c < t0) and P(cert and t0 <= t_c); V is the P2 exact-rule validity. `fixed` = {youden, default05}
    (source thresholds, fixed): without it the four Youden and 0.5 differences stay NaN."""
    rep = E.draw_reps(stb, n, M_inner, seeder, 1000 + b)
    c = rep.cert
    out = {s: float('nan') for s in STATS}
    out['p_cert'] = float(c.mean())
    if not c.any():
        return out
    Q0, Qs = float(stb.Q(t0)), float(stb.Q(stb.oracle()))
    thr = {'P1e': np.minimum(t0, rep.tc[c]), 'P1r': np.minimum(t0, rep.tcr[c]), 'P2e': rep.tc[c], 'P2r': rep.tcr[c]}
    Qm = {k: float(stb.Q(v).mean()) for k, v in thr.items()}
    for p in ('1', '2'):
        qe, qr = Qm['P%se' % p], Qm['P%sr' % p]
        out['delta_p' + p] = qe - Q0
        out['offset_p' + p] = Q0 - Qs
        out['disc_p' + p] = qe - qr
        out['info_p' + p] = qr - Qs
    out['k3_ratio_p1'] = k3_ratio(out['disc_p1'], out['delta_p1'])      # per resample, NaN when Delta_P1 < 5 (RT7-02)
    # Addendum A1 s.4 primitives and the nine paired differences (guaranteed rule P1 minus comparator)
    pib = stb.K / stb.N
    miss = lambda S: 1000.0 * pib * (1.0 - S)
    q_p1 = Qm['P1e']
    m_p1 = float(miss(stb.S(thr['P1e'])).mean())
    m_p2 = float(miss(stb.S(thr['P2e'])).mean())
    out['d_miss_p1_t0'] = m_p1 - float(miss(stb.S(t0)))
    out['d_miss_p1_p2'] = m_p1 - m_p2
    for tag, key in (('youd', 'youden'), ('d05', 'default05')):
        if fixed and fixed.get(key) is not None:
            tf = float(fixed[key])
            out['d_ref_p1_' + tag] = q_p1 - float(stb.Q(tf))
            out['d_miss_p1_' + tag] = m_p1 - float(miss(stb.S(tf)))
    out['d_ref_p1_all'] = q_p1 - 1000.0
    out['d_miss_p1_none'] = m_p1 - 1000.0 * pib
    out['d_miss_p1_orc'] = m_p1 - float(miss(stb.S(stb.oracle())))
    out['PR'] = float((c & (rep.tc < t0)).mean())
    out['CR'] = float((c & ~(rep.tc < t0)).mean())
    out['V'] = float((stb.cnt_ref_ge(rep.tc[c]) * E.TARGET_DEN < E.TARGET_NUM * stb.K).mean())
    return out


def bootstrap_stratum(score, ref, t0, n_list, stratum_index, cell_index, B, M_inner, fixed=None):
    """TEST-ONLY library entry point (no freeze check; only engine_boot.main outputs count, RT7-16).
    Returns (arrays, dup_share): arrays[n][stat] = length-B array; resample b is reproducible from (cell, stratum, b)."""
    score = np.asarray(score, dtype='float64')
    ref = np.asarray(ref, dtype=bool)
    N = len(score)
    seeder = E.Seeder(stratum_index, cell_index)
    arrays = {n: {s: np.full(B, np.nan) for s in STATS} for n in n_list}
    dup = np.zeros(B)
    for b in range(B):
        idx = seeder.rng(_BOOT_SEED_N, 1000 + b, 9).integers(0, N, N)
        rb = ref[idx]
        stb = E.Stratum(score[idx], rb)
        if stb.K < 2 or stb.Nn < 2:
            continue
        kref = idx[rb]
        dup[b] = 1.0 - len(np.unique(kref)) / max(len(kref), 1)
        for n in n_list:
            if n > N // 2:
                continue
            r = resample_stats(stb, t0, n, seeder, b, M_inner, fixed)
            for s in STATS:
                arrays[n][s][b] = r[s]
    return arrays, float(dup.mean())


POINT_M, _POINT_B = 20000, 10 ** 6          # point statistics: the original stratum, M = 20,000 inner draws, own seed block


def point_stats(score, ref, t0, n_list, stratum_index, cell_index, fixed=None, M=None):
    """Point value of every bootstrap statistic on the ORIGINAL stratum (not a resample), same definitions as resample_stats, with
    POINT_M inner draws from the seed block 1000 + 10**6 (never used by a resample). Written in the `point` column of
    bootstrap_<stratum>.csv so that the ledger transcribes a value for the nine paired differences (Addendum A1 s.4), which the engine
    CSV does not carry. Returns {(n, stat): value}."""
    score = np.asarray(score, dtype='float64')
    ref = np.asarray(ref, dtype=bool)
    st = E.Stratum(score, ref)
    seeder = E.Seeder(stratum_index, cell_index)
    out = {}
    for n in n_list:
        if n > len(score) // 2:
            continue
        r = resample_stats(st, t0, n, seeder, _POINT_B, M or POINT_M, fixed)
        for k in STATS:
            out[(n, k)] = r[k]
    return out


def percentile_interval(a, level=0.95):
    a = np.asarray(a, dtype='float64')
    a = a[~np.isnan(a)]
    if len(a) == 0:
        return float('nan'), float('nan'), 0
    tail = (1 - level) / 2 * 100
    lo, hi = np.percentile(a, [tail, 100 - tail])
    return float(lo), float(hi), int(len(a))


def intervals(arrays):
    return {n: {s: percentile_interval(v) for s, v in d.items()} for n, d in arrays.items()}


def k3_ratio(disc, delta):
    """PREREG s.5 K3: ratio (ii)/Delta_P1 on the same draws; NOT computed when Delta_P1 < 5 per 1,000 (disclosed addition)."""
    if not (delta == delta) or delta < K3_FLOOR:
        return float('nan')
    return disc / delta


def k3_fires(ratio_canon, ratio_nikon):
    """K3 fires only if the point ratio exceeds 0.5 in BOTH BRSET Canon and BRSET Nikon (PREREG s.5, s.10)."""
    ok = lambda r: (r == r) and r > K3_RATIO
    return bool(ok(ratio_canon) and ok(ratio_nikon))


def h3_flag(delta_p1_interval):
    """PREREG s.9 H3: the paper may state 'at least 10 extra referrals per 1,000' for a cohort only if the lower limit of the
    two-sided 95% interval of Delta_P1 (D2 primary cell, B = 2,000) exceeds 10."""
    lo = delta_p1_interval[0]
    return bool(lo == lo and lo > H3_LIMIT)


def write_boot_csv(path, ints, point=None, dup_share=None):
    """One row per n x statistic: lo, hi, n_valid (and the point value when given). Refuses to overwrite."""
    if os.path.exists(path):
        raise FileExistsError(path)
    with open(path + '.part', 'w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['n', 'stat', 'lo95', 'hi95', 'n_valid', 'point', 'dup_ref_share'])
        for n in sorted(ints):
            for s, (lo, hi, nv) in ints[n].items():
                v = None if not point else point.get((n, s))
                p = '' if v is None else repr(float(v))
                w.writerow([n, s, repr(lo), repr(hi), nv, p, '' if dup_share is None else repr(dup_share)])
    os.replace(path + '.part', path)               # a stratum CSV is complete or absent (FC-06)


IDENTITY_FIELDS = ('cell_id', 't0_row_sha256', 'primary', 'B', 'M_inner', 'strata', 'engine_files', 'manifest_sha256',
                   'stratacounts_sha256', 'target_rows_sha256', 'fixed_json_sha256')


def write_bootstrap_run(out_dir, cell_id, cell_index, t0, t0row, root, primary, B, M_inner, strata, scores_path=None,
                        restricted_path=None, target_rows_sha256=None, fixed_json_path=None):
    """bootstrap_run.json beside the bootstrap CSVs: engine file hashes, T0ROW hash, manifest and strata_counts digests, B and
    M_inner, whether the cell was run as the primary cell (RT7-16). Written atomically. If the file already exists the run is a
    RESUME (FC-06): the identity fields must be equal (PermissionError otherwise) and the file is left unchanged."""
    p = os.path.join(out_dir, 'bootstrap_run.json')
    pre = os.path.join(root, 'research', 'prereg')
    run = dict(cell_id=cell_id, cell_index=cell_index, t0=t0, t0_row_sha256=t0row['row_sha256'], primary=bool(primary), B=B,
               M_inner=M_inner, strata=list(strata), seeds=[E.SEED0, 'stratum_index', cell_index],
               engine_files={rel: E.SC.sha_file(os.path.join(root, rel)) for rel in E.engine_files(root)},
               manifest_sha256=E.SC.sha_file(os.path.join(pre, 'FREEZE_MANIFEST.md')),
               stratacounts_sha256=t0row['stratacounts_sha256'], target_rows_sha256=target_rows_sha256,
               scores_file_sha256=E.SC.sha_file(scores_path) if scores_path else None,
               restricted_file_sha256=E.SC.sha_file(restricted_path) if restricted_path else None,
               fixed_json_sha256=E.SC.sha_file(fixed_json_path) if fixed_json_path else None,
               git_commit=E.git_commit(root), date=time.strftime('%a %b %d %H:%M:%S %Z %Y'))
    if os.path.exists(p):
        with open(p) as fh:
            old = json.load(fh)
        diff = [k for k in IDENTITY_FIELDS if old.get(k) != run[k]]
        if diff:
            raise PermissionError('bootstrap resume refused: %s differ from bootstrap_run.json' % diff)
        return p
    with open(p + '.part', 'w') as fh:
        json.dump(run, fh, indent=1)
    os.replace(p + '.part', p)
    return p


def run_bootstrap(root, cell_id, loader, primary, scores_path=None, restricted_path=None, stratacounts_path=None, out_root=None,
                  fixed_json_path=None):
    """CLI body (the freeze check runs FIRST; needs the engine run directory written by engine.run_cell). The whole n grid is
    always run (PREREG s.5). Resumable (FC-06): each bootstrap_<stratum>.csv is written atomically, so a rerun after a crash
    computes only the strata without a CSV (resample b depends only on (cell, stratum, b), so the result equals an
    uninterrupted run); when every stratum is complete a rerun is refused (FileExistsError). Returns the run directory."""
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
    ci = idx[0]
    c = cells[ci]
    rid = os.path.basename(c['source_run_dir'].replace(chr(92), '/'))
    fold = c['fold'] if c['design'] == 'brset_src_cv' else None
    out_dir = os.path.join(out_root or os.path.join(root, 'runs'), 'p4-' + cell_id)
    if not os.path.isdir(out_dir):
        raise SystemExit('run engine.py first: %s' % out_dir)
    d = loader(rid, c['design'], fold)
    E.check_target_schema(d, c['design'], fold)
    tables, _ = E.patient_tables(d, fold)
    B, Mi = settings(primary)
    fixed = None
    if fixed_json_path:
        import engine_io
        fixed = engine_io.read_fixed_json(fixed_json_path)
    paths = {name: os.path.join(out_dir, 'bootstrap_%s.csv' % name) for name in tables['max']}
    todo = [name for name in tables['max'] if not os.path.exists(paths[name])]
    if not todo:
        raise FileExistsError('bootstrap already complete: %s' % out_dir)
    write_bootstrap_run(out_dir, cell_id, ci, t0, t0row, root, primary, B, Mi, list(tables['max']), scores_path, restricted_path,
                        E.used_rows_sha256(d, fold), fixed_json_path)
    for name in todo:
        score, ref = tables['max'][name]
        n_list, ns, below = E.n_grid(len(score), int(np.sum(ref)))
        arrays, dup = bootstrap_stratum(score, ref, t0, n_list, E.STRATA.index(name), ci, B, Mi,
                                        (fixed or {}).get(name))
        point = point_stats(score, ref, t0, n_list, E.STRATA.index(name), ci, (fixed or {}).get(name))
        write_boot_csv(paths[name], intervals(arrays), point=point, dup_share=dup)
        print(name, 'done', B, Mi)
    return out_dir


def main():
    import argparse
    import engine_io
    ap = argparse.ArgumentParser()
    ap.add_argument('--cell', required=True)
    ap.add_argument('--root', required=True)
    ap.add_argument('--scores', required=True)
    ap.add_argument('--restricted')
    ap.add_argument('--stratacounts', required=True, help='strata_counts output csv; its sha256 must equal the STRATACOUNTS manifest row (D-S07-7 a)')
    ap.add_argument('--fixed-json', required=True, help='source thresholds JSON (Youden, 0.5) written by engine_io.write_fixed_json')
    ap.add_argument('--primary', action='store_true', help='this cell is the primary cell (named by the controller file, not chosen here)')
    a = ap.parse_args()
    loader = lambda rid, design, fold: engine_io.load_rows(a.scores, a.restricted, rid)
    run_bootstrap(a.root, a.cell, loader, a.primary, a.scores, a.restricted, a.stratacounts, fixed_json_path=a.fixed_json)


if __name__ == '__main__':
    main()
