"""P4 analysis engine, part 7: the one command-line entry point for a real-data cell (D-S07-5, D-S07-7; FC-02, FC-05, FC-06).
CPU only; python -I.

  python -I analysis\\p3\\engine_run.py cell --root <paperA> --cell <id> --scores <parquet> [--restricted <parquet>]
         --stratacounts <strata_counts.csv> [--metadata-json <file>] [--primary] [--out-root <dir>]
  python -I analysis\\p3\\engine_run.py summary --root <paperA> --runs-dir <runs> --out-dir <dir> [--primary-cell <id>]

`cell` order: (1) freeze check (FILE rows of every analysis/p3/*.py, T0ROW, STRATACOUNTS row; the strata_counts.csv digest must
equal the row; `--stratacounts` is REQUIRED), (2) load the cell's rows once and run the schema check (split_role, oof, fold; column
values only), (3) the source thresholds (Youden, 0.5) written from source rows only, (4) the engine (engine_<stratum>.csv, run.json),
(5) the drivers C3d, C3e, BAR-11 (t0 and the D-S07-5 median t_R at n*_s) and Table 1 (metadata JSON, its digest recorded),
(6) the outer bootstrap, (7) the cell read-out (K1, and for a D2 cell K5; with `--primary` also K3 and H3).
Every stage writes atomically; a rerun after a crash skips complete outputs and recomputes the missing ones (deterministic seeds); a
completed stage is never overwritten. `summary` reads all analysed cells (K1, K4, K5, K3, H3, s.1 cell summary).
"""
import sys, os, csv, json, time
sys.path.append(r"<HOME>\AppData\Roaming\Python\Python314\site-packages")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import engine as E
import engine_boot as EB
import engine_drivers as ED
import engine_io as IO
import engine_summary as SM


def run_pipeline(root, cell_id, scores, restricted, stratacounts, out_root=None, metadata_json=None, primary=False, log=print):
    """Whole cell, in the order of the module note. `stratacounts` is required. Returns the engine run directory."""
    if not stratacounts:
        raise PermissionError('--stratacounts is required on every real run (D-S07-7 a)')
    root = os.path.abspath(root)
    cx = ED._context(root, cell_id, stratacounts)                      # (1) freeze check, STRATACOUNTS digest
    design = cx['design']
    if design == 'brset_src_cv' and not restricted:
        raise PermissionError('D4 needs the restricted parquet (credentialed BRSET rows; local run, aggregates only)')
    out_root = out_root or os.path.join(root, 'runs')
    d = IO.load_rows(scores, restricted, cx['run_id'])                 # (2) one load, then the schema check
    E.check_target_schema(d, design, cx['fold'])
    loader = lambda rid, ds, f: d
    final = os.path.join(out_root, 'p4-' + cell_id)
    if os.path.exists(os.path.join(final, 'run.json')):
        with open(os.path.join(final, 'run.json')) as fh:
            old = json.load(fh)
        if old['engine_files'] != {rel: E.SC.sha_file(os.path.join(root, rel)) for rel in E.engine_files(root)}:
            raise PermissionError('completed engine run was made on different engine files; new run directory and a DEVIATIONS row')
        log('engine: complete, kept')
    else:
        fixed = os.path.join(out_root, 'p4-%s.fixed.json' % cell_id)   # (3) source rows only
        os.makedirs(out_root, exist_ok=True)
        if not os.path.exists(fixed):
            ED.write_cell_fixed_thresholds(root, cell_id, restricted if design == 'brset_src_cv' else scores, fixed,
                                           stratacounts_path=stratacounts)
        E.run_cell(root, cell_id, loader, out_root=out_root, scores_path=scores, restricted_path=restricted,
                   fixed_json_path=fixed, stratacounts_path=stratacounts)           # (4)
        log('engine: done')
    try:                                                                # (5)
        ED.run_extras(root, cell_id, loader, out_root=out_root, metadata_json=metadata_json, stratacounts_path=stratacounts)
        log('extras: done')
    except FileExistsError:
        log('extras: complete, kept')
    try:                                                                # (6)
        EB.run_bootstrap(root, cell_id, loader, primary, scores, restricted, stratacounts, out_root=out_root,
                         fixed_json_path=os.path.join(out_root, 'p4-%s.fixed.json' % cell_id))
        log('bootstrap: done')
    except FileExistsError:
        log('bootstrap: complete, kept')
    readout = os.path.join(final, 'cell_readout.json')                  # (7)
    if not os.path.exists(readout):
        c = SM.read_cell(final)
        out = dict(cell_id=cell_id, design=design, K1=SM.k1_verdict({cell_id: c}))
        if design == 'pooled_public':
            c['run']['backbone'] = None
            out['K5'] = SM.k5_verdict({cell_id: c})
            if primary:
                out['K3'] = SM.k3_reading(c)
                out['H3'] = SM.h3_reading(c)
        with open(readout + '.part', 'w') as fh:
            json.dump(out, fh, indent=1, default=str)
        os.replace(readout + '.part', readout)
    log('readout: ' + readout)
    return final


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('cell')
    c.add_argument('--root', required=True)
    c.add_argument('--cell', required=True)
    c.add_argument('--scores', required=True)
    c.add_argument('--restricted')
    c.add_argument('--stratacounts', required=True, help='strata_counts output csv; its sha256 must equal the STRATACOUNTS manifest row')
    c.add_argument('--metadata-json', help='Table 1 metadata JSON (DATA_AUDIT s.1 and s.3), committed before the first Table 1 run')
    c.add_argument('--primary', action='store_true', help='primary cell (named by the controller file, not chosen here): B = 2,000')
    c.add_argument('--out-root')
    s = sub.add_parser('summary')
    s.add_argument('--root', required=True)
    s.add_argument('--runs-dir', required=True)
    s.add_argument('--out-dir', required=True)
    s.add_argument('--primary-cell')
    h = sub.add_parser('share')
    h.add_argument('--run-dir', required=True)
    h.add_argument('--out-dir', required=True)
    a = ap.parse_args(argv)
    if a.cmd == 'cell':
        print(run_pipeline(a.root, a.cell, a.scores, a.restricted, a.stratacounts, a.out_root, a.metadata_json, a.primary))
    elif a.cmd == 'share':
        print(json.dumps(SM.publish_cell(a.run_dir, a.out_dir), indent=1))
    else:
        print(json.dumps(SM.summarize(a.root, a.runs_dir, a.out_dir, a.primary_cell), indent=1, default=str)[:2000])


if __name__ == '__main__':
    main()
