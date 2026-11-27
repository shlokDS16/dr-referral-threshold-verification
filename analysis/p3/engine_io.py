"""P4 analysis engine, part 4: input and output helpers that the real-cell runs use (parquet loader, fixed-threshold JSON writer and
reader). Split out of the CLI bodies so that they can be tested on a tiny synthetic parquet (RT7 item 5). CPU only; python -I.
These helpers read no label by themselves beyond the columns named in COLS; the freeze check runs in engine.run_cell before
any loader is called.
"""
import sys, os, json
sys.path.append(r"<HOME>\AppData\Roaming\Python\Python314\site-packages")

COLS = ['dataset', 'patient_id', 'camera', 'icdr_grade', 'train_excluded', 'logit_k2', 'run_id', 'oof', 'fold', 'split_role']


def load_rows(scores_path, restricted_path, run_id):
    """Image rows of one run_id from the score bank parquet (and the restricted parquet when given): the nine columns the engine
    reads, filtered on run_id, concatenated. Same behavior as the former CLI loaders of engine.py and engine_boot.py."""
    import pandas as pd
    frames = [pd.read_parquet(scores_path, columns=COLS)]
    if restricted_path:
        frames.append(pd.read_parquet(restricted_path, columns=COLS))
    return pd.concat([f[f['run_id'] == run_id] for f in frames])


def write_fixed_json(path, cell_id, thresholds, strata):
    """Write the per-stratum fixed thresholds {stratum: {youden, default05}} for one cell (the source thresholds are cell-level;
    the same two numbers apply to every stratum of the cell), plus a '_meta' entry. Refuses to overwrite."""
    if os.path.exists(path):
        raise FileExistsError(path)
    body = {s: {'youden': float(thresholds['youden']), 'default05': float(thresholds['default05'])} for s in strata}
    body['_meta'] = {'cell_id': cell_id, 'unit': thresholds.get('unit'), 'n_units': thresholds.get('n_units')}
    with open(path + '.part', 'w') as fh:
        json.dump(body, fh, indent=1, sort_keys=True)
    os.replace(path + '.part', path)                           # a crash never leaves a half-written threshold file


def read_fixed_json(path):
    """Read a file written by write_fixed_json: {stratum: {youden, default05}}; keys starting with '_' are dropped."""
    with open(path) as fh:
        body = json.load(fh)
    return {k: {'youden': float(v['youden']), 'default05': float(v['default05'])} for k, v in body.items() if not k.startswith('_')}


META_KEYS = ('camera', 'country', 'grading_scheme', 'leakage_screen', 'ungradable')
STRATUM_NAMES = ('DeepDRiD', 'BRSET-Canon', 'BRSET-Nikon', 'mBRSET')


def read_metadata_json(path):
    """Table 1 metadata (D-S07-7 b): a JSON {stratum: {camera, country, grading_scheme, leakage_screen[, ungradable]}} from
    DATA_AUDIT.md s.1 and s.3, committed before the first Table 1 run. Returns (metadata, ungradable, sha256 of the file).
    Unknown stratum or key names are refused; the file's digest is recorded by the caller."""
    import hashlib
    raw = open(path, 'rb').read()
    body = json.loads(raw.decode('utf-8'))
    meta, ung = {}, {}
    for s, v in body.items():
        if s not in STRATUM_NAMES:
            raise ValueError('metadata JSON: unknown stratum %r' % s)
        bad = [k for k in v if k not in META_KEYS]
        if bad:
            raise ValueError('metadata JSON: unknown key(s) %s for %s' % (bad, s))
        meta[s] = {k: str(x) for k, x in v.items() if k != 'ungradable'}
        if 'ungradable' in v:
            ung[s] = v['ungradable']
    return meta, ung, hashlib.sha256(raw).hexdigest()
