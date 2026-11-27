"""Shared helpers of the FR-A-S21 post hoc analyses (research/plan/EXPLORATORY.md rows L1, CHK, X-25..X-28).
Run every script with python -I. Reads frozen files only; writes a new runs/s21-* folder and appends tables/summary_s21.csv."""
import sys, os, csv, json, time, hashlib, subprocess, platform

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
FAM = os.path.dirname(ROOT)
# (local package path removed in the public copy)
sys.path.insert(0, os.path.join(ROOT, 'analysis', 'p3'))
sys.path.insert(0, os.path.join(ROOT, 'analysis', 'p5'))
TABLES = os.path.join(ROOT, 'tables')
RUNS = os.path.join(ROOT, 'runs')
SB = os.path.join(FAM, 'shared', 'scorebank')
LEDGER = os.path.join(TABLES, 'summary_s21.csv')
BACKBONES = ('convnext_tiny', 'effv2s', 'dinov2_vitb14', 'retfound')
STRATA = ('DeepDRiD', 'BRSET-Canon', 'BRSET-Nikon', 'mBRSET')
SKEY = {'DeepDRiD': 'deepdrid', 'BRSET-Canon': 'brset_canon', 'BRSET-Nikon': 'brset_nikon', 'mBRSET': 'mbrset'}
COHORT = {'DeepDRiD': 'deepdrid', 'BRSET-Canon': 'BRSET-Canon', 'BRSET-Nikon': 'BRSET-Nikon', 'mBRSET': 'mBRSET'}
PRIMARY = 'D2-effv2s-s0'


def read_csv(path):
    with open(path, encoding='utf-8', newline='') as fh:
        return list(csv.DictReader(fh))


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def d2_cells():
    """The 14 declared D2 cells in declared order, each with its frozen run.json."""
    cells = read_csv(os.path.join(ROOT, 'research', 'prereg', 'CELLS_DECLARED.csv'))
    out = []
    for c in cells:
        if c['design'] != 'pooled_public':
            continue
        with open(os.path.join(RUNS, 'p4-' + c['cell_id'], 'run.json')) as fh:
            c['run'] = json.load(fh)
        c['rid'] = os.path.basename(c['source_run_dir'].replace('\\', '/'))
        out.append(c)
    assert len(out) == 14, 'expected 14 D2 cells'
    return out


def n_used(run, stratum):
    p = [q for q in run['populations'] if q['aggregator'] == 'max' and q['stratum'] == stratum]
    assert len(p) == 1
    return min(int(p[0]['n_star']), int(p[0]['N']) // 2)


def engine_rows(cell_id, stratum):
    return read_csv(os.path.join(RUNS, 'p4-' + cell_id, 'engine_%s.csv' % stratum))


def one(rows, **kw):
    m = [r for r in rows if all(str(r[k]) == str(v) for k, v in kw.items())]
    assert len(m) == 1, 'expected one row, got %d for %s' % (len(m), sorted(kw))
    return m[0]


def target_tables(c):
    """Patient-max tables of a D2 cell through the frozen engine loader; the used rows must hash to the frozen run's digest."""
    import engine as E, engine_io
    bb = c['backbone']
    d = engine_io.load_rows(os.path.join(SB, 'scores', bb + '__pooled_public.parquet'),
                            os.path.join(SB, 'data_restricted', 'scores', bb + '__pooled_public.parquet'), c['rid'])
    assert E.used_rows_sha256(d, None) == c['run']['target_rows_sha256'], 'target rows differ from the frozen run'
    E.check_target_schema(d, c['design'], None)
    tables, _ = E.patient_tables(d, None)
    return tables['max']


class Run:
    def __init__(self, name):
        self.final = os.path.join(RUNS, name)
        self.dir = self.final + '.partial'
        if os.path.exists(self.final) or os.path.exists(self.dir):
            raise SystemExit('run folder exists, not overwritten: ' + name)
        os.makedirs(self.dir)
        self.t0 = time.time()
        self.name = name
        self.log('start %s' % time.strftime('%a %b %d %H:%M:%S %Y'))

    def log(self, msg):
        print(msg, flush=True)
        with open(os.path.join(self.dir, 'log.txt'), 'a', encoding='utf-8') as fh:
            fh.write(msg + '\n')

    def write_json(self, name, obj):
        with open(os.path.join(self.dir, name), 'w', encoding='utf-8') as fh:
            json.dump(obj, fh, indent=1)

    def close(self, script, inputs=(), extra=None, rows=None, passed=True):
        import numpy, scipy, pandas
        try:
            commit = subprocess.run(['git', '-C', ROOT, 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
        except OSError:
            commit = ''
        if rows is not None and passed:
            check_new(rows)
            write_ledger(os.path.join(self.dir, 'results.csv'), rows, 'w')
        secs = round(time.time() - self.t0, 1)
        cfg = dict(script=os.path.relpath(script, ROOT), script_sha256=sha(script), common_sha256=sha(__file__),
                   inputs={os.path.relpath(p, FAM): sha(p) for p in inputs}, git_head=commit, python=platform.python_version(),
                   numpy=numpy.__version__, scipy=scipy.__version__, pandas=pandas.__version__, argv=sys.argv[1:],
                   passed=bool(passed), wall_seconds=secs, date=time.strftime('%a %b %d %H:%M:%S %Y'))
        cfg.update(extra or {})
        self.write_json('config.json', cfg)
        self.log('passed=%s wall_seconds=%s ledger_rows=%d' % (passed, secs, len(rows or []) if passed else 0))
        os.replace(self.dir, self.final)
        if rows is not None and passed:
            write_ledger(LEDGER, rows, 'a')


def header():
    with open(os.path.join(TABLES, 'summary.csv'), encoding='utf-8', newline='') as fh:
        return next(csv.reader(fh))


def check_new(rows):
    have = set()
    import glob
    for p in glob.glob(os.path.join(TABLES, 'summary*.csv')):
        have |= {r['key'] for r in read_csv(p)}
    keys = [r['key'] for r in rows]
    dup = [k for k in keys if k in have] + [k for k in set(keys) if keys.count(k) > 1]
    assert not dup, 'duplicate ledger keys: %s' % dup[:5]


def write_ledger(path, rows, mode):
    new = mode == 'w' or not os.path.exists(path)
    with open(path, mode, encoding='utf-8', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=header(), lineterminator='\n', restval='')
        if new:
            w.writeheader()
        w.writerows(rows)


def row(key, value, run_name, analysis, desc, rounding, unit, cohort='deepdrid', lo='', hi='', method='', cell_id='',
        backbone='', seed='', aggregator='max', n=''):
    return dict(key=key, value='' if value is None else (value if isinstance(value, str) else repr(float(value))),
                ci_low='' if lo == '' else repr(float(lo)), ci_high='' if hi == '' else repr(float(hi)), interval_method=method,
                status='exploratory', label='exploratory, post hoc', family_id='F-EXPL-S21', cohort=cohort, cell_id=cell_id,
                design='pooled_public' if analysis != 'X-28' else 'deepdrid_src', backbone=backbone, seed=seed,
                aggregator=aggregator, n_used=n, unit=unit, source_file='runs/%s/results.csv' % run_name, run_id=run_name,
                estimand_version='EXPLORATORY %s (FR-A-S21)' % analysis, support_rule='exploratory', description=desc,
                rounding=rounding)
