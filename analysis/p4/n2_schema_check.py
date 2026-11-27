"""N2 schema check (REDTEAM_P3_E8s5.md N2; DEVIATIONS D-S07-7 d): column names and value ranges of the score-bank files a
cell reads, NO label column read (icdr_grade, gradable, has_label are never loaded). Counts 1-10 are printed as S (OI-017).
Usage: python -I analysis/p4_n2_schema_check.py <parquet> <run_id> [<parquet> ...]  (pairs)."""
import sys
sys.path.append(r"<HOME>\AppData\Roaming\Python\Python314\site-packages")
import pyarrow.parquet as pq

LABELS = {'icdr_grade', 'gradable', 'has_label'}
def s(n):
    return 'S' if 1 <= n <= 10 else str(n)
args = sys.argv[1:]
for path, rid in zip(args[0::2], args[1::2]):
    f = pq.ParquetFile(path)
    names = f.schema_arrow.names
    print('FILE', path); print(' columns:', names)
    cols = [c for c in ('run_id', 'dataset', 'split_role', 'oof', 'fold', 'logit_k2', 'camera') if c in names]
    assert not (set(cols) & LABELS)
    t = pq.read_table(path, columns=cols, filters=[('run_id', '=', rid)]).to_pandas()
    print(' run_id', rid, 'rows', s(len(t)))
    for (ds, sr, oo, fo), g in t.groupby(['dataset', 'split_role', 'oof', 'fold'], dropna=False):
        print('  dataset=%s split_role=%s oof=%s fold=%s rows=%s logit_k2 [%.3f, %.3f] finite=%s' % (
            ds, sr, oo, fo, s(len(g)), g['logit_k2'].min(), g['logit_k2'].max(), bool(g['logit_k2'].notna().all())))
