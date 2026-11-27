"""CHK: hypergeom.cdf(r_k - 1, K, K//10 + 1, k) <= 0.05 + 1e-12 for every analyzed referable total K and every k = 29..K.
Output is pass/fail only: no total, no k, no count of totals, no hash of a count file, no exception text (OI-017/OI-022)."""
import sys, os, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s21common as C
import numpy as np
from scipy.stats import hypergeom
import risk_exact as R

NAME = 's21-boundcheck'
EXPR = 'hypergeom.cdf(r_k - 1, K, K//10 + 1, k) <= 0.05 + 1e-12, all analyzed strata and all k from 29 to K'


def check():
    assert R.KMIN == 29
    runs = [d for d in glob.glob(os.path.join(C.RUNS, 'p4-D[0-9]-*')) if os.path.isfile(os.path.join(d, 'run.json'))]
    totals = set()
    for d in runs:
        tab = C.read_csv(os.path.join(d, 'table1.csv'))
        assert tab
        totals |= {int(r['K_referable']) for r in tab}
    assert runs and totals
    rk, ok = {}, True
    for K in totals:
        ks = np.arange(R.KMIN, K + 1)
        if not len(ks):
            continue
        for k in ks:
            if int(k) not in rk:
                rk[int(k)] = R.r_of_k(int(k))
        r = np.array([rk[int(k)] for k in ks])
        v = hypergeom.cdf(r - 1, K, K // 10 + 1, ks)
        ok = ok and bool(np.all(v <= 0.05 + 1e-12))      # NaN compares False, so it fails the check
    return ok


def main():
    run = C.Run(NAME)
    try:
        ok = check()
    except BaseException as e:                           # message and traceback could carry a total
        run.log('CHK: ERROR (%s)' % type(e).__name__)
        raise SystemExit(2)
    run.log('CHK: %s' % ('PASS' if ok else 'FAIL'))
    run.write_json('result.json', dict(check=EXPR, result='PASS' if ok else 'FAIL'))
    run.close(__file__, [os.path.join(C.ROOT, 'analysis', 'p3', 'risk_exact.py')], extra=dict(check_result='PASS' if ok else 'FAIL'),
              passed=ok)


if __name__ == '__main__':
    main()
