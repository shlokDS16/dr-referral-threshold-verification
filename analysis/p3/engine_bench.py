"""Timing benchmark of the P4 engine on SYNTHETIC strata (PREREG_P3.md s.8 compute plan; ENGINE_SPEC_P4.md s.6 item 8).
Strata shapes follow runs/verify-k1-synthetic/console.txt (n*_s = 573, 604, 160, 75 for Canon, Nikon, mBRSET, DeepDRiD; these
come from PILOT aggregates and are illustrative). The prevalence is the one whose n*_s equals the listed value; the stratum sizes N
below are MADE-UP illustrative sizes (the real N_s is unknown before P4). No real file is read.
Usage: python -I analysis/p3/engine_bench.py <out.json> [--boot-b 8] [--cells 34]
Reduced-bootstrap rule: the bootstrap is timed at a small B and extrapolated linearly in B (stated in the report).
"""
import sys, os, json, time, tracemalloc
sys.path.append(r"<HOME>\AppData\Roaming\Python\Python314\site-packages")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import engine as E
import engine_boot as EB
import risk_exact as R

SHAPES = {'BRSET-Canon': (7000, 573), 'BRSET-Nikon': (3000, 604), 'mBRSET': (5000, 160), 'DeepDRiD': (1500, 75)}  # (illustrative N, n*)


def pi_for_nstar(target):
    lo, hi = 0.01, 0.9
    for _ in range(40):
        mid = (lo + hi) / 2
        if R.nstar(mid) > target:
            lo = mid
        else:
            hi = mid
    return hi


def make(name, seed):
    N, ns = SHAPES[name]
    pi = pi_for_nstar(ns)
    K = int(round(pi * N))
    rng = np.random.default_rng(seed)
    ref = np.zeros(N, bool)
    ref[:K] = True
    sc = np.where(ref, rng.normal(1.5, 1, N), rng.normal(-1, 1, N))
    t0 = float(np.sort(sc[ref])[K // 10 + max(1, K // 100)])       # slightly conservative t0, as a made-up source threshold
    return sc, ref, t0


def main():
    out = sys.argv[1]
    if os.path.exists(out):
        raise SystemExit('refusing to overwrite ' + out)
    boot_b = int(sys.argv[sys.argv.index('--boot-b') + 1]) if '--boot-b' in sys.argv else 8
    ncells = int(sys.argv[sys.argv.index('--cells') + 1]) if '--cells' in sys.argv else 34
    res = dict(note='synthetic illustrative shapes; see module docstring', strata={}, boot={})
    tracemalloc.start()
    t_cell = 0.0
    for i, name in enumerate(E.STRATA):
        sc, ref, t0 = make(name, i)
        t = time.time()
        rows, pop = E.run_stratum(name, sc, ref, t0, i, 0, 'bench')
        dt = time.time() - t
        t_cell += dt
        res['strata'][name] = dict(N=pop['N'], K=pop['K'], n_star=pop['n_star'], n_used=pop['n_used'], seconds=dt,
                                   M_used={str(m['n']): [m['M_prob'], m['M_delta']] for m in pop['M']}, rows=len(rows))
        print(name, round(dt, 1), 's', pop['n_used'], flush=True)
    res['engine_cell_seconds'] = t_cell
    # bootstrap timing at reduced B
    for label, (B, Mi) in (('primary_settings', EB.settings(True)), ('other_settings', EB.settings(False))):
        tot = 0.0
        per = {}
        for i, name in enumerate(E.STRATA):
            sc, ref, t0 = make(name, i)
            n_list, ns, below = E.n_grid(len(sc), int(ref.sum()))
            t = time.time()
            EB.bootstrap_stratum(sc, ref, t0, n_list, i, 0, boot_b, Mi)
            dt = time.time() - t
            per[name] = dt / boot_b * B           # linear extrapolation in B
            tot += per[name]
        res['boot'][label] = dict(B=B, M_inner=Mi, timed_B=boot_b, extrapolated_seconds_all_strata=tot, per_stratum=per)
        print('boot', label, round(tot, 1), flush=True)
    cur, peak = tracemalloc.get_traced_memory()
    res['tracemalloc_peak_mb'] = peak / 1e6
    primary = res['boot']['primary_settings']['extrapolated_seconds_all_strata']
    other = res['boot']['other_settings']['extrapolated_seconds_all_strata']
    res['extrapolation'] = dict(cells=ncells,
                                engine_hours=ncells * t_cell / 3600.0,
                                bootstrap_hours=(primary + (ncells - 1) * other) / 3600.0,
                                total_hours=(ncells * t_cell + primary + (ncells - 1) * other) / 3600.0)
    with open(out, 'w') as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res['extrapolation']))


if __name__ == '__main__':
    main()
