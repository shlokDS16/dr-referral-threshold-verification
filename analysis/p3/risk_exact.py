"""Exact consumer's and producer's risk, validity and p_cert for the order-statistic rule and its randomized exact form.
Pure functions of (N, K, J, n); no data are read. PREREG_P3.md s.2-s.4.

Notation: stratum with N patients, K referable; J = referable patients with score < t0 (S(t0) = 1 - J/K).
n patients are drawn without replacement; k = referable among them ~ Hypergeometric(N, K, n) (binomial(n, K/N) limit
with finite=False). Rule: certificate iff k >= 29; r_k = largest r with BinomCDF(r-1; k, 0.10) <= 0.05; t_c = r_k-th smallest
referable calibration score. KEEP t0 iff t0 <= t_c iff (#sample referable below t0) <= r_k - 1. Ties only add flagged patients
(conservative for V and CR).
"""
import sys, os
sys.path.append(r"<HOME>\AppData\Roaming\Python\Python314\site-packages")  # D-PILOT-1 precedent for python -I
import numpy as np
from scipy.stats import binom, hypergeom

Q, DELTA, KMIN = 0.10, 0.05, 29


def r_of_k(k):
    """Largest r with BinomCDF(r-1; k, 0.10) <= 0.05; 0 means no certificate (k < 29)."""
    if k < KMIN:
        return 0
    r = 0
    while binom.cdf(r, k, Q) <= DELTA:
        r += 1
    return r


def lam_of_k(k):
    """Randomization weight on the (r_k+1)-th smallest score so that the failure probability is exactly 0.05."""
    r = r_of_k(k)
    p_r, p_r1 = binom.cdf(r - 1, k, Q), binom.cdf(r, k, Q)
    return (DELTA - p_r) / (p_r1 - p_r)


def b0_of_K(K):
    """S(t) < 0.90 iff more than 0.1 K referable are below t, i.e. at least floor(0.1 K) + 1."""
    return K // 10 + 1  # integer arithmetic: floor(0.1 K) without floating error


def k_dist(N, K, n, finite=True):
    ks = np.arange(0, min(n, K) + 1 if finite else n + 1)
    pk = hypergeom.pmf(ks, N, K, n) if finite else binom.pmf(ks, n, K / N)
    return ks, pk


def _cdf_below(x, K, J, k, finite):
    """P(#sample referable below t0 <= x) given k sampled referable."""
    return hypergeom.cdf(x, K, J, k) if finite else binom.cdf(x, k, J / K)


def risks(N, K, J, n, finite=True):
    """Returns dict with p_cert, V (P(S(t_R)<0.9|cert) for certify-always t_c), V_rand, PR, CR for the exact rule and the
    randomized exact rule (PR = P(k>=29 and t_c < t0); CR = P(k>=29 and keep); both unconditional on certificate)."""
    ks, pk = k_dist(N, K, n, finite)
    B0 = b0_of_K(K)
    out = dict(p_cert=0.0, V=0.0, V_rand=0.0, PR=0.0, PR_rand=0.0, CR=0.0, CR_rand=0.0)
    for k, p in zip(ks, pk):
        if k < KMIN or p <= 0:
            continue
        r = r_of_k(int(k))
        lam = lam_of_k(int(k))
        out['p_cert'] += p
        # validity: #sample referable among the bottom B0 population referable is <= r-1 (t_c lands above them)
        if finite:
            v0, v1 = hypergeom.cdf(r - 1, K, B0, k), hypergeom.cdf(r, K, B0, k)
        else:  # infinite-population limit: exactly q = 0.10
            v0, v1 = binom.cdf(r - 1, k, Q), binom.cdf(r, k, Q)
        out['V'] += p * v0
        out['V_rand'] += p * ((1 - lam) * v0 + lam * v1)
        # risks around t0: KEEP iff #below t0 <= r-1 (exact) or <= r (when the (r+1)-th score is used)
        f0, f1 = _cdf_below(r - 1, K, J, k, finite), _cdf_below(r, K, J, k, finite)
        out['CR'] += p * f0
        out['CR_rand'] += p * ((1 - lam) * f0 + lam * f1)
        out['PR'] += p * (1 - f0)
        out['PR_rand'] += p * ((1 - lam) * (1 - f0) + lam * (1 - f1))
    pc = out['p_cert']
    for key in ('V', 'V_rand'):
        out[key] = out[key] / pc if pc > 0 else float('nan')
    out['PR_given_cert'] = out['PR'] / pc if pc > 0 else float('nan')
    out['PR_rand_given_cert'] = out['PR_rand'] / pc if pc > 0 else float('nan')
    out['S_t0'] = 1 - J / K
    # the consumer's risk is the probability of KEEP when S(t0) < 0.90, and the producer's risk the probability of LOWER
    # when S(t0) >= 0.90; each is returned for every J and the caller reads the one that applies.
    out['applies'] = 'producer' if 10 * (K - J) >= 9 * K else 'consumer'  # integer form of S(t0) >= 0.90
    return out


def nstar(pi, target=0.95):
    """Smallest n with P(Binomial(n, pi) >= 29) >= target (PREREG_P3.md s.2)."""
    n = KMIN
    while binom.sf(KMIN - 1, n, pi) < target:
        n += 1
    return n


if __name__ == '__main__':
    N, K, J, n = (int(x) for x in sys.argv[1:5])
    for k_, v in risks(N, K, J, n).items():
        print(k_, v)
