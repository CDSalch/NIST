##################################################
## Tests for the Longest-Run-of-Ones in a Block ##
##################################################

import numpy as np
from functools import lru_cache
from scipy.special import gammaincc


PARAMS = {8: (1, 3, 16), 128: (4, 5, 49), 10000: (10, 6, 75)}

NIST_PI = {
    8:     [0.2148, 0.3672, 0.2305, 0.1875],
    128:   [0.1174, 0.2430, 0.2493, 0.1752, 0.1027, 0.1124],
    10000: [0.0882, 0.2092, 0.2483, 0.1933, 0.1208, 0.0675, 0.0727],
}


def exact_pi(M, k0, K):
    def cdf(k):
        v = np.zeros(k + 1)
        v[0] = 1.0
        for _ in range(M):
            w = np.empty(k + 1)
            w[0] = 0.5 * v.sum()
            w[1:] = 0.5 * v[:-1]
            v = w
        return v.sum()
    c = [cdf(k0 + i) for i in range(K)]
    return tuple([c[0]] + [c[i] - c[i - 1] for i in range(1, K)] + [1 - c[-1]])

def LongestRunOfOnes(e, M=None, exact=False):
    n = len(e)
    if n < 128:
        raise ValueError("Le test demande n >= 128.")
    if M is None:
        M = 8 if n < 6272 else 128 if n < 750_000 else 10000
    if M not in PARAMS:
        raise ValueError(f"M doit etre dans {list(PARAMS)}.")
    k0, K, N = PARAMS[M]
    if N * M > n:
        raise ValueError(f"M = {M} demande n >= {N * M}.")
    pi = exact_pi(M, k0, K) if exact else NIST_PI[M]

    freq = [0] * (K + 1)
    for i in range(N):                       
        block = e[i * M:(i + 1) * M]
        longest = max(map(len, block.split("0")))
        freq[min(max(longest - k0, 0), K)] += 1

    chi2 = sum((f - N * p) ** 2 / (N * p) for f, p in zip(freq, pi))
    return chi2, float(gammaincc(K / 2, chi2 / 2))