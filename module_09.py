###########################################
## Maurer's "Universal Statistical" Test ##
###########################################

import math
import numpy as np
from functools import lru_cache
from scipy.special import erfc

#minimum n for each L, and E(f_n), variance as printed by NIST
MIN_N = {6: 387_840, 7: 904_960, 8: 2_068_480, 9: 4_654_080, 10: 10_342_400, 11: 22_753_280,
         12: 49_643_520, 13: 107_560_960, 14: 231_669_760, 15: 496_435_200, 16: 1_059_061_760}
NIST_TABLE = {6: (5.2177052, 2.954), 7: (6.1962507, 3.125), 8: (7.1836656, 3.238),
              9: (8.1764248, 3.311), 10: (9.1723243, 3.356), 11: (10.170032, 3.384),
              12: (11.168765, 3.401), 13: (12.168070, 3.410), 14: (13.167693, 3.416),
              15: (14.167488, 3.419), 16: (15.167379, 3.421)}


@lru_cache(maxsize=None)
def expected_and_variance(L):
    p = 2.0 ** -L
    a = np.arange(1, int(60 / p) + 2, dtype=np.float64)
    w = p * np.exp((a - 1) * np.log1p(-p))
    lg = np.log2(a)
    mean = float((w * lg).sum())
    return mean, float((w * lg * lg).sum() - mean ** 2)


def MaurerUniversal(e, L=None, Q=None, exact=False):
    n = len(e)
    if set(e) - {"0", "1"}:
        raise ValueError("e must be a string of '0' and '1'.")
    if L is None:
        if n < MIN_N[6]:
            raise ValueError(f"The test needs n >= {MIN_N[6]}.")
        L = max(l for l in MIN_N if n >= MIN_N[l])
    if Q is None:
        Q = 10 * 2 ** L
    nb = n // L                      
    K = nb - Q
    if K <= 0:
        raise ValueError("n is too small for these parameters (K <= 0).")

    bits = np.frombuffer(e[:nb * L].encode(), dtype=np.uint8) - 48
    b = bits.reshape(nb, L).astype(np.int64) @ (1 << np.arange(L - 1, -1, -1))

    idx = np.argsort(b, kind="stable")
    same = np.concatenate(([False], b[idx][1:] == b[idx][:-1]))
    prev = np.where(same, np.concatenate(([0], idx[:-1] + 1)), 0)
    A = np.empty(nb)
    A[idx] = (idx + 1) - prev
    f = float(np.log2(A[Q:]).mean())

    mu, var = NIST_TABLE[L] if (L in NIST_TABLE and not exact) else expected_and_variance(L)
    c = 0.7 - 0.8 / L + (4 + 32 / L) * K ** (-3 / L) / 15
    sigma = c * math.sqrt(var / K)
    return f, float(erfc(abs(f - mu) / (math.sqrt(2) * sigma)))