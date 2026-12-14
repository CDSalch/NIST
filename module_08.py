########################################
## Overlapping Template Matching Test ##
########################################


import re
import numpy as np
from functools import lru_cache
from scipy.special import gammaincc

NIST_B, NIST_M, NIST_N, NIST_K = "1" * 9, 1032, 968, 5

NIST_PI = (0.364091, 0.185659, 0.139381, 0.100571, 0.070432, 0.139865)


@lru_cache(maxsize=None)
def exact_pi(B, M, K):
    m = len(B)
    nxt = np.zeros((m + 1, 2), dtype=int)
    for s in range(m + 1):
        for c in "01":
            word = B[:s] + c
            nxt[s, int(c)] = next(k for k in range(min(len(word), m), -1, -1)
                                  if word.endswith(B[:k]))
    P = np.zeros((m + 1, K + 1))              
    P[0, 0] = 1.0
    for _ in range(M):
        Q = np.zeros_like(P)
        for s in range(m + 1):
            for c in (0, 1):
                ns = nxt[s, c]
                if ns == m:                   
                    Q[ns, 1:] += 0.5 * P[s, :-1]
                    Q[ns, K] += 0.5 * P[s, K]
                else:
                    Q[ns, :] += 0.5 * P[s, :]
        P = Q
    return tuple(P.sum(axis=0))


def OverlappingTemplateMatching(e, B=NIST_B, M=NIST_M, N=NIST_N, K=NIST_K, exact=False):
    if len(e) < N * M:
        raise ValueError(f"The test needs n >= N*M = {N * M}.")
    if set(e) - {"0", "1"}:
        raise ValueError("e must be a string of '0' and '1'.")

    nist_params = (B, M, K) == (NIST_B, NIST_M, NIST_K)
    pi = NIST_PI if (nist_params and not exact) else exact_pi(B, M, K)

    pattern = re.compile(f"(?={B})")            
    v = [0] * (K + 1)
    for j in range(N):                           
        block = e[j * M:(j + 1) * M]
        count = sum(1 for _ in pattern.finditer(block))
        v[min(count, K)] += 1

    chi2 = sum((vi - N * p) ** 2 / (N * p) for vi, p in zip(v, pi))
    return chi2, float(gammaincc(K / 2, chi2 / 2))