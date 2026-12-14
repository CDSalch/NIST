############################
## Linear Complexity Test ##
############################

import numpy as np
from scipy.special import gammaincc


PI = (1 / 96, 1 / 32, 1 / 8, 1 / 2, 1 / 4, 1 / 16, 1 / 48)
BOUNDS = (-2.5, -1.5, -0.5, 0.5, 1.5, 2.5)


def berlekamp_massey(bits):
    c, b = 1, 1          
    L, m = 0, -1         
    h = 0                
    for N, s in enumerate(bits):
        h = (h << 1) | int(s)
        if bin(c & h).count("1") & 1:        
            t = c
            c ^= b << (N - m)
            if 2 * L <= N:
                L, m, b = N + 1 - L, N, t
    return L


def LinearComplexity(e, M=500, strict=True):

    n = len(e)
    if set(e) - {"0", "1"}:
        raise ValueError("e must be a string of '0' and '1'.")
    N = n // M
    if strict and not 500 <= M <= 5000:
        raise ValueError("NIST recommends 500 <= M <= 5000.")
    if strict and N < 200:
        raise ValueError(f"NIST recommends N >= 200 blocks (here N = {N}); use a longer sequence or a smaller M.")
    if N == 0:
        raise ValueError("n is smaller than M.")

    mu = M / 2 + (9 + (-1) ** (M + 1)) / 36 - (M / 3 + 2 / 9) * 2.0 ** -M
    sign = (-1) ** M

    v = [0] * 7
    for i in range(N):
        L = berlekamp_massey(e[i * M:(i + 1) * M])
        T = sign * (L - mu) + 2 / 9
        v[int(np.searchsorted(BOUNDS, T, side="left"))] += 1

    chi2 = sum((vi - N * p) ** 2 / (N * p) for vi, p in zip(v, PI))
    return chi2, float(gammaincc(3, chi2 / 2))