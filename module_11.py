#################
## Serial Test ##
#################

import math
import numpy as np
from scipy.special import gammaincc


def pattern_counts(bits, m):
    n = len(bits)
    ext = np.concatenate((bits, bits[:m - 1])).astype(np.int64)    
    idx = np.zeros(n, dtype=np.int64)
    for j in range(m):
        idx = (idx << 1) | ext[j:j + n]
    return np.bincount(idx, minlength=2 ** m).astype(np.float64)


def psi_squared(v):
    k = int(round(math.log2(len(v))))
    if k <= 0:
        return 0.0
    expected = v.sum() / 2 ** k
    return float(((v - expected) ** 2).sum() / expected)    


def Serial(e, m=None, strict=True, return_stats=False):
    n = len(e)
    if set(e) - {"0", "1"}:
        raise ValueError("e must be a string of '0' and '1'.")
    max_m = int(math.floor(math.log2(n))) - 3 if n > 1 else 0
    if m is None:
        m = min(max_m, 16)
    if m < 2:
        raise ValueError("m must be at least 2 (here the sequence is too short, or m is too small).")
    if strict and m > max_m:
        raise ValueError(f"NIST requires m < floor(log2 n) - 2, i.e. m <= {max_m} for n = {n}.")

    bits = np.frombuffer(e.encode(), dtype=np.uint8) - 48
    v_m = pattern_counts(bits, m)
    v_m1 = v_m.reshape(-1, 2).sum(axis=1)      # counts of (m-1)-bit patterns: v(u) = v(u0) + v(u1)
    v_m2 = v_m1.reshape(-1, 2).sum(axis=1)     # counts of (m-2)-bit patterns
    psi_m, psi_m1, psi_m2 = psi_squared(v_m), psi_squared(v_m1), psi_squared(v_m2)

    d1 = psi_m - psi_m1
    d2 = psi_m - 2 * psi_m1 + psi_m2
    p1 = float(gammaincc(2 ** (m - 2), d1 / 2))
    p2 = float(gammaincc(2 ** (m - 3), d2 / 2))
    if return_stats:
        return p1, p2, (psi_m, psi_m1, psi_m2)
    return p1, p2