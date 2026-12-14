###################################
## Cumulative Sums (Cusums) Test ##
###################################

from math import sqrt
import numpy as np
from scipy.stats import norm


def CumulativeSums(e, mode=0):
    n = len(e)
    X = np.array([2 * int(bit) - 1 for bit in e])
    if mode == 1:
        X = X[::-1]

    z = int(np.max(np.abs(np.cumsum(X))))
    rn = sqrt(n)

    k_min1, k_max = int((-n / z + 1) / 4), int((n / z - 1) / 4)
    k_min2 = int((-n / z - 3) / 4)

    s1 = sum(norm.cdf((4 * k + 1) * z / rn) - norm.cdf((4 * k - 1) * z / rn)
             for k in range(k_min1, k_max + 1))
    s2 = sum(norm.cdf((4 * k + 3) * z / rn) - norm.cdf((4 * k + 1) * z / rn)
             for k in range(k_min2, k_max + 1))

    return z, 1 - s1 + s2