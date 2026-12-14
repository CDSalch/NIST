####################################
## Random Excursions Variant Test ##
####################################

import warnings
from math import erfc, sqrt
import numpy as np


def RandomExcursionsVariant(e, min_cycles=500):
    X = np.array([2 * int(bit) - 1 for bit in e])
    S = np.concatenate(([0], np.cumsum(X), [0]))

    J = np.count_nonzero(S == 0) - 1
    if J < min_cycles:
        warnings.warn(f"J = {J} < {min_cycles}: the test is not valid for this sequence.")

    results = {}
    for x in list(range(-9, 0)) + list(range(1, 10)):
        xi = np.count_nonzero(S == x)
        p_value = erfc(abs(xi - J) / sqrt(2 * J * (4 * abs(x) - 2)))
        results[x] = (xi, p_value)

    return J, results
    