############################
## Random Excursions Test ##
############################

import warnings
import numpy as np
from scipy.special import gammaincc


def RandomExcursions(e, min_cycles=500):
    n = len(e)
    X = np.array([2 * int(bit) - 1 for bit in e])
    S = np.concatenate(([0], np.cumsum(X), [0]))

    zeros = np.flatnonzero(S == 0)
    J = len(zeros) - 1
    if J < min_cycles:
        warnings.warn(f"J = {J} < {min_cycles}: the test is not valid for this sequence.")

    states = [-4, -3, -2, -1, 1, 2, 3, 4]
    nu = {x: np.zeros(6) for x in states}
    for a, b in zip(zeros[:-1], zeros[1:]):
        cycle = S[a + 1:b]
        for x in states:
            nu[x][min(np.count_nonzero(cycle == x), 5)] += 1

    results = {}
    for x in states:
        ax = abs(x)
        pi = np.empty(6)
        pi[0] = 1 - 1 / (2 * ax)
        for k in range(1, 5):
            pi[k] = (1 / (4 * ax ** 2)) * (1 - 1 / (2 * ax)) ** (k - 1)
        pi[5] = (1 / (2 * ax)) * (1 - 1 / (2 * ax)) ** 4

        chi2 = np.sum((nu[x] - J * pi) ** 2 / (J * pi))
        results[x] = (chi2, gammaincc(5 / 2, chi2 / 2))

    return J, results