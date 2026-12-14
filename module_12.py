##############################
## Approximate Entropy Test ##
##############################

from math import log
from collections import Counter
from scipy.special import gammaincc


def phi(e, k):
    n = len(e)
    ext = e + e[:k - 1]
    counts = Counter(ext[i:i + k] for i in range(n))
    return sum((c / n) * log(c / n) for c in counts.values())


def ApproximateEntropy(e, m=10):
    n = len(e)

    apen = phi(e, m) - phi(e, m + 1)
    chi2 = 2 * n * (log(2) - apen)
    p_value = gammaincc(2 ** (m - 1), chi2 / 2)

    return chi2, p_value