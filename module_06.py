################################################
## Discrete Fourier Transform (Spectral) Test ##
################################################

from math import sqrt, log, erfc
from scipy.fft import rfft
import numpy as np


def convert_sequence(e):
    return [2 * int(bit) - 1 for bit in e]


def DiscreteFourierTransform(e, kappa=3.8):
    n = len(e)
    X = np.array([2 * int(bit) - 1 for bit in e])

    M = np.abs(rfft(X))[:n // 2]
    T = sqrt(-log(0.05) * n)

    N0 = 0.95 * n / 2
    N1 = np.count_nonzero(M < T)

    d = float((N1 - N0) / sqrt(n * 0.95 * 0.05 / kappa))
    p_value = float(erfc(abs(d) / sqrt(2)))

    return d, p_value
    