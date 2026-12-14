############################################
## Non-overlapping Template Matching Test ##
############################################

from scipy.special import gammaincc

def NonOverlappingTemplateMatching(e, template="000000001", N=8):


    n = len(e)
    m = len(template)
    M = n // N  

    W = []
    for j in range(N):
        block = e[j * M:(j + 1) * M]
        count = 0
        i = 0
        while i <= M - m:
            if block[i:i + m] == template:
                count += 1
                i += m
            else:
                i += 1
        W.append(count)

    mu = (M - m + 1) / 2**m
    sigma2 = M * (1 / 2**m - (2 * m - 1) / 2**(2 * m))

    chi2 = sum((w - mu) ** 2 for w in W) / sigma2
    p_value = gammaincc(N / 2, chi2 / 2)

    return chi2, float(p_value)

