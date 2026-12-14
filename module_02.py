###################################
## Frequency Test within a Block ##
###################################

from scipy.special import gammainc
    
def BlockFrequency(M, n, e):
    N = len(e) // M

    blocks = [e[i*M:(i+1)*M] for i in range(N)]

    pi = [sum(int(bit) for bit in block) / M for block in blocks]

    chi2_obs = 4 * M * sum((i - 1/2)**2 for i in pi)
    
    return chi2_obs, float(1-gammainc(N/2, chi2_obs/2))