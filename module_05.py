#############################
## Binary Matrix Rank Test ##
#############################

from math import exp

def rang_gf2_abandon(lignes):
    """Rank GF(2) of lines. Return None when 2 lines are dependent."""
    base = {}          
    dep = 0
    for r in lignes:
        while r:
            h = r.bit_length() - 1
            if h in base:
                r ^= base[h]
            else:
                base[h] = r
                break
        else:                      
            dep += 1
            if dep >= 2:
                return None
    return len(base)


def class_matrices(e, N, M=32, Q=32):

    full = min(M, Q)
    count = {"full": 0, "full-1": 0}

    for k in range(N):
        bloc = e[k * M * Q:(k + 1) * M * Q]          
        if M <= Q:
            lines = [int(bloc[i * Q:(i + 1) * Q], 2) for i in range(M)]
        else:                                         
            lines = [int(bloc[j::Q], 2) for j in range(Q)]

        rank = rang_gf2_abandon(lines)
        if rank == full:
            count["full"] += 1
        elif rank == full - 1:
            count["full-1"] += 1
    return count



def Rank(e, M = 32, Q= 32):   
    N = len(e) // (M * Q)

    count = class_matrices(e, N, M, Q)
    
    
    A = 0.2888*N
    B = 0.5776*N
    C = 0.1336*N
    
    chi2_obs = (count["full"] - A)**2 / A + (count["full-1"] - B)**2 / B + (N - count["full"] - count["full-1"] - C)**2 / C
    
    p_value = exp( - chi2_obs / 2  )
    
    return chi2_obs, p_value