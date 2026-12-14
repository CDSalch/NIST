###################################
## Frequency Test within a Block ##
###################################

from math import sqrt, erfc

def Runs(e):
    n = len(e)
    
    pi = sum(int(i) for i in e)/n
    
    tau = 2/sqrt(n)
    
    if abs(pi- 1/2) >= tau :
        return 0.0, 0.0
    
    
    V_obs = 1 + sum(1 for k in range(len(e) - 1) if e[k] != e[k + 1])

    pvalue = erfc ( (abs(V_obs - 2*n*pi*(1-pi))) / (2*sqrt(2*n)*pi*(1-pi)))
    
    return V_obs, pvalue