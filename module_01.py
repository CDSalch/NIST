##############################
## Frequency (Monobit) Test ##
##############################

from math import sqrt, erfc

    
def Frequency(e):
    n = len(e)
    
    s_n = 0
    
    for i in e : 
        s_n += 2*int(i)-1 

    s_obs = abs(s_n)/sqrt(n)
    
    return s_obs, erfc(s_obs/sqrt(2))
