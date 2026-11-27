import numpy as np

def TDMA(a,b,c,d):
    a = np.array(a,dtype=float,copy=True)
    b = np.array(b,dtype= float,copy = True)
    c = np.array(c,dtype=float,copy = True)
    d = np.array(d,dtype=float,copy = True)
    n = len(b)
    assert len(a)==n and len(c)==n,"a和c必须是n阶array"
    assert a[0]==0 and c[-1]==0,"a的第一项为0,c的最后一项为0"
    if len(d)!=n:
        raise ValueError("d的长度不匹配!")

    ## Forward Elimination
    P,Q = np.zeros(n),np.zeros(n)
    P[0] = c[0]/b[0]
    Q[0] = d[0]/b[0]
    for i in range(1,n):
        P[i] = c[i]/(b[i]-a[i]*P[i-1])
        Q[i] = (d[i]-a[i]*Q[i-1])/(b[i]-a[i]*P[i-1])

    ##Back Substitution
    x = np.zeros(n)
    x[n-1] = Q[n-1]
    for j in range(n-2,-1,-1):
        x[j] = Q[j] - P[j]*x[j+1]
    return x,P,Q
