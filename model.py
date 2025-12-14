import numpy as np
import scipy as sp
import mrm
import functools
from tqdm.contrib.concurrent import process_map, thread_map
from scipy.interpolate import interp1d


def model(theta):
    y1p,y1a,y4p,y4a = theta

    aEr = [-0.0054, 0.172, 0.240]
    ali = [1, 2, 1]
    alf = [1, 2, 3]
    aJr = [1, 2, 3]
    ayp = [y1p, 0.331655, y4p]
    aya = [y1a, 0.131214, y4a]
    
    Nscal = 4
    spreadres = 0.0135

    arr = []
    r = []
    xv = np.arange(-0.1, 0.34, 0.001)
    #xint = np.arange(-0.1, 0.4, 0.001)

    for i in range(len(aEr)):
        gp, ga = mrm.PartW(ali[i], alf[i],ayp[i],aya[i], aEr[i])
        if (gp == 0) : gp =gp + 0.0001
        g = gp + ga
        arri = np.arange(aEr[i]-(ga-gp)*8,aEr[i]+(ga-gp)*8,g/10).tolist()
        RISi = functools.partial(mrm.RIS, aEr[i], aJr[i], ali[i], alf[i], ayp[i], aya[i])
        ri = list(map(RISi,arri))
        arr += arri
        r += ri

    xint = np.asarray(arr).astype(float)
    mrm_xsec = np.asarray(r).astype(float)
    #cstot =np.zeros(len(xv))

    integra = functools.partial(mrm.integration,mrm_xsec,xint,Nscal,spreadres)
    cstot = list(map(integra,xv))
    cstot = np.asarray(cstot).astype(float)

    csint = interp1d(xv,cstot,kind='cubic')

    return csint


def lnlike(theta, x, y, yerr):
    chi=0
    cs = model(theta)
    

    for i in range(len(x)):
        chi = chi + ((y[i] - cs(x[i]))/yerr[i]) ** 2
    return -0.5 * chi


def lnprior(theta):
    priors = [
        sp.stats.uniform(0.15, 0.1), # y1p
        sp.stats.uniform(0.08, 0.02), # y1a
        sp.stats.uniform(0.08, 0.1), # y4p
        sp.stats.uniform(0.55, 0.1), # y4a
        
    ]
    return np.sum([pi.logpdf(t) for (pi, t) in zip(priors, theta)])

# def lnprior(theta):
#     normC, a, r0 = theta
#     #flat priors on b, c
#     #if not 1.0 < b < 2.0 and 1.0 < c < 2.0:
#     #    return -np.inf
#     #gaussian prior on a
#     mu = 10
#     sigma = 1
#     return np.log(1.0/(np.sqrt(2*np.pi)*sigma))-0.5*(a-mu)**2/sigma**2

def lnprob(theta, x, y, yerr):
    lp = lnprior(theta)
    if not np.isfinite(lp):
        return -np.inf
    return lp + lnlike(theta, x, y, yerr)
