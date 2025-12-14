import numpy as np
import scipy as sp
import model
import plotter
import matplotlib.pyplot as plt
import emcee
from multiprocessing import Pool
import os

En, sig, sig_err = np.loadtxt("xsec_3ris.txt", unpack=True, delimiter=', ')

data = (En, sig, sig_err)

max_n = 5000
nthin = 1

initial = np.array([ 0.2, 0.096906,  0.13, 0.6]) #2gamma per livello
mask = np.array([ 0.01, 0.001, 0.01,0.01])
ndim = len(initial)
nwalkers = 8*ndim
p0 = [initial + mask * np.random.randn(ndim)
      for i in range(nwalkers)]

backend = emcee.backends.HDFBackend('test_mcmc.h5')
backend.reset(nwalkers, ndim)

with Pool(processes=os.cpu_count()) as pool:
    sampler = emcee.EnsembleSampler(nwalkers, ndim, model.lnprob, args=data, pool=pool,
            backend=backend)

    # We'll track how the average autocorrelation time estimate changes
    index = 0
    autocorr = np.empty(max_n)

    # This will be useful to testing convergence
    old_tau = np.inf

    # Now we'll sample for up to max_n steps
    for sample in sampler.sample(p0, thin_by=nthin, iterations=max_n, progress=True):
        # Only check convergence every 100 steps
        if sampler.iteration % 100/nthin:
            continue

        # Compute the autocorrelation time so far
        # Using tol=0 means that we'll always get an estimate even
        # if it isn't trustworthy
        tau = sampler.get_autocorr_time(thin=nthin, tol=0)
        autocorr[index] = np.mean(tau)
        index += 1
        

        # Check convergence
        converged = np.all(tau * 20 < sampler.iteration)
        converged &= np.all(np.abs(old_tau - tau) / tau < 0.01)
        if converged: 
            break
        old_tau = tau
    
    #state = sampler.run_mcmc(p0, niter, thin_by=nthin, progress=True, tune=True)

print(old_tau,tau,sep='\n')
plotter.plot_walkers(sampler, En,sig,sig_err)
plotter.plot_best(sampler, En,sig, sig_err)
plotter.plot_lnp(backend,0,nwalkers,max_n)

#plt.show()
