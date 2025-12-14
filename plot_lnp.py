import matplotlib.pyplot as plt
import emcee
import plotter
import numpy as np



backend = emcee.backends.HDFBackend('test_mcmc.h5')
backend.get_log_prob().shape

ns, nwalkers, ndim = backend.get_chain().shape
labels = ['C','a','r0']

nb=100
max_n = 5000


plotter.plot_lnp(backend,0,nwalkers, max_n)
plt.show()
