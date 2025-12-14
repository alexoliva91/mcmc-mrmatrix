import matplotlib.pyplot as plt
import emcee
import plotter


backend = emcee.backends.HDFBackend('test_mcmc_182.h5')
backend.get_log_prob().shape

ns, nwalkers, ndim = backend.get_chain().shape
labels = ['C','a','r0']
labels_2v = ['a','r0']
ranges=[(0.0168,0.0192),(-20.8,-16.2),(2.6,3.0)]
ranges_2v=[(-20.5,-16),(2.6,3.0)]
nb=100

tau = backend.get_autocorr_time()
print(tau)
plotter.corner_plot(backend,nb,nwalkers,ndim,labels_2v,ranges_2v)
plt.savefig('corner_182_2p.pdf')
#plotter.par_plot(backend,ndim,nb,labels)
plt.show()
