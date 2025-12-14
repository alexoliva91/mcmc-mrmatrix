import numpy as np
import matplotlib.pyplot as plt
import model
import corner as cor


def plot_walkers(sampler, x, y, yerr):
    # plt.ion()
    plt.figure()
    plt.errorbar(x, y, yerr, fmt='o', label='Exp data')
    samples = sampler.flatchain
    for theta in samples[np.random.randint(len(samples), size=100)]:
        plt.plot(x, model.model(theta, x), color="r", alpha=0.1)
    plt.ticklabel_format(style='sci', axis='x', scilimits=(0, 0))
    plt.xlabel('E')
    plt.ylabel(r'$\sigma$(E)')
    plt.legend()
    plt.savefig("xsec_walkers.png")


def plot_best(sampler, x, y, yerr):
    plt.figure()
    samples = sampler.flatchain
    theta_max = samples[np.argmax(sampler.flatlnprobability)]
    best_fit_model = model.model(theta_max, x)
    plt.errorbar(x, y, yerr, fmt='o', label='Exp data')
    #plt.plot(x,y,label='Exp data')
    plt.plot(x, best_fit_model, label='Highest Likelihood Model')
    plt.xlabel('E')
    plt.ylabel(r'$\sigma$(E)')
    plt.legend()
    plt.savefig('best.png')


def plot_lnp(backend, nb, nwalkers, max_n):
    gr = (1 + np.sqrt(5)) / 2
    h = 3
    # ln(probability) = ln(posterior)
    lnp = backend.get_log_prob(discard=nb)
    # Get the indices of the walkers whose median ln(prob) is greater than 0.
    # np.median(lnp, axis=0) > 0
    ii = np.where(np.median(lnp, axis=0) != -np.inf)[0]
    # How many walkers pass the criteria? And how many were there to start off with?
    print(ii.size, nwalkers)
    fig, ax = plt.subplots(figsize=(gr*h, h))
    fig.patch.set_facecolor('white')
    ax.plot(lnp[:, ii])
    ax.set_ylabel('$\ln\mathcal{P}$')
    ax.set_xlim([0, max_n])
    plt.savefig('lnp.pdf')


def corner_plot(backend, nb, nwalkers, ndim, labels,range=None):
    lnp = backend.get_log_prob(discard=nb)
    # Get the indices of the walkers whose median ln(prob) is greater than 0.
    # np.median(lnp, axis=0) > 0
    ii = np.where(np.median(lnp, axis=0) != -np.inf)[0]
    # ii = np.where(np.min(lnp, axis=0)>=-22)[0] #np.median(lnp, axis=0) > 0
    # How many walkers pass the criteria? And how many were there to start off with?
    print(ii.size, nwalkers)
    cut_chain = backend.get_chain(discard=nb)
    # len(model.labels) is just a way to get the number of parameters
    chain = cut_chain[:, ii, :].reshape(-1, ndim)
    chain_2d = np.delete(chain, (0), axis=1)
    fig = cor.corner(chain_2d, show_titles=True, labels=labels, range=range,
                     plot_datapoints=True, quantiles=[0.16, 0.5, 0.84], title_fmt='.2f')


def par_plot(backend, ndim, nb, labels):
    fig, axes = plt.subplots(ndim, figsize=(10, 7), sharex=True)
    samples = backend.get_chain(discard=nb)
    for i in range(ndim):
        ax = axes[i]
        ax.plot(samples[:, :, i], "k", alpha=0.3)
        ax.set_xlim(0, len(samples))
        #ax.set_ylabel(labels[i])
        ax.yaxis.set_label_coords(-0.1, 0.5)
    axes[-1].set_xlabel("step number")


