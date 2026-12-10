"""Một HMM Gaussian mixture cho mỗi nhãn, với diagonal covariance và left-to-right."""
import logging
import warnings

from hmmlearn.hmm import GMMHMM
import numpy as np


def initialization(sequences, states, mixtures, variance, seed):
    rng = np.random.default_rng(seed)
    means, covars = [], []
    chunks = [np.array_split(x, states) for x in sequences]
    for k in range(states):
        points = np.concatenate([x[k] for x in chunks])
        if len(points) < mixtures:
            raise ValueError(f"state {k + 1}: {len(points)} observations < {mixtures} mixtures")
        center = points.mean(axis=0)
        # Split observations along their largest variance direction within this phase.
        _, _, basis = np.linalg.svd((points - center) / np.sqrt(variance), full_matrices=False)
        axis = basis[0]
        if axis[np.argmax(abs(axis))] < 0:
            axis = -axis
        shuffled = rng.permutation(len(points))
        scalar = ((points[shuffled] - center) / np.sqrt(variance)) @ axis
        groups = np.array_split(points[shuffled[np.argsort(scalar, kind="stable")]], mixtures)
        means.append([g.mean(axis=0) for g in groups])
        covars.append([np.maximum(g.var(axis=0), .05 * variance) for g in groups])
    return np.asarray(means), np.asarray(covars)


def fit_one(sequences, dim, states, mixtures, cfg, seed):
    seq = [x[:, :dim] for x in sequences]
    lengths = [len(x) for x in seq]
    data = np.concatenate(seq)
    var = np.maximum(data.var(axis=0), 1e-6)
    means, covars = initialization(seq, states, mixtures, var, seed)
    model = GMMHMM(n_components=states, n_mix=mixtures, covariance_type="diag",
                   n_iter=cfg["max_iter"], tol=cfg["tolerance"], random_state=seed,
                   init_params="", params="tmcw", implementation="log", transmat_prior=1.02,
                   weights_prior=1.05, means_prior=means, means_weight=.01,
                   covars_prior=-1., covars_weight=cfg["covariance_prior_variance_fraction"] * var / 2)
    model.startprob_ = np.eye(states)[0]
    model.transmat_ = np.eye(states)
    for i in range(states - 1):
        model.transmat_[i, i:i+2] = (.65, .35)
    model.weights_ = np.full((states, mixtures), 1.0 / mixtures)
    model.means_, model.covars_ = means, covars
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(data, lengths)
    numerical = [str(w.message) for w in caught
                 if issubclass(w.category, RuntimeWarning)]
    history = np.asarray(model.monitor_.history)
    parameters = (model.startprob_, model.transmat_, model.weights_, model.means_, model.covars_)
    if (not all(np.isfinite(a).all() for a in (*parameters, history))
            or (model.covars_ <= 0).any()):
        raise ValueError("covariance hoặc log-likelihood không hữu hạn")
    step = history[-1] - history[-2] if len(history) > 1 else np.inf
    status = ("numeric_warning" if numerical else "decrease" if step < -1e-5
              else "converged" if step <= cfg["tolerance"] else "max_iter")
    return model, history.tolist(), status, " | ".join(numerical)


def fit_models(samples, index, spec, config):
    models, history, diagnostics = {}, {}, {}
    mask = set(index)
    for k, label in enumerate("aeiou"):
        sequences = [x for i, (r, x) in enumerate(zip(samples.records, samples.mfcc))
                     if i in mask and r.label == label]
        models[label], history[label], state, message = fit_one(
            sequences, *spec, config, config["seed"] + k)
        diagnostics[label] = (state, message)
    return models, history, diagnostics


def score(sequences, models, dim):
    return np.asarray([[model.score(x[:, :dim]) for model in models.values()] for x in sequences])


def complexity(dim, states, mixtures):
    # One class, fixed initial state, last absorbing, diagonal means/variances and mixture weights.
    return 2 * dim * states * mixtures + states * (mixtures - 1) + states - 1
