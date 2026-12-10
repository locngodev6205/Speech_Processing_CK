"""Một HMM Gaussian mixture cho mỗi nhãn, với diagonal covariance và left-to-right."""
import warnings

from hmmlearn.hmm import GMMHMM
from hmmlearn.base import ConvergenceMonitor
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


class SnapshotMonitor(ConvergenceMonitor):
    def __init__(self, model):
        super().__init__(model.tol, model.n_iter, False)
        self.model = model
        self.snapshots = [arrays(model)]

    def report(self, log_prob):
        super().report(log_prob)
        self.snapshots.append({k: v.copy() for k,v in arrays(self.model).items()})


def fit_one(sequences, dim, states, mixtures, cfg, seed, snapshots=False):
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
    if snapshots:
        model.monitor_ = SnapshotMonitor(model)
        model.monitor_.snapshots[0] = {k: v.copy() for k,v in arrays(model).items()}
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
    for probabilities in (model.transmat_, model.weights_):
        if (probabilities < 0).any() or not np.allclose(probabilities.sum(axis=1), 1):
            raise ValueError("Ma trận chuyển hoặc trọng số mixture không hợp lệ")
    step = history[-1] - history[-2] if len(history) > 1 else np.inf
    status = ("numeric_warning" if numerical else "decrease" if step < -1e-5
              else "converged" if step <= cfg["tolerance"] else "max_iter")
    return model, history.tolist(), status, " | ".join(numerical)



def arrays(model):
    return {key: getattr(model, key + "_") for key in
            ("startprob", "transmat", "weights", "means", "covars")}


def complexity(dim, states, mixtures):
    return 2 * dim * states * mixtures + states * (mixtures - 1) + states - 1


def restore(parameters):
    states, mixtures, dim = parameters["means"].shape
    model = GMMHMM(n_components=states, n_mix=mixtures, covariance_type="diag",
                   implementation="log")
    model.n_features = dim
    for key, value in parameters.items():
        setattr(model, key + "_", value)
    model._check()
    return model
