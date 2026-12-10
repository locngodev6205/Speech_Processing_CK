"""Multi-class log-space Forward and a self-contained, checked model bundle."""
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from .hmm_model import arrays, restore


def scores(sequences, models):
    if not sequences:
        return np.empty((0,len(models)))
    emissions = {key: np.stack([arrays(m)[key] for m in models.values()])
                 for key in ("means", "covars", "weights", "transmat")}
    classes, states, mixtures, dim = emissions["means"].shape
    means = emissions["means"].reshape(-1, dim)
    variance = emissions["covars"].reshape(-1, dim)
    bias = (-0.5 * (np.log(2*np.pi*variance) + means**2/variance).sum(axis=1))
    with np.errstate(divide="ignore"):
        weights = np.log(emissions["weights"])
        stay = np.log(np.diagonal(emissions["transmat"], axis1=1, axis2=2))
        advance = np.log(np.diagonal(emissions["transmat"], offset=1, axis1=1, axis2=2))
    output = []
    for begin in range(0, len(sequences), 24):
        batch = sequences[begin:begin+24]
        x = np.concatenate(batch)
        raw = x @ (means/variance).T - 0.5 * (x*x) @ (1/variance).T + bias
        logp = logsumexp(raw.reshape(-1, classes, states, mixtures) + weights, axis=3)
        offset = 0
        for seq in batch:
            alpha = np.full((classes, states), -np.inf)
            alpha[:, 0] = logp[offset, :, 0]
            for emission in logp[offset+1:offset+len(seq)]:
                next_alpha = alpha + stay
                next_alpha[:, 1:] = np.logaddexp(next_alpha[:, 1:], alpha[:, :-1]+advance)
                alpha = next_alpha + emission
            output.append(logsumexp(alpha, axis=1))
            offset += len(seq)
    result = np.asarray(output)
    if not np.isfinite(result).all():
        raise ValueError("Forward có điểm số không hữu hạn")
    return result


def save(root, models, lock):
    if list(models) != sorted(lock["vocabulary"]):
        raise ValueError("Thứ tự mô hình phải khớp thứ tự mã từ")
    root.mkdir(exist_ok=True, parents=True)
    keys = list(arrays(next(iter(models.values()))))
    metadata = json.dumps(lock, ensure_ascii=False, sort_keys=True)
    path = root / "words.npz"
    temp = root / "words.pending.npz"
    np.savez_compressed(temp, metadata=metadata, **{
        key: np.stack([arrays(m)[key] for m in models.values()]) for key in keys})
    temp.replace(path)
    (root/"locked.json").write_text(json.dumps(lock, ensure_ascii=False, indent=2)+"\n")
    return path


def load(path):
    path = Path(path)
    with np.load(path, allow_pickle=False) as data:
        lock = json.loads(data["metadata"].item())
        words = lock["vocabulary"]
        keys = ("startprob", "transmat", "weights", "means", "covars")
        models = {}
        states, mixtures = lock["states"], lock["mixtures"]
        dim = lock["config"]["dimensions"]
        expected = [(states,), (states,states), (states,mixtures),
                    (states,mixtures,dim), (states,mixtures,dim)]
        for key, shape in zip(keys, expected):
            if data[key].shape != (len(words), *shape) or not np.isfinite(data[key]).all():
                raise ValueError(f"Tham số mô hình sai kích thước hoặc không hữu hạn: {key}")
        if (data["covars"]<=0).any() or not np.allclose(data["startprob"], np.eye(states)[0]):
            raise ValueError("Covariance hoặc trạng thái bắt đầu không hợp lệ")
        allowed = np.eye(states)+np.eye(states,k=1)
        if np.any(data["transmat"]*(1-allowed)) or np.any(data["transmat"]<0) or np.any(data["weights"]<0):
            raise ValueError("Topology hoặc xác suất không hợp lệ")
        for idx, code in enumerate(words):
            models[code] = restore({key: data[key][idx] for key in keys})
    return lock, models


def pipeline_hash():
    root = Path(__file__).resolve().parent
    return hashlib.sha256(b"".join((root/name).read_bytes() for name in
        ("preprocessing.py", "feature_extraction.py"))).hexdigest()
