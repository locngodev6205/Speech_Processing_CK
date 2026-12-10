"""Keep a contiguous word region with a guard band around the energy evidence."""
from dataclasses import dataclass
from math import gcd

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly


@dataclass
class Segment:
    x: np.ndarray
    energy: np.ndarray
    energy_starts: np.ndarray
    threshold: float
    bounds: tuple
    starts: np.ndarray
    frames: np.ndarray
    fallback: bool


def read_wav(path, target):
    rate, raw = wavfile.read(path)
    if raw.dtype.kind == "u":
        x = (raw.astype(float) - 128) / 128
    elif raw.dtype.kind == "i":
        x = raw.astype(float) / -np.iinfo(raw.dtype).min
    elif raw.dtype.kind == "f":
        x = raw.astype(float)
    else:
        raise ValueError("Kiểu WAV chưa hỗ trợ")
    if x.ndim == 2:
        x = x.mean(axis=1)
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all():
        raise ValueError("WAV rỗng hoặc có mẫu không hợp lệ")
    if rate != target:
        divisor = gcd(rate, target)
        x = resample_poly(x, target//divisor, rate//divisor)
    return x


def segment(signal, config):
    x = signal - signal.mean()
    f, hop = config["frame_size"], config["hop"]
    e_frame, e_hop = config["energy_frame"], config["energy_hop"]
    if len(x) < f:
        raise ValueError("WAV ngắn hơn 25 ms")
    starts = np.arange(0, max(1, len(x)-e_frame+1), e_hop)
    energy_frames = np.lib.stride_tricks.sliding_window_view(
        np.pad(x, (0, max(0, e_frame-len(x)))), e_frame)[starts]
    energies = (energy_frames * np.hamming(e_frame))**2
    energy = energies.mean(axis=1)
    threshold = energy.mean()/2
    active = starts[energy > threshold]
    fallback = not len(active)
    margin = config["edge_margin"]
    a, b = ((0, len(x)) if fallback else
            (max(0, int(active[0])-margin), min(len(x), int(active[-1])+e_frame+margin)))
    indices = np.arange(a, b-f+1, hop)
    frames = np.lib.stride_tricks.sliding_window_view(x, f)[indices]
    rms = np.sqrt(np.mean(x[a:b]**2))
    if not rms:
        raise ValueError("WAV im lặng hoàn toàn")
    return Segment(x, energy, starts, threshold, (a,b), indices, frames/rms, fallback)
