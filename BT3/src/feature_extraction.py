"""MFCC trên đúng các khung BT1, không thêm padding hoặc framing của librosa."""
from functools import lru_cache

import librosa
import numpy as np
from scipy.signal import correlate, find_peaks

from . import preprocessing as bt1


@lru_cache
def mel_bank(nfft, count, scale):
    if scale not in ("Slaney", "HTK"):
        raise ValueError(f"Thang Mel không hỗ trợ: {scale}")
    return librosa.filters.mel(sr=bt1.FS, n_fft=nfft, n_mels=count, fmin=0,
                               fmax=bt1.FS / 2, htk=scale == "HTK", norm="slaney", dtype=float)


def delta(sequence, half_width):
    """Hồi quy tuyến tính tại mỗi tâm, lặp giá trị biên của chính WAV."""
    padded = np.pad(sequence, ((half_width, half_width), (0, 0)), mode="edge")
    change = np.zeros_like(sequence)
    for step in range(1, half_width + 1):
        change += step * (padded[half_width + step:half_width + step + len(sequence)]
                          - padded[half_width - step:half_width - step + len(sequence)])
    return change / (2 * sum(step**2 for step in range(1, half_width + 1)))


def mfcc(segment, config, trace=False, dimensions=39, *, spectrum="power"):
    if spectrum not in ("power", "magnitude"):
        raise ValueError(f"Loại phổ không hỗ trợ: {spectrum}")
    nfft = config["fft_reference"]
    frame = segment.frames / bt1.frame_gain(segment, True)
    if frame.shape[1] != bt1.framing(config)[0] or frame.shape[1] > nfft:
        raise ValueError("Khung MFCC lệch cấu hình framing hoặc dài hơn NFFT")
    windowed = frame * np.hamming(frame.shape[1])
    magnitude = np.abs(np.fft.rfft(windowed, n=nfft, axis=1))
    power = magnitude**2 / nfft
    bank = mel_bank(nfft, config["mel_filters"], config["mel_scale"])
    mel_input = power if spectrum == "power" else magnitude
    energies = mel_input @ bank.T
    logmel = librosa.power_to_db(energies, ref=1.0, amin=config["log_power_floor"], top_db=None)
    static = librosa.feature.mfcc(S=logmel.T, n_mfcc=13, dct_type=2, norm="ortho").T
    blocks = [static]
    if dimensions >= 26:
        blocks.append(delta(static, config["delta_half_width"]))
    if dimensions >= 39:
        blocks.append(delta(blocks[-1], config["delta_half_width"]))
    sequence = np.column_stack(blocks)
    if trace:
        return sequence, dict(frame=frame, windowed=windowed, magnitude=magnitude,
                              power=power, bank=bank, energies=energies, logmel=logmel)
    return sequence


def estimate_f0(segment):
    """Exploratory normalized autocorrelation from the central 50 ms."""
    center = sum(segment.thirds) // 2
    x = segment.x[max(0, center - 400):center + 400].copy()
    x -= x.mean()
    low, high = round(bt1.FS / 400), round(bt1.FS / 65)
    if len(x) < 2 * high or np.linalg.norm(x) < 1e-8:
        return np.nan
    ac = correlate(x, x, method="fft")[len(x)-1:len(x)+high]
    norm = np.array([np.linalg.norm(x[:len(x)-i]) * np.linalg.norm(x[i:]) for i in range(high + 1)])
    ac /= np.maximum(norm, 1e-12)
    peaks = find_peaks(ac[:high + 1])[0]
    peaks = peaks[(peaks >= low) & (peaks < high)]
    if not len(peaks) or ac[peaks].max() < .65:
        return np.nan
    k = peaks[np.flatnonzero(ac[peaks] >= .90 * ac[peaks].max())[0]]
    return bt1.FS / (k + .5 * (ac[k-1] - ac[k+1]) / (ac[k-1] - 2*ac[k] + ac[k+1]))
