"""MFCC trên đúng các khung BT1, không thêm padding hoặc framing của librosa."""
from functools import lru_cache

import librosa
import numpy as np


@lru_cache
def mel_bank(nfft, count, scale, rate):
    if scale not in ("Slaney", "HTK"):
        raise ValueError(f"Thang Mel không hỗ trợ: {scale}")
    return librosa.filters.mel(sr=rate, n_fft=nfft, n_mels=count, fmin=0,
                               fmax=rate / 2, htk=scale == "HTK", norm="slaney", dtype=float)


def delta(sequence, half_width):
    """Hồi quy tuyến tính tại mỗi tâm, lặp giá trị biên của chính WAV."""
    padded = np.pad(sequence, ((half_width, half_width), (0, 0)), mode="edge")
    change = np.zeros_like(sequence)
    for step in range(1, half_width + 1):
        change += step * (padded[half_width + step:half_width + step + len(sequence)]
                          - padded[half_width - step:half_width - step + len(sequence)])
    return change / (2 * sum(step**2 for step in range(1, half_width + 1)))


def mfcc(segment, config, trace=False, dimensions=39):
    nfft = config["fft_reference"]
    frame = segment.frames
    if frame.shape[1] != config["frame_size"] or frame.shape[1] > nfft:
        raise ValueError("Khung MFCC lệch cấu hình framing hoặc dài hơn NFFT")
    windowed = frame * np.hamming(frame.shape[1])
    magnitude = np.abs(np.fft.rfft(windowed, n=nfft, axis=1))
    power = magnitude**2 / nfft
    bank = mel_bank(nfft, config["mel_filters"], config["mel_scale"], config["sample_rate"])
    energies = power @ bank.T
    logmel = librosa.power_to_db(energies, ref=1.0, amin=config["log_power_floor"], top_db=None)
    static = librosa.feature.mfcc(S=logmel.T, n_mfcc=13, dct_type=2, norm="ortho").T
    blocks = [static]
    if dimensions >= 26:
        blocks.append(delta(static, config["delta_half_width"]))
    if dimensions >= 39:
        blocks.append(delta(blocks[-1], config["delta_half_width"]))
    sequence = np.column_stack(blocks)
    if sequence.shape[1] != dimensions or not np.isfinite(sequence).all():
        raise ValueError("MFCC sai kích thước hoặc không hữu hạn")
    if trace:
        return sequence, dict(frame=frame, windowed=windowed, magnitude=magnitude,
                              power=power, bank=bank, energies=energies, logmel=logmel)
    return sequence
