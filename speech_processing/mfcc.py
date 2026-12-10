"""Extract one row of 13 MFCCs per vowel frame in time order."""

from pathlib import Path
from typing import Literal

import librosa
import numpy as np
from numpy.typing import NDArray

from .segmentation import find_vowel, read_wav, windowed_frames


SAMPLE_RATE = 16_000
N_FFT = 512
N_MELS = 40
N_MFCC = 13


def extract_mfcc_sequence(
    path: str | Path, *, region: Literal["middle", "vowel"] = "middle"
) -> NDArray[np.float64]:
    """Return (frames, 13) from the middle third or the entire detected vowel."""
    if region not in {"middle", "vowel"}:
        raise ValueError("region must be 'middle' or 'vowel'")
    signal, sample_rate = read_wav(path)
    if sample_rate != SAMPLE_RATE:
        raise ValueError(f"Expected a {SAMPLE_RATE} Hz WAV, got {sample_rate} Hz: {path}")

    vowel = find_vowel(signal, sample_rate)
    start, stop = vowel.stable_start, vowel.stable_stop
    if region == "vowel":
        start, stop = vowel.start, vowel.stop
    frames, _ = windowed_frames(signal, sample_rate, start, stop)
    return cepstra_from_frames(frames, sample_rate)


def cepstra_from_frames(frames: NDArray[np.float64], sample_rate: int, *,
                       power_compression: bool = False) -> NDArray[np.float64]:
    # Compute the spectrum of each already-windowed frame, with no extra time frames.
    power = np.abs(np.fft.rfft(frames, n=N_FFT, axis=1)) ** 2
    mel_power = librosa.feature.melspectrogram(
        S=power.T,
        sr=sample_rate,
        n_fft=N_FFT,
        n_mels=N_MELS,
        fmin=0.0,
        fmax=sample_rate / 2,
        htk=False,
        norm="slaney",
    )
    if power_compression:
        compressed = np.maximum(mel_power, 1e-10) ** (1 / 15)
    else:
        compressed = librosa.power_to_db(mel_power, ref=1.0, amin=1e-10, top_db=None)
    # With S provided, librosa applies the DCT to this matrix directly.
    return librosa.feature.mfcc(S=compressed, n_mfcc=N_MFCC, dct_type=2, norm="ortho").T
