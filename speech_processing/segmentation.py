"""Find the vowel and its middle third in an isolated vowel recording."""

from dataclasses import dataclass
from pathlib import Path
import wave

import numpy as np
from numpy.typing import NDArray


FRAME_MS = 25
HOP_MS = 10
ENERGY_THRESHOLD_DB = -18.0
ENERGY_REFERENCE_PERCENTILE = 95
MAX_GAP_FRAMES = 3
MIN_ACTIVE_FRAMES = 5


class SegmentationError(ValueError):
    """The recording has no usable vowel region."""


@dataclass(frozen=True)
class VowelRegion:
    """Sample boundaries with exclusive stop indices."""

    start: int
    stop: int
    stable_start: int
    stable_stop: int


def read_wav(path: str | Path) -> tuple[NDArray[np.float64], int]:
    """Read mono PCM16 WAV and scale its samples to [-1, 1)."""
    with wave.open(str(path), "rb") as wav:
        if wav.getnchannels() != 1 or wav.getsampwidth() != 2:
            raise ValueError(f"Expected mono PCM16 WAV: {path}")
        sample_rate = wav.getframerate()
        frame_count = wav.getnframes()
        raw = wav.readframes(frame_count)
    if len(raw) != 2 * frame_count:
        raise ValueError(f"Truncated WAV data: {path}")
    return np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768, sample_rate


def frame_sizes(sample_rate: int) -> tuple[int, int]:
    frame_size = round(sample_rate * FRAME_MS / 1000)
    hop_size = round(sample_rate * HOP_MS / 1000)
    if hop_size < 1:
        raise ValueError("Sample rate is too low to form analysis frames")
    return frame_size, hop_size


def find_vowel(signal: NDArray[np.float64], sample_rate: int) -> VowelRegion:
    """Find the strongest sustained region using short-time energy."""
    signal = np.asarray(signal, dtype=np.float64)
    frame_size, hop_size = frame_sizes(sample_rate)
    if signal.ndim != 1 or not np.isfinite(signal).all():
        raise ValueError("Expected a finite mono signal")
    if len(signal) < frame_size:
        raise SegmentationError("Recording is shorter than one analysis frame")

    frames = np.lib.stride_tricks.sliding_window_view(signal, frame_size)[::hop_size]
    ste = np.sum(frames**2, axis=1)
    reference = np.percentile(ste, ENERGY_REFERENCE_PERCENTILE)
    if reference <= 0:
        raise SegmentationError("No sustained energy in the recording")

    threshold = reference * 10 ** (ENERGY_THRESHOLD_DB / 10)
    active = np.flatnonzero(ste >= threshold)
    # Join active groups separated by at most MAX_GAP_FRAMES inactive frames.
    breaks = np.flatnonzero(np.diff(active) > MAX_GAP_FRAMES + 1) + 1
    groups = [group for group in np.split(active, breaks) if len(group) >= MIN_ACTIVE_FRAMES]
    if not groups:
        raise SegmentationError("No region with enough active frames")
    strongest = max(groups, key=lambda group: ste[group].sum())
    start = int(strongest[0]) * hop_size
    stop = int(strongest[-1]) * hop_size + frame_size
    duration = stop - start
    stable_start = start + duration // 3
    stable_stop = start + 2 * duration // 3
    return VowelRegion(start, stop, stable_start, stable_stop)


def windowed_frames(
    signal: NDArray[np.float64], sample_rate: int, start: int, stop: int
) -> tuple[NDArray[np.float64], bool]:
    """Return Hamming-windowed frames from [start, stop) and a padding flag."""
    frame_size, hop_size = frame_sizes(sample_rate)
    if not 0 <= start < stop <= len(signal):
        raise ValueError("Frame boundaries must lie inside the signal")
    region = np.asarray(signal[start:stop], dtype=np.float64)
    padding = max(0, frame_size - len(region))
    if padding:
        region = np.pad(region, (0, padding))
    frames = np.lib.stride_tricks.sliding_window_view(region, frame_size)[::hop_size]
    return frames * np.hamming(frame_size), bool(padding)
