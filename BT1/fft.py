"""Recognize an isolated vowel by matching mean FFT magnitudes."""

import argparse
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from speech_processing.segmentation import find_vowel, read_wav, windowed_frames
from speech_processing.templates import VOWELS, nearest_template


FFT_SIZES = (512, 1024, 2048)
SAMPLE_RATE = 16_000
TRAIN_DIRECTORY = "NguyenAmHuanLuyen-16k"


def read_vowel_frames(path: str | Path) -> NDArray[np.float64]:
    signal, rate = read_wav(path)
    if rate != SAMPLE_RATE:
        raise ValueError(f"Expected a {SAMPLE_RATE} Hz WAV, got {rate} Hz: {path}")
    region = find_vowel(signal, rate)
    frames, _ = windowed_frames(signal, rate, region.stable_start, region.stable_stop)
    return frames


def mean_fft(frames: NDArray[np.float64], n_fft: int) -> NDArray[np.float64]:
    """Average the two-sided FFT magnitudes of all stable frames."""
    if n_fft not in FFT_SIZES:
        raise ValueError(f"Expected one of the FFT sizes {FFT_SIZES}, got {n_fft}")
    spectrum = np.fft.fft(frames, n=n_fft, axis=1)
    return np.abs(spectrum).mean(axis=0)


def fit_templates(train_dir: Path) -> dict[int, NDArray[np.float64]]:
    """Learn five vowel templates per FFT size with equal weight per speaker."""
    speakers = sorted(path for path in train_dir.iterdir() if path.is_dir())
    if not speakers:
        raise ValueError(f"No speaker folders found under {train_dir}")

    vectors = {n_fft: {label: [] for label in VOWELS} for n_fft in FFT_SIZES}
    for speaker in speakers:
        for label in VOWELS:
            frames = read_vowel_frames(speaker / f"{label}.wav")
            for n_fft in FFT_SIZES:
                vectors[n_fft][label].append(mean_fft(frames, n_fft))

    return {
        n_fft: np.stack([np.mean(by_vowel[label], axis=0) for label in VOWELS])
        for n_fft, by_vowel in vectors.items()
    }


def predict_file(
    path: str | Path, templates_by_size: dict[int, NDArray[np.float64]]
) -> dict[int, tuple[str, NDArray[np.float64]]]:
    """Predict from the WAV signal and templates, regardless of the file name."""
    frames = read_vowel_frames(path)
    return {
        n_fft: nearest_template(mean_fft(frames, n_fft), templates, VOWELS)
        for n_fft, templates in templates_by_size.items()
    }


def plot_templates(output: Path, n_fft: int, templates: NDArray[np.float64]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bins = n_fft // 2 + 1
    frequency = np.arange(bins) * SAMPLE_RATE / n_fft
    figure, axis = plt.subplots(figsize=(10, 4.5), layout="constrained")
    for label, template in zip(VOWELS, templates, strict=True):
        axis.plot(frequency, template[:bins], label=f"/{label}/", linewidth=1.4)
    axis.set(xlim=(0, SAMPLE_RATE / 2), xlabel="Tần số (Hz)", ylabel="Biên độ FFT trung bình",
             title=f"BT1 · Năm mẫu nguyên âm · N_FFT = {n_fft}")
    axis.grid(alpha=0.2)
    axis.legend(ncols=len(VOWELS))
    figure.savefig(output / f"templates_{n_fft}.png", dpi=150)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Path to Dataset_vowels")
    parser.add_argument("--output", type=Path, required=True, help="Where to save templates and plots")
    parser.add_argument("--wav", type=Path, help="Optional WAV to predict after training")
    args = parser.parse_args()

    templates = fit_templates(args.data / TRAIN_DIRECTORY)
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output / "templates.npz", labels=np.asarray(VOWELS),
                        **{f"fft_{n_fft}": array for n_fft, array in templates.items()})
    for n_fft, array in templates.items():
        plot_templates(args.output, n_fft, array)
        print(f"N_FFT={n_fft}: {array.shape}")

    if args.wav:
        for n_fft, (label, distances) in predict_file(args.wav, templates).items():
            details = ", ".join(f"{vowel}={distance:.4f}" for vowel, distance in zip(VOWELS, distances))
            print(f"N_FFT={n_fft}: {label} ({details})")


if __name__ == "__main__":
    main()
