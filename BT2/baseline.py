"""Recognize vowels using one mean MFCC template per vowel."""

import argparse
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from speech_processing.mfcc import N_MFCC, extract_mfcc_sequence
from speech_processing.templates import VOWELS, nearest_template


TRAIN_DIRECTORY = "NguyenAmHuanLuyen-16k"


def load_training_sequences(train_dir: Path) -> dict[str, list[NDArray[np.float64]]]:
    """Keep one sequence per speaker and vowel for either BT2 training method."""
    speakers = sorted(path for path in train_dir.iterdir() if path.is_dir())
    if not speakers:
        raise ValueError(f"No speaker folders found under {train_dir}")
    return {
        vowel: [extract_mfcc_sequence(speaker / f"{vowel}.wav") for speaker in speakers]
        for vowel in VOWELS
    }


def fit_templates(sequences: dict[str, list[NDArray[np.float64]]]) -> NDArray[np.float64]:
    """Average frames within each WAV and give each speaker equal weight."""
    templates = []
    for vowel in VOWELS:
        speaker_vectors = np.stack([sequence.mean(axis=0) for sequence in sequences[vowel]])
        templates.append(speaker_vectors.mean(axis=0))
    return np.stack(templates)


def predict_file(
    path: str | Path, templates: NDArray[np.float64]
) -> tuple[str, NDArray[np.float64]]:
    """Predict from the mean MFCC vector and five labelled templates."""
    vector = extract_mfcc_sequence(path).mean(axis=0)
    return nearest_template(vector, templates, VOWELS)


def plot_templates(output: Path, templates: NDArray[np.float64]) -> None:
    from matplotlib.figure import Figure

    figure = Figure(figsize=(10, 4.5), layout="constrained")
    axis = figure.subplots()
    coefficients = np.arange(N_MFCC)
    for vowel, vector in zip(VOWELS, templates, strict=True):
        axis.plot(coefficients, vector, marker="o", markersize=3, label=f"/{vowel}/")
    axis.set(xlabel="Hệ số MFCC", ylabel="Giá trị MFCC trung bình",
             title="BT2 cơ bản · Năm mẫu nguyên âm")
    axis.set_xticks(coefficients, [f"c{index}" for index in coefficients])
    axis.grid(alpha=0.2)
    axis.legend(ncols=len(VOWELS))
    figure.savefig(output, dpi=150)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Path to Dataset_vowels")
    parser.add_argument("--output", type=Path, required=True, help="Where to save templates and plot")
    parser.add_argument("--wav", type=Path, help="Optional WAV to predict after training")
    args = parser.parse_args()

    sequences = load_training_sequences(args.data / TRAIN_DIRECTORY)
    templates = fit_templates(sequences)
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output / "templates_mfcc.npz", labels=np.asarray(VOWELS), mfcc=templates)
    plot_templates(args.output / "templates_mfcc.png", templates)
    print(f"MFCC templates: {templates.shape}")

    if args.wav:
        label, distances = predict_file(args.wav, templates)
        details = ", ".join(f"{vowel}={distance:.4f}" for vowel, distance in zip(VOWELS, distances))
        print(f"Prediction: {label} ({details})")


if __name__ == "__main__":
    main()
