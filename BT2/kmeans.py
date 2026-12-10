"""Learn K MFCC centers per vowel and match WAVs to the nearest center."""

import argparse
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from sklearn.cluster import KMeans

from speech_processing.mfcc import N_MFCC, extract_mfcc_sequence
from speech_processing.templates import VOWELS, nearest_template

from .baseline import TRAIN_DIRECTORY, load_training_sequences


CLUSTER_COUNTS = (2, 3, 4, 5)
SEED = 42


def fit_centers(sequences: dict[str, list[NDArray[np.float64]]],
                counts: tuple[int, ...] = CLUSTER_COUNTS, *,
                init: str = "k-means++", seed: int = SEED) -> dict[int, NDArray[np.float64]]:
    """Return arrays of shape (five vowels, K centers, 13 coefficients)."""
    frames_by_vowel = {vowel: np.concatenate(sequences[vowel], axis=0) for vowel in VOWELS}
    centers_by_k = {}
    for k in counts:
        centers = []
        for vowel in VOWELS:
            model = KMeans(n_clusters=k, init=init, n_init=10, max_iter=300,
                           random_state=seed, algorithm="lloyd")
            model.fit(frames_by_vowel[vowel])
            centers.append(model.cluster_centers_)
        centers_by_k[k] = np.stack(centers)
    return centers_by_k


def match_centers(
    vector: NDArray[np.float64], centers: NDArray[np.float64]
) -> tuple[str, NDArray[np.float64]]:
    """Evaluate Euclidean distances in vowel order, then center order."""
    if centers.ndim != 3 or centers.shape[0] != len(VOWELS) or centers.shape[2] != N_MFCC:
        raise ValueError("Expected centers with shape (5, K, 13)")
    k = centers.shape[1]
    labels = tuple(vowel for vowel in VOWELS for _ in range(k))
    return nearest_template(vector, centers.reshape(-1, N_MFCC), labels)


def predict_file(
    path: str | Path, centers_by_k: dict[int, NDArray[np.float64]]
) -> dict[int, tuple[str, NDArray[np.float64]]]:
    """Compute one mean MFCC vector per WAV and use it for all K values."""
    vector = extract_mfcc_sequence(path).mean(axis=0)
    return {k: match_centers(vector, centers) for k, centers in centers_by_k.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Path to Dataset_vowels")
    parser.add_argument("--output", type=Path, required=True, help="Where to save centers")
    parser.add_argument("--wav", type=Path, help="Optional WAV to predict after training")
    args = parser.parse_args()

    sequences = load_training_sequences(args.data / TRAIN_DIRECTORY)
    centers_by_k = fit_centers(sequences)
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output / "centers_mfcc.npz", labels=np.asarray(VOWELS), seed=SEED,
                        **{f"k_{k}": centers for k, centers in centers_by_k.items()})
    for k, centers in centers_by_k.items():
        print(f"K={k}: {centers.shape}")

    if args.wav:
        for k, (label, distances) in predict_file(args.wav, centers_by_k).items():
            center_ids = (f"{vowel}{index + 1}" for vowel in VOWELS for index in range(k))
            details = ", ".join(f"{name}={distance:.4f}" for name, distance in zip(center_ids, distances))
            print(f"K={k}: {label} ({len(distances)} distances) ({details})")


if __name__ == "__main__":
    main()
