"""Train BT1 and BT2 on the official train split and report the test results."""

import argparse
from collections.abc import Iterable, Sequence
import csv
from dataclasses import dataclass
from pathlib import Path
import wave

from matplotlib.figure import Figure
from matplotlib.patches import Patch, Rectangle
import numpy as np
from numpy.typing import NDArray

from BT1 import fft
from BT2 import baseline, kmeans

from .mfcc import extract_mfcc_sequence
from .templates import VOWELS, nearest_template


TEST_DIRECTORY = "NguyenAmKiemThu-16k"
FFT_CONFIGS = tuple(f"fft_{size}" for size in fft.FFT_SIZES)
KMEANS_CONFIGS = tuple(f"kmeans_{k}" for k in kmeans.CLUSTER_COUNTS)
BASELINE_CONFIG = "mfcc_baseline"
AUDIO_ERRORS = (ValueError, OSError, EOFError, wave.Error)


@dataclass(frozen=True)
class Prediction:
    file: str
    true_label: str
    predicted_label: str = ""
    distance: float | None = None
    error: str = ""

    @property
    def correct(self) -> bool:
        return self.predicted_label == self.true_label


def evaluate_files(
    test_dir: Path,
    fft_templates: dict[int, NDArray[np.float64]],
    mfcc_templates: NDArray[np.float64],
    centers_by_k: dict[int, NDArray[np.float64]],
) -> dict[str, list[Prediction]]:
    speakers = sorted(path for path in test_dir.iterdir() if path.is_dir())
    if not speakers:
        raise ValueError(f"No speaker folders found under {test_dir}")
    results = {config: [] for config in (*FFT_CONFIGS, BASELINE_CONFIG, *KMEANS_CONFIGS)}
    for speaker in speakers:
        missing = [vowel for vowel in VOWELS if not (speaker / f"{vowel}.wav").is_file()]
        if missing:
            raise ValueError(f"Missing test vowels in {speaker}: {', '.join(missing)}")

        for vowel in VOWELS:
            path = speaker / f"{vowel}.wav"
            name = path.relative_to(test_dir).as_posix()
            answers = {}
            errors = {}
            try:
                answers.update((f"fft_{size}", answer) for size, answer in
                               fft.predict_file(path, fft_templates).items())
            except AUDIO_ERRORS as error:
                errors.update(dict.fromkeys(FFT_CONFIGS, str(error)))

            try:
                vector = extract_mfcc_sequence(path).mean(axis=0)
                answers[BASELINE_CONFIG] = nearest_template(vector, mfcc_templates, VOWELS)
                answers.update((f"kmeans_{k}", kmeans.match_centers(vector, centers))
                               for k, centers in centers_by_k.items())
            except AUDIO_ERRORS as error:
                errors.update(dict.fromkeys((BASELINE_CONFIG, *KMEANS_CONFIGS), str(error)))

            for config, predictions in results.items():
                if config in errors:
                    predictions.append(Prediction(name, vowel, error=errors[config]))
                else:
                    label, distances = answers[config]
                    predictions.append(Prediction(name, vowel, label, float(np.min(distances))))
    return results


def write_csv(path: Path, header: tuple[str, ...], rows: Iterable[Sequence[object]]) -> None:
    # BOM keeps Vietnamese status text legible when opening a CSV in Windows Excel.
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


def write_confusion(
    output: Path, name: str, title: str, predictions: list[Prediction]
) -> tuple[str, str, int, int]:
    index = {label: i for i, label in enumerate(VOWELS)}
    matrix = np.zeros((len(VOWELS), len(VOWELS)), dtype=int)
    totals = np.zeros(len(VOWELS), dtype=int)
    for prediction in predictions:
        row = index[prediction.true_label]
        totals[row] += 1
        if prediction.predicted_label:
            matrix[row, index[prediction.predicted_label]] += 1

    correct = matrix.diagonal()
    wrong = totals - correct
    correct_rows = np.flatnonzero(correct == correct.max())
    wrong_rows = np.flatnonzero(wrong == wrong.max())
    unclassified = len(predictions) - int(matrix.sum())
    write_csv(output / f"{name}.csv", ("true_label", *VOWELS),
              ((vowel, *row) for vowel, row in zip(VOWELS, matrix, strict=True)))

    figure = Figure(figsize=(6.3, 5.7), layout="constrained")
    axis = figure.subplots()
    axis.imshow(matrix, cmap="Blues", vmin=0, vmax=max(1, int(matrix.max())))
    axis.set_xticks(range(len(VOWELS)), VOWELS)
    axis.set_yticks(range(len(VOWELS)), VOWELS)
    axis.set(xlabel="Nhãn dự đoán", ylabel="Nhãn thật", title=title)
    if unclassified:
        axis.set_xlabel(f"Nhãn dự đoán · {unclassified} WAV lỗi không xuất hiện trong ma trận")
    for (row, col), count in np.ndenumerate(matrix):
        axis.text(col, row, str(count), ha="center", va="center",
                  color="white" if count > matrix.max() / 2 else "#152536")
    for row in wrong_rows:
        axis.add_patch(Rectangle((-0.48, row - 0.48), len(VOWELS) - 0.04, 0.96, fill=False,
                                 edgecolor="#d46b00", linewidth=2.3))
    for row in correct_rows:
        axis.add_patch(Rectangle((row - 0.43, row - 0.42), 0.86, 0.84, fill=False,
                                 edgecolor="#23a76e", linewidth=2.6))
    figure.legend(handles=[Patch(facecolor="none", edgecolor="#23a76e", label="Đúng nhiều nhất"),
                           Patch(facecolor="none", edgecolor="#d46b00", label="Sai nhiều nhất")],
                  loc="outside lower center", ncols=2)
    figure.savefig(output / f"{name}.png", dpi=150)
    return (",".join(VOWELS[i] for i in correct_rows), ",".join(VOWELS[i] for i in wrong_rows),
            int(matrix.sum()), unclassified)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Path to Dataset_vowels")
    parser.add_argument("--output", type=Path, required=True, help="Where to write CSV and PNG files")
    args = parser.parse_args()

    train = args.data / baseline.TRAIN_DIRECTORY
    fft_templates = fft.fit_templates(train)
    sequences = baseline.load_training_sequences(train)
    mfcc_templates = baseline.fit_templates(sequences)
    centers_by_k = kmeans.fit_centers(sequences)
    results = evaluate_files(args.data / TEST_DIRECTORY, fft_templates, mfcc_templates, centers_by_k)

    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "predictions.csv",
              ("configuration", "file", "true_label", "predicted_label", "result", "distance", "error"),
              ((config, row.file, row.true_label, row.predicted_label, "Đúng" if row.correct else "Sai",
                row.distance, row.error) for config, predictions in results.items() for row in predictions))

    scores = {config: sum(row.correct for row in predictions) for config, predictions in results.items()}
    accuracy = [(config, scores[config], len(rows), f"{100 * scores[config] / len(rows):.6f}",
                 sum(bool(row.error) for row in rows)) for config, rows in results.items()]
    write_csv(args.output / "accuracy.csv", ("configuration", "correct", "total", "accuracy_pct", "errors"),
              accuracy)
    for config, correct, total, percent, errors in accuracy:
        print(f"{config}: {correct}/{total} ({percent}%), errors={errors}")

    selected = []
    for name, configs, description in (("fft", FFT_CONFIGS, "BT1 · FFT · N_FFT"),
                                       ("kmeans", KMEANS_CONFIGS, "BT2 · K-means · K")):
        best_score = max(scores[config] for config in configs)
        tied = [config for config in configs if scores[config] == best_score]
        best = tied[0]  # Configurations are ordered by increasing N_FFT or K.
        value = best.rsplit("_", 1)[1]
        stats = write_confusion(args.output, f"confusion_{name}", f"{description} = {value}", results[best])
        selected.append((name, best, ",".join(tied), *stats))
    write_csv(args.output / "best_configurations.csv",
              ("method", "shown", "best_configurations", "most_correct", "most_wrong", "matrix_total",
               "unclassified"), selected)

    for size, templates in fft_templates.items():
        fft.plot_templates(args.output, size, templates)
    baseline.plot_templates(args.output / "templates_mfcc.png", mfcc_templates)


if __name__ == "__main__":
    main()
