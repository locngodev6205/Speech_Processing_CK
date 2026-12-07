"""Export a CSV audit, waveform examples and listening clips from training WAVs."""

import argparse
import csv
from pathlib import Path
import wave

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .segmentation import find_vowel, frame_sizes, read_wav, windowed_frames


def plot_examples(examples: list[tuple[Path, dict]], output: Path) -> None:
    figure, axes = plt.subplots(len(examples), 1, figsize=(11, 12), layout="constrained")
    for axis, (path, row) in zip(axes, examples):
        signal, sample_rate = read_wav(path)
        time = np.arange(len(signal)) / sample_rate
        axis.plot(time, signal, color="#315a83", linewidth=0.65, label="Tín hiệu WAV")
        axis.axvline(row["vowel_start_s"], color="#984923", label="Biên nguyên âm")
        axis.axvline(row["vowel_stop_s"], color="#984923")
        axis.axvspan(row["stable_start_s"], row["stable_stop_s"], color="#238369", alpha=0.22,
                     label="⅓ giữa")
        axis.set_title(f"{row['file']}  ·  {row['frames']} khung", loc="left")
        axis.set_ylabel("Biên độ")
        axis.set_xlim(0, len(signal) / sample_rate)
        axis.grid(axis="x", alpha=0.18)
        start = round(row["stable_start_s"] * sample_rate)
        stop = round(row["stable_stop_s"] * sample_rate)
        with wave.open(str(output / f"{path.parent.name}_{path.stem}_middle.wav"), "wb") as clip:
            clip.setparams((1, 2, sample_rate, 0, "NONE", "not compressed"))
            clip.writeframes((signal[start:stop] * 32768).astype("<i2").tobytes())
    axes[0].legend(loc="upper right", fontsize=8, ncol=3)
    axes[-1].set_xlabel("Thời gian (giây)")
    figure.suptitle("Kiểm tra phân đoạn nguyên âm trên tập huấn luyện")
    figure.savefig(output / "waveforms.png", dpi=150)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Path to Dataset_vowels")
    parser.add_argument("output", type=Path, help="Directory for audit results")
    args = parser.parse_args()
    train = args.dataset / "NguyenAmHuanLuyen-16k"
    paths = sorted(train.glob("*/*.wav"))
    if not paths:
        parser.error(f"No training WAV files found under {train}")

    args.output.mkdir(parents=True, exist_ok=True)
    columns = ["file", "label", "peak", "vowel_start_s", "vowel_stop_s", "stable_start_s",
               "stable_stop_s", "frames", "padded", "near_recording_edge", "error"]
    successful = []
    with (args.output / "segmentation.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        for path in paths:
            row = {"file": path.relative_to(train).as_posix(), "label": path.stem}
            try:
                signal, rate = read_wav(path)
                region = find_vowel(signal, rate)
                frames, padded = windowed_frames(signal, rate, region.stable_start, region.stable_stop)
                frame_size, _ = frame_sizes(rate)
                row.update(
                    peak=float(np.max(np.abs(signal))),
                    vowel_start_s=region.start / rate,
                    vowel_stop_s=region.stop / rate,
                    stable_start_s=region.stable_start / rate,
                    stable_stop_s=region.stable_stop / rate,
                    frames=len(frames),
                    padded=padded,
                    near_recording_edge=min(region.start, len(signal) - region.stop) < frame_size,
                )
                successful.append((path, row))
            except (OSError, EOFError, ValueError, wave.Error) as error:
                row["error"] = str(error)
            writer.writerow(row)

    print(f"Segmented {len(successful)}/{len(paths)} training WAVs")
    if successful:
        quietest = {}
        for example in sorted(successful, key=lambda item: item[1]["peak"]):
            quietest.setdefault(example[1]["label"], example)
        earliest = min(successful, key=lambda item: item[1]["vowel_start_s"])
        examples = [quietest[label] for label in sorted(quietest)]
        if earliest not in examples:
            examples.append(earliest)
        plot_examples(examples, args.output)
    if len(successful) != len(paths):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
