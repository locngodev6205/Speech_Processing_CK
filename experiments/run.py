"""Reproduce the speaker-held-out BT1/BT2 experiments from the repository root."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from BT1.fft import FFT_SIZES, mean_fft
from BT2 import baseline, kmeans
from speech_processing.evaluate import AUDIO_ERRORS
from speech_processing.mfcc import SAMPLE_RATE, cepstra_from_frames
from speech_processing.segmentation import find_vowel, read_wav, windowed_frames
from speech_processing.templates import VOWELS, nearest_template

PROTOCOL = json.loads(Path(__file__).with_name("protocol.json").read_text(encoding="utf-8"))
FOLDS = PROTOCOL["folds"]
DATA = Path("Dataset_vowels")
OUT = Path("results/experiments_bt12")
BASE = [*(f"fft_{n}" for n in FFT_SIZES), "mfcc_baseline",
        *(f"kmeans_{k}" for k in kmeans.CLUSTER_COUNTS)]


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def features(path, variant, configs):
    signal, rate = read_wav(path)
    if rate != SAMPLE_RATE:
        raise ValueError(f"Expected 16 kHz input at {path}")
    region = find_vowel(signal, rate)
    middle = signal[region.stable_start:region.stable_stop]
    rms = float(np.sqrt(np.mean(middle**2)))
    if variant == "rms":
        if rms == 0:
            raise ValueError("Zero RMS in the middle third")
        middle = middle * (0.05 / rms)
    frames, padded = windowed_frames(middle, rate, 0, len(middle))
    values = {}
    for config in configs:
        if config.startswith("fft_"):
            size = int(config.split("_")[1])
            if variant == "logfft":
                amplitude = np.abs(np.fft.fft(frames, n=size, axis=1)) / np.hamming(frames.shape[1]).sum()
                log_frames = 20 * np.log10(np.maximum(amplitude, 1e-5))
                values[config] = log_frames.mean(axis=0, keepdims=True)
            else:
                values[config] = mean_fft(frames, size)[None, :]
    if any(not c.startswith("fft_") for c in configs):
        values["mfcc"] = cepstra_from_frames(frames, rate)
    meta = dict(start=region.start, stop=region.stop, middle_start=region.stable_start,
                middle_stop=region.stable_stop, frames=len(frames), padded=padded, rms=rms)
    return values, meta


def load_split(folder, speakers, variant, configs):
    records = {}
    for speaker in sorted(speakers):
        for vowel in VOWELS:
            name = f"{speaker}/{vowel}.wav"
            try:
                values, meta = features(folder / name, variant, configs)
                records[name] = values, meta, ""
            except AUDIO_ERRORS as error:
                records[name] = {}, {}, str(error)
    return records


def train_model(records, speakers, config, variant):
    feature = config if config.startswith("fft_") else "mfcc"
    sequences = {vowel: [] for vowel in VOWELS}
    for speaker in sorted(speakers):
        for vowel in VOWELS:
            values, _, error = records[f"{speaker}/{vowel}.wav"]
            if error:
                raise ValueError(f"Training input {speaker}/{vowel}: {error}")
            sequences[vowel].append(values[feature])
    scaler = None
    if config.startswith("kmeans_"):
        k = int(config.split("_")[1])
        centers = kmeans.fit_centers(sequences, (k,))[k]
    else:
        centers = baseline.fit_templates(sequences)[:, None, :]
    return feature, centers, scaler


def predict(records, speakers, model, config, variant, split, fold):
    feature, centers, scaler = model
    rows = []
    for speaker in sorted(speakers):
        for vowel in VOWELS:
            name = f"{speaker}/{vowel}.wav"
            values, meta, error = records[name]
            row = dict(split=split, fold=fold, speaker=speaker, file=name, true=vowel,
                       config=config, variant=variant, pred="", correct=0, error=error)
            distances = []
            if not error:
                vector = values[feature].mean(axis=0)
                flat = centers.reshape(-1, len(vector))
                labels = np.repeat(VOWELS, centers.shape[1])
                label, distances = nearest_template(vector, flat, labels)
                row.update(pred=label, correct=int(label == vowel))
            row["distances"] = json.dumps(np.asarray(distances).round(9).tolist())
            for field in ("start", "stop", "middle_start", "middle_stop", "frames", "padded", "rms"):
                row[field] = meta.get(field, "")
            rows.append(row)
    return rows


def configurations(variant, out):
    if variant == "base":
        return BASE
    if variant == "logfft":
        return ["fft_512"]
    if variant == "rms":
        k = json.loads((out / "base/k_lock.json").read_text())["k"]
        return [*(f"fft_{n}" for n in FFT_SIZES), "mfcc_baseline", f"kmeans_{k}"]
    raise ValueError(f"Unknown variant: {variant}")


def validation(data, out, variant):
    train_dir = data / baseline.TRAIN_DIRECTORY
    speakers = sorted(s.name for s in train_dir.iterdir() if s.is_dir())
    if sorted(s for fold in FOLDS for s in fold) != speakers or list(map(len, FOLDS)) != [7]*4:
        raise ValueError("Training speakers differ from the frozen protocol")
    configs = configurations(variant, out)
    records = load_split(train_dir, speakers, variant, configs)
    rows, scores = [], []
    for fold, held_out in enumerate(FOLDS, 1):
        train = sorted(set(speakers) - set(held_out))
        for config in configs:
            model = train_model(records, train, config, variant)
            predictions = predict(records, held_out, model, config, variant, "validation", fold)
            rows.extend(predictions)
            scores.append(dict(config=config, fold=fold, correct=sum(r["correct"] for r in predictions),
                               total=len(predictions)))
    write_rows(out / variant / "validation.csv", rows)
    write_rows(out / variant / "fold_scores.csv", scores)
    totals = {c: sum(r["correct"] for r in scores if r["config"] == c) for c in configs}
    print(variant, totals)
    if variant == "base":
        best = max(kmeans.CLUSTER_COUNTS, key=lambda k: totals[f"kmeans_{k}"])
        write_json(out / "base/k_lock.json", {"k": best, "baseline_validation": totals})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["base", "rms", "logfft"])
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        validation(args.data, args.output, args.stage)


if __name__ == "__main__":
    main()
