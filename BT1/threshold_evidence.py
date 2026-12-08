"""Số liệu và đồ thị phân đoạn chỉ từ Train, đối chiếu công thức cũ."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from vowel_fft import DATA, FS, OUTPUT, VISUAL_BOUNDS, load_split, segment, visual_audit


def librosa_default_mono_bounds(signal):
    """Đối chứng NumPy theo hiệu ứng split v0.11.0 cho PCM mono, không dùng cho nhận dạng."""
    length, hop = 2048, 512
    x = signal.astype(np.float32)
    starts = np.arange(0, len(x)+1, hop)
    padded = np.pad(x, (length//2, length//2))
    frames = np.lib.stride_tricks.sliding_window_view(padded, length)[starts]
    rms = np.sqrt(np.mean(frames**2, axis=1, dtype=np.float32))
    floored = np.maximum(rms, 1e-5)
    non_silent = 20*np.log10(floored/floored.max()) > -60
    changes = np.diff(np.r_[False, non_silent, False].astype(int))
    return np.minimum(np.flatnonzero(changes)*hop, len(x)).reshape(-1, 2)


def study(records, segments, folder: Path):
    from figures import BLUE, INK as GRAY, ORANGE, save

    folder.mkdir(parents=True, exist_ok=True)
    baseline = [segment(rec.signal, method="relative_baseline") for rec in records]
    relative = np.array([10*np.log10(seg.threshold/seg.energy.max()) for seg in segments])
    signed_ratio = [[], []]
    for rec, seg in zip(records, segments):
        if rec.name not in VISUAL_BOUNDS:
            continue
        a, b = VISUAL_BOUNDS[rec.name]
        starts, stops = seg.starts / FS, (seg.starts + seg.endpoint_frame) / FS
        guards = ((stops <= a-.04) | (starts >= b+.04),
                  (starts >= a+.04) & (stops <= b-.04))
        ratio = 10*np.log10(np.maximum(seg.energy / seg.threshold, 1e-12))
        for dst, mask in zip(signed_ratio, guards):
            dst.extend(ratio[mask])

    split_bounds = [librosa_default_mono_bounds(rec.signal) for rec in records]
    unchanged = sum(len(runs) == 1 and tuple(runs[0]) == (0, len(rec.signal))
                    for rec, runs in zip(records, split_bounds))
    report = {
        "librosa_default_mono_whole_clip": unchanged,
        "threshold_relative_to_peaks_db_min_median_max": np.percentile(relative, [0, 50, 100]).tolist(),
        "frames": [len(values) for values in signed_ratio],
        "pass_fraction": [float(np.mean(np.asarray(values) >= 0)) for values in signed_ratio],
        "percentiles_db_from_threshold": [np.percentile(values, [10, 50, 90]).tolist()
                                          for values in signed_ratio],
        "rabiner_first_100ms_conflict": [key for key, bounds in VISUAL_BOUNDS.items() if bounds[0] < .10],
    }
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), layout="constrained")
    fig.suptitle("Vị trí của ngưỡng thích nghi theo từng WAV Train")
    ax = axes[0]
    for values, label, color in zip(signed_ratio, ("Nền xa biên", "Lõi nguyên âm"), (ORANGE, BLUE)):
        ordered = np.sort(values)
        ax.step(ordered, np.arange(1, ordered.size+1)/ordered.size*100,
                label=f"{label} (n={ordered.size})", color=color)
    ax.axvline(0, color=GRAY, ls="--", label="Ngưỡng riêng của từng WAV")
    ax.set(xlabel="10 log₁₀(E/T) (dB)", ylabel="% khung có mức nhỏ hơn hoặc bằng",
           title="10 WAV có mốc gần đúng · đệm 40 ms")
    ax.legend(fontsize=8)
    ax = axes[1]
    ax.hist(relative, bins=14, color=BLUE, edgecolor="white")
    ax.axvline(-20, color=ORANGE, ls=":", lw=1.6, label="Giá trị −20 dB cũ, phép đo khác")
    ax.set(xlabel="10 log₁₀(T/E đỉnh Hamming) (dB)", ylabel="Số WAV",
           title=f"Ngưỡng quy đổi để mô tả · {len(records)} WAV")
    ax.legend(fontsize=8)
    save(fig, folder, "11_train_distribution")

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), layout="constrained")
    examples = [visual_audit(records, baseline), visual_audit(records, segments)]
    ids = [r["file"] for r in examples[0]]
    pos = np.arange(len(ids))
    for ax, key, title in zip(axes, ("onset_delta_ms", "offset_delta_ms"), ("Biên đầu", "Biên cuối")):
        for rows, shift, marker, name, color in zip(examples, (-.13, .13), ("o", "s"),
                                                   ("Baseline", "Lab"), (ORANGE, BLUE)):
            ax.scatter([r[key] for r in rows], pos+shift, color=color, marker=marker, label=name)
        ax.axvline(0, color=GRAY, lw=.8)
        ax.set(yticks=pos, yticklabels=ids, title=title,
               xlabel="Biên thuật toán − biên quan sát (ms)")
        ax.invert_yaxis()
        ax.legend()
    save(fig, folder, "12_train_endpoints")
    (folder/"threshold_evidence.json").write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n")
    return report


if __name__ == "__main__":
    train = load_split(DATA, "Train")
    print(json.dumps(study(train, [segment(r.signal) for r in train],
                           OUTPUT/"presentation"/"research"), ensure_ascii=False, indent=2))
