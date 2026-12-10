"""Tái tạo hình đối chứng Train bổ sung vào thư mục hình BT1."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from vowel_fft import DATA, FS, OUTPUT, classify, feature, feature_matrix, centroids, load_split, segment
from threshold_evidence import study


def build(train, segments, output: Path):
    from figures import BLUE, INK, ORANGE, save

    folder = output / "research"
    evidence = study(train, segments, folder)
    index = next((i for i, r in enumerate(train) if r.name == "01MDA/a.wav"), 0)
    rec, seg = train[index], segments[index]
    labels = np.asarray([r.label for r in train])
    held = np.asarray([r.speaker == rec.speaker for r in train])
    prototypes = centroids(feature_matrix(segments, 512, True)[~held], labels[~held])
    pred, distances = classify(feature(seg, 512, True)[None, :], prototypes)
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.1), layout="constrained")
    fig.suptitle(f"Đọc WAV và dự đoán khi giữ lại người nói  ·  Train {rec.name}")
    ax = axes[0]
    count = min(140, len(rec.signal))
    t = np.arange(count) / FS * 1000
    ax.plot(t, rec.signal[:count], color=INK, lw=1.4, label="PCM/32768")
    ax.plot(t, seg.x[:count], color=BLUE, ls="--", label="Sau khi trừ DC")
    ax.set(title=f"Đầu file · trung bình toàn file {rec.signal.mean():+.3e}",
           xlabel="Thời gian (ms)", ylabel="Biên độ")
    ax.legend()
    ax = axes[1]
    names = [f"/{name}/" for name in "aeiou"]
    bars = ax.bar(names, distances[0], color=[BLUE if name == pred[0] else "#A5B6C4" for name in "aeiou"])
    ax.bar_label(bars, fmt="%.1f", padding=3)
    ax.set(title=f"Nhãn chọn /{pred[0]}/ · nhãn thật /{rec.label}/",
           xlabel="Centroid học từ các người nói còn lại", ylabel="Khoảng cách Euclidean")
    ax.set_ylim(top=distances.max()*1.17)
    save(fig, folder, "13_example_trace")
    return evidence


if __name__ == "__main__":
    records = load_split(DATA, "Train")
    build(records, [segment(r.signal) for r in records], OUTPUT / "presentation")
