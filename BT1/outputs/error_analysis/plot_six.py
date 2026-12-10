"""Matplotlib figures for the BT1 error audit."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
import numpy as np

from analyze_six import BANDS, COLORS, FS, LABELS, LIFTERS, NFFT, SHIFTS, TRUE, WRONG, envelope

INK = "#192945"
MUTED = "#536476"
TEAL = "#258367"
GRID = "#e0e7ef"
VOWEL = "#bfded7"
MIDDLE = "#95c4ed"
TRACK = "#6a4d8b"
F = np.fft.rfftfreq(NFFT, 1 / FS)
BAND_LABELS = ("0–0,5", "0,5–1", "1–2", "2–4", "4–8")

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": INK,
    "axes.labelcolor": MUTED, "axes.titlecolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#bcc9d6",
    "axes.grid": True, "grid.alpha": 1, "grid.color": GRID,
    "axes.axisbelow": True, "figure.facecolor": "white", "svg.fonttype": "path"})


def save(fig, folder, basename, transparent=False):
    for ext in ("png", "svg"):
        fig.savefig(folder / f"{basename}.{ext}", dpi=205, transparent=transparent)
    plt.close(fig)


def waveform(ax, record, seg, energy=False, zoom=False, compact=False):
    t = np.arange(len(record.signal)) / FS * 1000
    endpoint = np.asarray(seg.bounds) / FS * 1000
    middle = np.asarray(seg.thirds) / FS * 1000
    if zoom:
        for index, start in enumerate(seg.frame_starts / FS * 1000):
            y = -(index % 4) * .045 - 1.085
            ax.hlines(y, start, start + 10, color=TRUE, lw=1.25, alpha=.75)
        scale = max(np.max(np.abs(record.signal[seg.thirds[0]:seg.thirds[1]])), 1e-8)
        ax.plot(t, record.signal / scale, color=INK, lw=.8)
        ax.set_ylim(-1.28, 1.1)
        ax.set_xlim(middle[0] - 5, middle[1] + 5)
        title = f"Vùng giữa phóng to · {len(seg.frame_starts)} khung 10 ms, dịch 2,5 ms"
        ax.set_ylabel("Biên độ / đỉnh")
    elif energy:
        centers = (seg.starts + seg.endpoint_frame / 2) / FS * 1000
        ax.plot(centers, seg.energy / seg.threshold, color=TEAL, lw=1.35)
        ax.axhline(1, color=WRONG, ls="--", lw=1.2, label="T = mean(E)/2")
        ax.set_yscale("log")
        ax.set_ylabel("Năng lượng E/T")
        ax.legend(loc="upper right", frameon=False)
        title = "Năng lượng ngắn hạn · 30 ms, hop 10 ms"
    else:
        ax.plot(t, record.signal, color=INK, lw=.75)
        ax.set_ylabel("Biên độ PCM")
        ax.legend(handles=[Patch(color=VOWEL, label="Vùng phát hiện"),
                           Patch(color=MIDDLE, label="1/3 giữa")],
                  loc="upper right", frameon=False, fontsize=9 if compact else 10)
        title = "Waveform gốc và vùng được chọn"
    ax.axvspan(*endpoint, color=VOWEL, alpha=.5, zorder=0)
    ax.axvspan(*middle, color=MIDDLE, alpha=.65, zorder=.1)
    if not zoom:
        ax.set_xlim(0, t[-1])
    ax.set_xlabel("Thời gian (ms)")
    ax.set_title(title, loc="left", fontsize=11 if compact else 13, pad=6)


def spectra(ax, case, proto, compact=False):
    row = case["row"]
    actual, wrong = row["true"], row["predicted"]
    band = int(np.argmax(case["band"]))
    ax.axvspan(BANDS[band], BANDS[band + 1], color="#ead9bd", alpha=.55, zorder=0)
    stop = 4500 if BANDS[band + 1] <= 4000 else 8000
    series = [(case["vector"], "WAV", INK, 2), (proto[LABELS.index(actual)], f"Centroid /{actual}/", TRUE, 1.4),
              (proto[LABELS.index(wrong)], f"Centroid /{wrong}/", WRONG, 1.4)]
    for values, label, color, width in series:
        ax.plot(F, values[:len(F)], label=label, color=color, lw=width)
    ax.set(xlim=(0, stop), ylim=(0, None), xlabel="Tần số (Hz)", ylabel="Biên độ FFT")
    ax.legend(frameon=False, fontsize=8 if compact else 10)
    ax.set_title("Phổ BT1 và hai centroid", loc="left", fontsize=11 if compact else 13, pad=6)


def band_plot(ax, case, compact=False, shared_limit=None):
    values = np.asarray(case["band"]) / 1000
    names = np.arange(len(values))
    ax.bar(names, values, width=.65, color=[WRONG if v > 0 else TRUE for v in values])
    ax.axhline(0, color=MUTED, lw=.8)
    ax.set_xticks(names, BAND_LABELS)
    ax.set_xlabel("Dải tần (kHz)")
    ax.set_ylabel("Δ bình phương / 1.000", fontsize=9 if compact else 11)
    ax.set_title("Đóng góp vào quyết định", loc="left", fontsize=11 if compact else 13, pad=6)
    if shared_limit is None:
        lo = min(-.15, values.min() * 1.35)
        hi = max(.15, values.max() * 1.3)
    else:
        lo, hi = shared_limit
    ax.set_ylim(lo, hi)
    if not compact:
        for i, v in enumerate(values):
            ax.annotate(f"{v:+.2f}".replace(".", ","), (i, v), xytext=(0, 3 if v >= 0 else -4),
                        textcoords="offset points", va="bottom" if v >= 0 else "top", ha="center", fontsize=9)


def middle_control(ax, case):
    values = [v["delta"] for v in case["shifts"]]
    ax.plot(SHIFTS, values, color=INK, marker="o", lw=1.4)
    ax.axhline(0, color=MUTED, lw=.8)
    ax.axvline(0, color=MUTED, lw=.8, ls=":")
    ax.set_xticks(SHIFTS)
    ax.set(xlabel="Độ dịch của đoạn 1/3 (ms)", ylabel="d(nhãn thật) − d(nhãn sai)")
    for shift, result in zip(SHIFTS, case["shifts"]):
        ax.annotate(f"/{result['predicted']}/", (shift, result["delta"]), xytext=(0, 8),
                    textcoords="offset points", ha="center", color=INK)
    ax.set_ylim(ax.get_ylim()[0], ax.get_ylim()[1] + max(2, np.ptp(values) * .14))
    ax.set_title("Đối chứng vị trí đoạn giữa · nhãn gần nhất", loc="left", fontsize=13)


def trace(folder, basename, case, record, seg, proto, shared_limit):
    row = case["row"]
    fig, axes = plt.subplots(3, 2, figsize=(14, 10), layout="constrained")
    fig.set_constrained_layout_pads(w_pad=.24, h_pad=.19, hspace=.04)
    fig.suptitle(f"{row['file']} · /{row['true']}/ → /{row['predicted']}/ · NFFT {NFFT}",
                 fontsize=20, fontweight="bold")
    waveform(axes[0, 0], record, seg)
    waveform(axes[0, 1], record, seg, energy=True)
    waveform(axes[1, 0], record, seg, zoom=True)
    spectra(axes[1, 1], case, proto)
    band_plot(axes[2, 0], case, shared_limit=shared_limit)
    middle_control(axes[2, 1], case)
    save(fig, folder, basename + "-trace")


def harmonic_panel(ax, record, seg, summary, show_title=True):
    center = (seg.thirds[0] + seg.thirds[1]) // 2
    raw = seg.x[center - 400:center + 400]
    n = 4096
    mag = np.abs(np.fft.rfft(raw * np.hanning(len(raw)), n=n))
    freq = np.fft.rfftfreq(n, 1 / FS)
    mag = 20 * np.log10(np.maximum(mag / (mag.max() + 1e-14), 1e-5))
    ax.plot(freq, mag, color=INK, lw=1.1, label="Phổ Hann 50 ms")
    if summary["f0"] is not None:
        for index, h in enumerate(np.arange(summary["f0"], 4500, summary["f0"])):
            ax.axvline(h, color="#7088a4", alpha=.45, lw=.65,
                       label="Bội F0" if index == 0 else "")
    for i, q in enumerate(("f1", "f2"), 1):
        formant = summary[q]
        if formant is not None:
            ax.axvline(formant, color=TEAL, linestyle="--", lw=1.3,
                       label="Burg qua kiểm tra" if i == 1 or summary["f1"] is None else "")
    ax.set(xlim=(0, 4200), ylim=(-62, 2), ylabel="dB theo đỉnh", xlabel="Tần số (Hz)")
    ax.legend(frameon=False, fontsize=9)
    if show_title:
        ax.set_title(f"Cấu trúc hài tại tâm đoạn giữa · {record.name}", loc="left", fontsize=12)


def formant_panel(ax, tracks, seg, summary):
    middle = np.asarray(seg.thirds) / FS * 1000
    for i, ceiling in enumerate((4500, 5000, 5500, 6000)):
        data = tracks.get(("Burg", ceiling), np.empty((0, 5)))
        inside = (data[:, 0]*1000 >= middle[0]) & (data[:, 0]*1000 < middle[1])
        data = data[inside]
        color = plt.get_cmap("viridis")(.12 + .21*i)
        ax.plot(data[:, 0] * 1000, data[:, 1], marker=".", color=color, ms=4, lw=.8, label=f"{ceiling}")
        ax.plot(data[:, 0] * 1000, data[:, 2], marker=".", color=color, ms=4, lw=.8)
    ax.set(xlabel="Thời gian (ms)", ylabel="Tần số (Hz)", xlim=middle, ylim=(0, 3900))
    ax.legend(title="Trần LPC (Hz)", frameon=False, ncol=2, fontsize=8)
    ax.set_title("Các đường F1 và F2 ứng viên trong đoạn giữa", loc="left", fontsize=12)


def acoustics(folder, basename, case, train, test, train_ac, test_ac, test_tracks):
    i = case["index"]
    row = case["row"]
    fig, axes = plt.subplots(3, 2, figsize=(14, 11), layout="constrained")
    fig.set_constrained_layout_pads(w_pad=.22, h_pad=.18, hspace=.04)
    fig.suptitle(f"{row['file']} · nguồn âm, đường bao và đối chiếu người nói",
                 fontsize=20, fontweight="bold")
    harmonic_panel(axes[0, 0], test.records[i], test.segments[i], test_ac[i])
    formant_panel(axes[0, 1], test_tracks[i], test.segments[i], test_ac[i])
    colors = [INK, "#a37940", TRUE, WRONG, "#64a0c6", "#c88578"]
    marks = ["-", "--", "-", "-", ":", ":"]
    for j, (role, split, index) in enumerate(case["cases_for_comparison"]):
        pool, measurements = (test, test_ac) if split == "Test" else (train, train_ac)
        curve = envelope(pool.features[index], 2)[:len(F)]
        pitch = measurements[index]["f0"]
        f0 = f" · F0 {round(pitch)} Hz" if pitch is not None else ""
        axes[1, 0].plot(F, curve - curve.max(), lw=2 if j == 0 else 1.3, ls=marks[j],
                        color=colors[j], label=f"{pool.records[index].name}{f0}")
        v = measurements[index]
        if v["f1"] is not None and v["f2"] is not None:
            axes[1, 1].scatter(v["f2"], v["f1"], color=colors[j], s=70 if j == 0 else 36,
                               marker="D" if j == 0 else "o", label=pool.records[index].name)
    axes[1, 0].set(xlabel="Tần số (Hz)", ylabel="dB theo đỉnh đường", xlim=(0, 4200), ylim=(-52, 2))
    axes[1, 0].legend(frameon=False, fontsize=8)
    axes[1, 0].set_title("Đường bao cepstrum · cắt tại 2 ms", loc="left", fontsize=12)
    axes[1, 1].set(xlabel="F2 (Hz)", ylabel="F1 (Hz)", xlim=(450, 3650), ylim=(150, 1000))
    handles, labels = axes[1, 1].get_legend_handles_labels()
    if labels:
        axes[1, 1].legend(frameon=False, fontsize=8)
    axes[1, 1].set_title("Cặp F1/F2 qua kiểm tra độ ổn định", loc="left", fontsize=12)
    dist = np.linalg.norm(train.features - case["vector"], axis=1)
    ax = axes[2, 0]
    for j, label in enumerate(LABELS):
        vals = np.sort(dist[train.labels == label])
        y = j + np.tile(np.linspace(-.12, .12, 7), 4)
        ax.scatter(vals, y, s=13, alpha=.62, color=COLORS[label])
        ax.scatter(row[f"d_{label}"], j, ec=COLORS[label], fc="white", s=53, zorder=5, marker="D")
    ax.set_yticks(range(5), [f"/{l}/" for l in LABELS])
    ax.set(xlabel="Khoảng cách Euclidean trong 512 chiều", ylabel="Lớp Train")
    ax.set_title("28 WAV mỗi lớp · hình thoi là centroid", loc="left", fontsize=12)
    ax = axes[2, 1]
    choices = [s["delta"] for s in case["smooth"]]
    ax.bar(LIFTERS, choices, width=.23, color=[WRONG if q > 0 else TRUE for q in choices])
    ax.axhline(0, color=MUTED, lw=.8)
    ax.set_xticks(LIFTERS)
    ax.set(xlabel="Quefrency tối đa của đường bao (ms)", ylabel="d(nhãn thật) − d(nhãn sai)\ntrong không gian log-phổ")
    ax.set_title("Đối chứng đường bao · centroid mới từ Train", loc="left", fontsize=12)
    for cutoff, result in zip(LIFTERS, case["smooth"]):
        q = result["delta"]
        ax.annotate(f"/{result['predicted']}/", (cutoff, q), xytext=(0, 5 if q >= 0 else -7),
                    textcoords="offset points", ha="center", va="bottom" if q >= 0 else "top")
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo - max(2, (hi - lo) * .16), hi + max(2, (hi - lo) * .16))
    save(fig, folder, basename + "-acoustics")


def projection(folder, cases, train, proto):
    center = train.features.mean(axis=0)
    _, s, axes = np.linalg.svd(train.features - center, full_matrices=False)
    explained = s[:2] ** 2 / np.sum(s ** 2)
    t = (train.features - center) @ axes[:2].T
    means = (proto - center) @ axes[:2].T
    fig, ax = plt.subplots(figsize=(9.5, 6.5), layout="constrained")
    for label, centroid in zip(LABELS, means):
        samples = t[train.labels == label]
        ax.scatter(*samples.T, s=30, color=COLORS[label], alpha=.7, label=f"Train /{label}/")
        ax.scatter(*centroid, color=COLORS[label], ec="white", s=130, marker="D")
    for case in cases:
        pos = (case["vector"] - center) @ axes[:2].T
        row = case["row"]
        ax.scatter(*pos, ec=INK, fc="white", s=75, zorder=5)
        ax.annotate(row["file"], pos, xytext=(6, 5), textcoords="offset points", color=INK, fontsize=9)
    ax.set(xlabel=f"PC1 · {explained[0]:.1%} phương sai Train",
           ylabel=f"PC2 · {explained[1]:.1%} phương sai Train")
    ax.set_title("PCA khớp trên Train · sáu WAV sai là các vòng tròn rỗng", loc="left", fontsize=14)
    ax.legend(frameon=False, ncol=5, loc="upper center", fontsize=9)
    save(fig, folder, "train-pca")


def presentation_matrix(folder, cm):
    fig, ax = plt.subplots(figsize=(4.4, 3.65))
    fig.subplots_adjust(left=.15, right=.86, bottom=.18, top=.96)
    plot = ax.imshow(cm, cmap="Blues", vmin=0, vmax=14, interpolation="nearest")
    for i, row in enumerate(cm):
        for j, value in enumerate(row):
            ax.text(j, i, value, ha="center", va="center", fontsize=14, color="white" if value > 8 else INK)
            if i != j and value:
                ax.add_patch(Rectangle((j-.48, i-.48), .96, .96, fill=False, lw=2, ec=WRONG))
    ax.grid(False)
    ax.set_xticks(range(5), LABELS)
    ax.set_yticks(range(5), LABELS)
    ax.set(xlabel="Nhãn dự đoán", ylabel="Nhãn thật")
    fig.colorbar(plot, ax=ax, fraction=.047, pad=.05, ticks=[0, 7, 14], label="WAV")
    save(fig, folder, "bt1-opt-six-confusion")


def presentation_trace(folder, case, test, proto, test_ac, reference_index):
    i = case["index"]
    fig, axes = plt.subplots(2, 2, figsize=(11.55, 4.7))
    fig.subplots_adjust(left=.075, right=.982, bottom=.12, top=.948, wspace=.29, hspace=.77)
    waveform(axes[0, 0], test.records[i], test.segments[i], compact=True)
    spectra(axes[0, 1], case, proto, compact=True)
    ax = axes[1, 0]
    same = case["cases_for_comparison"][1][2]
    for idx, color, label in [(i, INK, "42FQT /i/"), (same, WRONG, "42FQT /u/"),
                               (reference_index, TRUE, f"Test đúng {test.records[reference_index].speaker} /i/")]:
        level = envelope(test.features[idx], 2)[:len(F)]
        ax.plot(F, level - level.max(), label=label, color=color, lw=1.5)
        f2 = test_ac[idx]["f2"]
        if f2 is not None:
            ax.axvline(f2, color=color, lw=.8, alpha=.6, ls="--")
    ax.set(xlim=(0, 4000), ylim=(-43, 1), xlabel="Tần số (Hz)", ylabel="dB theo đỉnh")
    ax.legend(frameon=False, fontsize=7)
    ax.set_title("Đường bao và F2 đáng tin ở hai mẫu đối chiếu", loc="left", fontsize=11, pad=6)
    band_plot(axes[1, 1], case, compact=True)
    save(fig, folder, "bt1-opt-42fqt-trace")


def make_figures(folder: Path, cases, train, test, train_ac, test_ac, test_tracks, proto, cm):
    all_bands = np.array([case["band"] for case in cases]) / 1000
    lo, hi = min(-.2, all_bands.min() * 1.24), all_bands.max() * 1.16
    for case in cases:
        i = case["index"]
        basename = case["row"]["file"].replace("/", "_").removesuffix(".wav")
        trace(folder, basename, case, test.records[i], test.segments[i], proto, (lo, hi))
        acoustics(folder, basename, case, train, test, train_ac, test_ac, test_tracks)
    projection(folder, cases, train, proto)
    presentation_matrix(folder, cm)
    focus = next(c for c in cases if c["row"]["file"] == "42FQT/i.wav")
    presentation_trace(folder, focus, test, proto, test_ac, focus["cases_for_comparison"][2][2])
