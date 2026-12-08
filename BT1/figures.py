"""Đồ thị BT1 từ WAV và kết quả thực nghiệm."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
from scipy.signal import spectrogram

from vowel_fft import (BANDS, FFTS, FRAME, FS, HOP, LABELS, WINDOW,
                       frame_gain, magnitude_frames, segment)

COLORS = dict(zip(LABELS, ("#0072B2", "#A05A00", "#008368", "#B44F86", "#A43A28")))
BLUE, ORANGE, INK, GRID = "#176093", "#AE4D20", "#1F2937", "#DCE3E9"


def save(fig, output, name):
    fig.savefig(output / f"{name}.png", dpi=210, facecolor="white")
    fig.savefig(output / f"{name}.svg", facecolor="white")
    plt.close(fig)


def overview(output, summary):
    fig, ax = plt.subplots(figsize=(13, 6.5), layout="constrained")
    ax.set(xlim=(0, 15), ylim=(0, 7))
    ax.axis("off")
    ax.set_title("Nhận dạng nguyên âm bằng đối sánh phổ FFT", loc="left", pad=16)
    ax.text(.18, 6.17, f"TRAIN  ·  {summary['train']['files']} WAV, {summary['train']['speakers']} mã người nói", color=BLUE, weight="bold")
    ax.text(.18, 2.87, f"TEST  ·  {summary['test']['files']} WAV, {summary['test']['speakers']} mã người nói", color=ORANGE, weight="bold")

    def box(x, y, w, label, edge=INK):
        ax.add_patch(Rectangle((x, y), w, 1.05, facecolor="white", edgecolor=edge, linewidth=1.2))
        ax.text(x + w/2, y + .525, label, ha="center", va="center", fontsize=11)

    def arrow(x0, y0, x1, y1, color=INK):
        ax.annotate("", (x1, y1), (x0, y0),
                    arrowprops={"arrowstyle": "->", "color": color, "linewidth": 1.4})

    for y, edge in ((4.7, BLUE), (1.45, ORANGE)):
        box(.18, y, 2.15, "WAV mono\n16 kHz", edge)
        box(2.75, y, 3.75, "Bỏ DC → STE ngưỡng Lab → 1/3 giữa\n25 ms / 10 ms → RMS → Hamming", edge)
        box(6.95, y, 2.9, "FFT biên độ\nTrung bình M khung", edge)
        for a, b in ((2.33, 2.75), (6.5, 6.95), (9.85, 10.25)):
            arrow(a, y+.525, b, y+.525, edge)
    box(10.25, 4.7, 4.1, "Trung bình theo người nói\n5 vector đại diện cho mỗi NFFT", BLUE)
    box(10.25, 1.45, 4.1, "5 khoảng cách Euclidean\nNhãn gần nhất → đánh giá", ORANGE)
    arrow(12.3, 4.7, 12.3, 2.5)
    ax.text(12.5, 3.58, "5 vector cố định", va="center", fontsize=10)
    ax.text(.18, .45, "Ngưỡng tính riêng cho từng WAV. Đối chứng trên Train bằng LOSO theo người nói.",
            color=INK, fontsize=10)
    save(fig, output, "01_pipeline")


def segmentation(output, rec, seg):
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(12, 7.2), layout="constrained",
                             height_ratios=(1, 1, .36))
    fig.suptitle(f"Ngưỡng thích nghi của bài thực hành  ·  Train {rec.name}", x=.06, ha="left")
    time = np.arange(len(rec.signal)) / FS
    start, end = np.asarray(seg.bounds) / FS
    left, right = np.asarray(seg.thirds) / FS
    old = segment(rec.signal, method="relative_baseline")
    axes[0].plot(time, rec.signal, color=INK, lw=.65)
    for point in np.asarray(old.bounds) / FS:
        axes[0].axvline(point, color="#84919D", ls=":", lw=1.5)
    axes[0].set(ylabel="Biên độ PCM / 32768",
                title="Waveform gốc  ·  biên baseline chấm xám, vùng 1/3 giữa tô xanh đậm")
    for ax in axes:
        ax.axvspan(start, end, color=BLUE, alpha=.07)
        ax.axvspan(left, right, color=BLUE, alpha=.16)
        ax.axvline(start, color=BLUE, ls="--", lw=1)
        ax.axvline(end, color=BLUE, ls="--", lw=1)
        ax.set_xlim(0, len(time)/FS)
    centers = (seg.starts + seg.endpoint_frame/2) / FS
    axes[1].plot(centers, seg.energy*1000, color=BLUE, label="Năng lượng khung 30 ms")
    axes[1].axhline(seg.threshold*1000, color=ORANGE, ls="--",
                    label=f"T = ½ × {seg.energy.mean():.7f} = {seg.threshold:.7f}")
    axes[1].set_ylabel("Năng lượng × 1000")
    axes[1].legend(loc="upper right")
    axes[2].step(centers, seg.active, where="mid", color=BLUE, lw=1.15)
    axes[2].set(xlabel="Thời gian (s)", ylabel="Qua T", yticks=[0,1], ylim=(-.14,1.14))
    save(fig, output, "02_segmentation_middle")


def train_audit(output, train, segments, summary):
    audit = summary["visual_audit"]
    if not audit:
        return
    examples = {r.name: (r, s) for r, s in zip(train, segments)}
    worst = min(audit, key=lambda row: row["iou"])
    rec, seg = examples[worst["file"]]
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.8), layout="constrained",
                            gridspec_kw={"width_ratios": [1.25, 1]})
    fig.suptitle(f"Kiểm tra thủ công gần đúng trên {len(audit)} WAV Train", x=.06, ha="left")
    freq, t, power = spectrogram(rec.signal, FS, nperseg=256, noverlap=192)
    db = 10*np.log10(np.maximum(power, 1e-14))
    ax = axes[0]
    ax.pcolormesh(t, freq, db, shading="auto", cmap="Greys", vmin=db.max()-50, vmax=db.max(),
                  rasterized=True)
    for t in (worst["visual_start"], worst["visual_stop"]):
        ax.axvline(t, color=ORANGE, ls="--")
    for t in np.asarray(seg.bounds)/FS:
        ax.axvline(t, color=BLUE, ls=":")
    ax.axvspan(*(np.asarray(seg.thirds)/FS), color=BLUE, alpha=.16)
    ax.set(xlabel="Thời gian (s)", ylabel="Tần số (Hz)", ylim=(0, 4500),
           title=f"{rec.name}  ·  IoU thấp nhất ({worst['iou']:.2f})")
    ax.legend(handles=[Line2D([0],[0], color=ORANGE, ls="--", label="Mốc quan sát"),
                       Line2D([0],[0], color=BLUE, ls=":", label="Biên Lab")], loc="upper right")
    ax = axes[1]
    y = np.arange(len(audit))
    ax.scatter([r["onset_delta_ms"] for r in audit], y, color=BLUE, label="Biên đầu")
    ax.scatter([r["offset_delta_ms"] for r in audit], y, color=ORANGE, marker="s", label="Biên cuối")
    ax.axvline(0, color=INK, lw=.8)
    ax.set_yticks(y, [r["file"] for r in audit], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Biên Lab trừ mốc quan sát (ms)")
    ax.legend(loc="best")
    save(fig, output, "03_segmentation_audit")


def framing_fft(output, rec, seg, normalize):
    j = len(seg.frames)//2
    gain = frame_gain(seg, normalize)
    start = seg.frame_starts[j]
    wave = seg.frames[j] / gain
    y = wave * WINDOW
    fig, axes = plt.subplots(2, 2, figsize=(13, 7), layout="constrained")
    fig.suptitle(f"Khung, cửa sổ Hamming và FFT của cùng một khung  ·  Train {rec.name}",
                 x=.06, ha="left")
    ax = axes[0, 0]
    left, right = seg.thirds
    ts = np.arange(left, right)/FS*1000
    ax.plot(ts, seg.x[left:right], color=INK, lw=.7)
    for offset, color in zip((-1, 0, 1), (ORANGE, BLUE, ORANGE)):
        i = j+offset
        if 0 <= i < len(seg.frames):
            x = seg.frame_starts[i]/FS*1000
            ax.axvspan(x, x+FRAME/FS*1000, color=color, alpha=.13)
            ax.plot([x, x+FRAME/FS*1000], [.95-.07*(offset+1)]*2, color=color, lw=2,
                    transform=ax.get_xaxis_transform())
    ax.set(title="Ba khung kề nhau (dịch 10 ms)", xlabel="Thời gian của WAV (ms)", ylabel="Biên độ đã bỏ DC")
    ax = axes[0, 1]
    tx = np.arange(FRAME)/FS*1000
    ax.plot(tx, wave, color="#6B7682", label="Khung sau chuẩn RMS", lw=.85)
    ax.plot(tx, y, color=BLUE, label="Sau Hamming", lw=1.1)
    ax.plot(tx, WINDOW, color=ORANGE, ls="--", label="Trọng số Hamming", lw=1)
    ax.set(title=f"Khung bắt đầu tại mẫu {start} (400 mẫu)", xlabel="Thời gian trong khung (ms)",
           ylabel="Biên độ tương đối / trọng số")
    ax.legend(fontsize=9, ncol=1, loc="upper right")
    ax = axes[1, 0]
    for nfft, color, marker, ls in zip(FFTS, (ORANGE, "#008368", BLUE), ("o", "x", ""), ("none","none","-")):
        freq = np.fft.rfftfreq(nfft, 1 / FS)
        mag = magnitude_frames(seg, nfft, normalize)[j, :len(freq)]
        ax.plot(freq, mag, color=color, lw=1, ls=ls, marker=marker, ms=4,
                label=f"{nfft} ({FS/nfft:g} Hz/bin)")
    ax.set(title="Cùng phổ, lưới bin khác nhau", xlim=(350, 1800), xlabel="Tần số (Hz)",
           ylabel="|FFT[k]|")
    ax.legend(fontsize=9)
    ax = axes[1, 1]
    rect = np.abs(np.fft.fft(wave, n=2048))
    ham = np.abs(np.fft.fft(y, n=2048))
    freq = np.fft.fftshift(np.fft.fftfreq(2048, 1 / FS))
    for mag, color, label in ((rect, "#78818A", "Chữ nhật"), (ham, BLUE, "Hamming")):
        mag = np.fft.fftshift(mag)
        db = 20*np.log10(np.maximum(mag/mag.max(), 1e-5))
        ax.plot(freq/1000, db, color=color, label=label, lw=.75)
    ax.set(title="Phổ đối xứng hai phía (NFFT 2048)", xlabel="Tần số (kHz)",
           ylabel="Biên độ (dB so với đỉnh mỗi đường)", xlim=(-8, 8), ylim=(-82, 5))
    ax.legend(fontsize=9)
    save(fig, output, "04_framing_fft")


def averages(output, train, rec, seg, nfft, result, normalize):
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.3), layout="constrained", sharey=True, sharex=True)
    f = np.fft.rfftfreq(nfft, 1/FS)
    count = len(f)
    frames = magnitude_frames(seg, nfft, normalize)[:, :count]
    for i, fr in enumerate(frames):
        axes[0].plot(f/1000, fr, lw=.68, color="#93A1AD", alpha=.65, label="Từng khung" if i==0 else None)
    axes[0].plot(f/1000, frames.mean(axis=0), color=BLUE, lw=1.65, label="Vector file")
    axes[0].set(title=f"{rec.name}  ·  {len(frames)} khung → 1 vector", ylabel="Biên độ FFT (sau RMS)")
    cls = LABELS.index(rec.label)
    rows = [i for i, r in enumerate(train) if r.label == rec.label]
    for j, v in enumerate(result["train_features"][rows, :count]):
        axes[1].plot(f/1000, v, lw=.65, color="#93A1AD", alpha=.58, label="Vector từng người" if j==0 else None)
    axes[1].plot(f/1000, result["prototypes"][cls, :count], color=BLUE, lw=1.7, label="Vector đại diện")
    axes[1].set_title(f"/{rec.label}/  ·  {len(rows)} người → 1 vector lớp")
    for ax in axes:
        ax.set(xlim=(0, 4), xlabel="Tần số (kHz)")
        ax.legend(fontsize=10)
    fig.suptitle(f"Hai cấp tính trung bình  ·  NFFT {nfft}  ·  hiển thị 0–4 kHz", x=.06, ha="left")
    save(fig, output, "05_feature_averaging")


def prototypes(output, nfft, vectors):
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.3), layout="constrained", sharey=True,
                            gridspec_kw={"width_ratios": [1, 1.25]})
    f = np.fft.fftshift(np.fft.fftfreq(nfft, 1/FS))/1000
    for ax, limits, title in zip(axes, ((-8, 8), (0, 4)), ("Đủ NFFT bin", "Phóng to 0–4 kHz")):
        for label, vector in zip(LABELS, vectors):
            ax.plot(f, np.fft.fftshift(vector), color=COLORS[label], label=f"/{label}/", lw=1.3)
        ax.set(xlabel="Tần số (kHz)", xlim=limits, title=title)
        ax.legend(ncol=5, loc="upper right", fontsize=10)
    axes[0].set_ylabel("Biên độ FFT trung bình (sau RMS)")
    fig.suptitle(f"Năm vector đại diện từ Train  ·  NFFT {nfft}", x=.06, ha="left")
    save(fig, output, f"06_centroids_{nfft}")


def accuracy_plot(output, accuracy):
    fig, ax = plt.subplots(figsize=(11, 6.2), layout="constrained")
    fig.suptitle("Độ chính xác trên Test theo NFFT", x=.06, ha="left")
    x = np.arange(len(accuracy))
    for offset, field, color, label in ((-.19, "raw", "#718390", "FFT thô"),
                                        (.19, "", BLUE, "FFT sau RMS")):
        counts = [r["raw_correct" if field else "correct"] for r in accuracy]
        vals = [r["raw_accuracy_pct" if field else "accuracy_pct"] for r in accuracy]
        bars = ax.bar(x+offset, vals, .34, color=color, label=label)
        ax.bar_label(bars, labels=[f"{v:.2f}%\n{c}/{r['total']}" for v,c,r in zip(vals,counts,accuracy)],
                     padding=4, fontsize=11)
    ax.set_xticks(x, [r["nfft"] for r in accuracy])
    ax.set(xlabel="NFFT (số chiều)", ylabel="Độ chính xác (%)", ylim=(0, 108))
    ax.legend(loc="lower right")
    save(fig, output, "07_accuracy")


def confusion(output, mat, nfft, best):
    fig, ax = plt.subplots(figsize=(10.5, 6.7), layout="constrained")
    fig.suptitle(f"Ma trận nhầm lẫn trên Test  ·  NFFT {nfft}"
                 + ("  ·  ma trận báo cáo" if best else ""), x=.06, ha="left")
    diag = mat.diagonal()
    errors = mat.sum(axis=1)-diag
    max_pair = (mat - np.diag(diag)).max()
    ax.set(xlim=(-1, 4.5), ylim=(4.5, -.5), ylabel="Nhãn đúng")
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    ax.set_xlabel("Nhãn dự đoán")
    ax.set_xticks(range(5), [f"/{x}/" for x in LABELS])
    ax.set_yticks(range(5), [f"/{x}/" for x in LABELS])
    ax.tick_params(length=0)
    ax.grid(False)
    trims = ["#E8F1F8", "#BCD6EA", "#FFF2E5", "#FFDAB9"]
    for i, tick in enumerate(ax.get_yticklabels()):
        if errors[i] == errors.max() and errors[i]:
            tick.set_color(ORANGE)
            tick.set_weight("bold")
    for i, row in enumerate(mat):
        for j, v in enumerate(row):
            face = "white"
            if i == j:
                face = trims[int(v == diag.max())]
            elif v and max_pair == v:
                face = trims[3]
            elif errors[i] == errors.max() and errors[i]:
                face = trims[2]
            ax.add_patch(Rectangle((j-.5, i-.5), 1, 1, edgecolor="#AAB7C2", facecolor=face, lw=.8))
            ax.text(j, i, str(v), ha="center", va="center", fontsize=17,
                    weight="bold" if (i == j and v == diag.max()) or face == trims[3] else "normal")
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xlim(-.5, 4.5)
    right = " / ".join(f"/{LABELS[i]}/" for i in np.flatnonzero(diag == diag.max()))
    wrong = " / ".join(f"/{LABELS[i]}/" for i in np.flatnonzero(errors == errors.max()))
    msg = f"Đúng nhiều nhất  {right} ({diag.max()})     ·     Sai nhiều nhất theo hàng  {wrong} ({errors.max()})"
    if max_pair:
        ij = np.argwhere((mat-np.diag(diag)) == max_pair)
        pairs = ", ".join(f"/{LABELS[i]}/→/{LABELS[j]}/" for i,j in ij)
        msg += f"\nÔ ngoài đường chéo lớn nhất  {pairs} ({max_pair})"
    ax.text(.0, -.07, msg, transform=ax.transAxes, va="top", fontsize=10)
    save(fig, output, f"08_confusion_{nfft}")


def error_plot(output, rec, seg, case, nfft, result, order):
    fig, axes = plt.subplots(2, 2, figsize=(13, 7), layout="constrained")
    actual, predicted = case["true"], case["predicted"]
    title = f"Test {rec.name}  ·  /{actual}/ → /{predicted}/  ·  NFFT {nfft}"
    fig.suptitle(title, x=.06, ha="left")
    ax = axes[0, 0]
    time = np.arange(len(rec.signal))/FS
    ax.plot(time, rec.signal, color=INK, lw=.65)
    for b in seg.bounds:
        ax.axvline(b/FS, color=INK, ls="--", lw=1)
    ax.axvspan(*(np.asarray(seg.thirds)/FS), color=BLUE, alpha=.2, label="1/3 giữa")
    ax.set(xlabel="Thời gian (s)", ylabel="Biên độ PCM / 32768", title="WAV và hai biên từ ngưỡng Lab")
    ax.legend(fontsize=9)
    f = np.fft.rfftfreq(nfft, 1/FS)
    length = f.size
    k = case["index"]
    v = result["test_features"][k,:length]
    u = result["prototypes"][LABELS.index(actual),:length]
    w = result["prototypes"][LABELS.index(predicted),:length]
    ax = axes[0, 1]
    for curve, color, name in ((v, INK, "File Test"), (u, BLUE, f"Mẫu đúng /{actual}/"),
                               (w, ORANGE, f"Mẫu chọn /{predicted}/")):
        ax.plot(f/1000, curve, color=color, label=name, lw=1.15)
    ax.set(xlabel="Tần số (kHz)", xlim=(0, 8), ylabel="Biên độ FFT (sau RMS)", title="Vector trên cùng trục")
    ax.legend(fontsize=9, ncol=1)
    ax = axes[1, 0]
    d = result["distances"][k]
    bars = ax.bar(np.arange(5), d, color=[ORANGE if l==predicted else BLUE if l==actual else "#8C99A4" for l in LABELS])
    ax.set_xticks(range(5), [f"/{x}/" for x in LABELS])
    ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)
    ax.set(ylabel="Khoảng cách Euclidean", ylim=(0, 1.19*max(d)), title="Chọn khoảng cách nhỏ nhất")
    ax = axes[1, 1]
    values = case["band_delta"]
    labels = [f"{a:g}–{b:g}" for a,b in zip(np.asarray(BANDS)/1000, np.asarray(BANDS[1:])/1000)]
    ax.bar(labels, values, color=[ORANGE if v>0 else BLUE for v in values])
    ax.axhline(0, color=INK, lw=.8)
    ax.set(xlabel="Dải tần (kHz)", ylabel="Đóng góp vào d²(đúng) − d²(chọn)",
           title=f"Tổng Δ = {case['delta']:+.1f}  ·  dương nghiêng về /{predicted}/")
    save(fig, output, f"09_error_{order}")


def calibration_plot(output, rows, diagnostics):
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.5), layout="constrained")
    fig.suptitle("Hiệu chỉnh và kiểm tra độ nhạy trên Train theo người nói", x=.06, ha="left")
    ax = axes[0]
    names = ("Baseline", "Chỉ đổi phân đoạn", "Lab + RMS theo đoạn giữa",
             "Lab bỏ RMS", "Lab bỏ Hamming FFT", "Lab bỏ DC")
    positions = np.arange(len(rows))
    for dx, nfft, color in zip((-.22, 0, .22), FFTS, (ORANGE, BLUE, "#008368")):
        ax.barh(positions+dx, [r[f"correct_{nfft}"] for r in rows],
                height=.2, color=color, label=f"NFFT {nfft}")
    ax.set(yticks=positions, yticklabels=names, xlim=(0, 140), xlabel="Số đúng / 140 WAV",
           title="Đối chứng từng thay đổi")
    ax.invert_yaxis()
    ax.legend(loc="lower left", fontsize=8)
    ax = axes[1]
    mapping = {"tham_chieu": "Gốc", "giua_dich_trai_20_ms": "−20 ms", "giua_dich_phai_20_ms": "+20 ms",
               "gain_x0.5": "Gain ×0,5", "gain_x2": "Gain ×2"}
    for i, rms, color, name in ((-.18, False, ORANGE, "FFT thô"), (.18, True, BLUE, "FFT sau RMS")):
        group = [r for r in diagnostics if r["rms"] == rms and r["nfft"] == FFTS[0]]
        if group:
            bars = ax.bar(np.arange(len(group))+i, [r["correct"] for r in group], width=.33, color=color, label=name)
            ax.bar_label(bars, fontsize=9, padding=2)
    ax.set_xticks(range(len(mapping)), mapping.values(), fontsize=9)
    ax.set(title="Can thiệp trên WAV giữ lại (NFFT 512)", ylabel="Số đúng / 140 WAV", ylim=(0, 150))
    ax.legend(loc="lower right")
    save(fig, output, "10_train_calibration")


def make_figures(output: Path, train, test, train_seg, test_seg, results, summary,
                 calibration, diagnostics):
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "figure.titlesize": 17,
                         "axes.titlesize": 12, "axes.titlelocation": "left", "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
                         "grid.color": GRID, "grid.linewidth": .65, "legend.framealpha": .95,
                         "svg.fonttype": "path"})
    i = next((i for i,r in enumerate(train) if r.name == "01MDA/a.wav"), 0)
    rec, seg = train[i], train_seg[i]
    best = summary["best_nfft"]
    overview(output, summary)
    segmentation(output, rec, seg)
    train_audit(output, train, train_seg, summary)
    framing_fft(output, rec, seg, True)
    averages(output, train, rec, seg, best, results[best], True)
    accuracy_plot(output, summary["accuracy"])
    for nfft in FFTS:
        prototypes(output, nfft, results[nfft]["prototypes"])
        confusion(output, results[nfft]["cm"], nfft, nfft==best)
    for order, case in enumerate(summary["error_cases"], 1):
        k = case["index"]
        error_plot(output, test[k], test_seg[k], case, best, results[best], order)
    calibration_plot(output, calibration, diagnostics)
