"""Inspect out-of-fold confusions, stable regions and the early-onset example."""
from collections import Counter
import json
from pathlib import Path
from scipy.io import wavfile
from matplotlib.figure import Figure
import numpy as np

from BT1.fft import TRAIN_DIRECTORY, mean_fft
from speech_processing import segmentation as seg
from speech_processing.templates import VOWELS
from .run import read_rows, write_rows


def example_panel(folder, names, target):
    figure = Figure(figsize=(10, 2.9 * len(names)), layout="constrained")
    axes = figure.subplots(len(names), 2, sharex="col", sharey="col", squeeze=False)
    for (wave_axis, freq_axis), name in zip(axes, names):
        signal, rate = seg.read_wav(folder / name)
        bounds = seg.find_vowel(signal, rate)
        stable = signal[bounds.stable_start:bounds.stable_stop]
        frames, _ = seg.windowed_frames(stable, rate, 0, len(stable))
        wave_axis.plot(np.arange(len(signal))/rate, signal, lw=0.55)
        for edge in (bounds.start, bounds.stop):
            wave_axis.axvline(edge/rate, color="darkorange")
        wave_axis.axvspan(bounds.stable_start/rate, bounds.stable_stop/rate, alpha=.25, color="green")
        wave_axis.set_title(f"{name} · RMS {np.sqrt(np.mean(stable**2)):.4f} · {len(frames)} khung")
        freq_axis.plot(np.fft.rfftfreq(512, 1/rate), mean_fft(frames, 512)[:257], lw=.9)
        freq_axis.set_title("Phổ biên độ FFT trung bình vùng xanh")
        wavfile.write(target.parent / (name.replace("/", "_")[:-4]+"_middle.wav"),
                      rate, (stable*32768).astype("<i2"))
    for axis in axes[:, 0]:
        axis.set_ylabel("Biên độ")
    axes[-1, 0].set_xlabel("Thời gian (s)")
    axes[-1, 1].set_xlabel("Tần số (Hz)")
    figure.savefig(target, dpi=120)


def audit(data, out):
    folder = data / TRAIN_DIRECTORY
    rows = read_rows(out / "base/validation.csv")
    target = out / "audit"
    target.mkdir(parents=True, exist_ok=True)
    best_k = json.loads((out / "base/k_lock.json").read_text())["k"]
    diagnostics = []
    for config in ("fft_512", "mfcc_baseline", f"kmeans_{best_k}"):
        subset = [r for r in rows if r["config"] == config]
        confusions = Counter((r["true"], r["pred"]) for r in subset if r["correct"] == "0")
        true, predicted = ("u", "i") if config == "fft_512" else confusions.most_common(1)[0][0]
        wrong = next(r for r in subset if r["true"] == true and r["pred"] == predicted)
        right = next(r for r in subset if r["true"] == true == r["pred"] and r["fold"] == wrong["fold"])
        example_panel(folder, [wrong["file"], right["file"]], target / f"{config}.png")
        for r in subset:
            if r["true"] != true:
                continue
            d = np.array(json.loads(r["distances"])).reshape(5,-1).min(axis=1)
            diagnostics.append(dict(config=config, fold=r["fold"], file=r["file"], true=true, pred=r["pred"],
                                    rms=r["rms"], frames=r["frames"], padded=r["padded"],
                                    d_true=d[VOWELS.index(true)], d_pred=d.min(),
                                    example=r["file"] in [wrong["file"],right["file"]]))
        print(config, confusions.most_common(2), wrong["file"], right["file"])
    write_rows(target / "error_groups.csv", diagnostics)

    edge = []
    for r in rows:
        if r["config"] == "fft_512":
            x, rate = seg.read_wav(folder / r["file"])
            if min(int(r["start"]), len(x)-int(r["stop"])) < seg.frame_sizes(rate)[0]:
                edge.append(r["file"])
    subset = [r for r in rows if r["config"] == "fft_512"]
    examples = [min((r for r in subset if r["true"] == v),key=lambda r:float(r["rms"]))["file"] for v in VOWELS]
    examples.extend(pick(subset,key=lambda r:int(r["frames"]))["file"] for pick in (min,max))
    example_panel(folder, edge, target / "edges.png")
    example_panel(folder, list(dict.fromkeys(examples)), target / "quiet_short_long.png")
    name = "04MHB/i.wav"
    x, rate = seg.read_wav(folder / name)
    size, hop = seg.frame_sizes(rate)
    b = seg.find_vowel(x, rate)
    frames = np.lib.stride_tricks.sliding_window_view(x,size)[::hop]
    energy = (frames**2).sum(axis=1)
    threshold = np.percentile(energy, seg.ENERGY_REFERENCE_PERCENTILE) * 10**(seg.ENERGY_THRESHOLD_DB/10)
    write_rows(target / "04MHB_i_frames.csv", [dict(frame=i, start_s=i*hop/rate, ste=e, threshold=threshold,
               active=e>=threshold, selected_active=e>=threshold and b.start<=i*hop<=b.stop-size)
               for i,e in enumerate(energy)])
    figure = Figure(figsize=(10,3), layout="constrained")
    full, zoom = figure.subplots(1,2)
    for axis in (full, zoom):
        axis.plot(np.arange(len(x))/rate,x,lw=.8)
        axis.axvspan(0,size/rate,alpha=.25,color="orange",label="Khung đầu")
        axis.set_xlabel("Thời gian (s)")
    full.axvspan(b.stable_start/rate,b.stable_stop/rate,alpha=.25,color="green",label="⅓ giữa")
    full.axvline(b.stop/rate,color="darkorange")
    full.legend()
    zoom.set_xlim(0,.05)
    figure.suptitle("04MHB/i.wav · Biên đầu ở 0 s và vùng đưa vào nhận dạng")
    figure.savefig(target / "04MHB_i.png",dpi=135)


if __name__ == "__main__":
    from .run import DATA, OUT
    audit(DATA, OUT)
