"""Lưu hình PNG thực nghiệm. Mọi đồ thị nhận dạng lấy từ các kết quả đã khóa."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, Rectangle
import numpy as np
from hmmlearn.hmm import GMMHMM
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr

from . import preprocessing as bt1
from .evaluation import LABELS, NAMES, tabulate
from .feature_extraction import estimate_f0, mfcc

COLORS = ["#2b6d9e", "#29795d", "#a14a37", "#78519b", "#966516"]
SET = ("A", "B", "C1", "C2", "C3", "D")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.alpha": .23,
                     "axes.axisbelow": True, "savefig.facecolor": "white"})


def read(path):
    return json.loads(path.read_text())


def rows(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


class Plot:
    def __init__(self, folder):
        self.folder = folder
        folder.mkdir(exist_ok=True, parents=True)

    def save(self, fig, name):
        fig.savefig(self.folder / f"{name}.png", dpi=165)
        plt.close(fig)

    def line(self, name, title, x, y, xlabel, ylabel, stem=False):
        fig, ax = plt.subplots(figsize=(7, 3.1), layout="constrained")
        if stem:
            ax.bar(x, y, color=COLORS[0])
        else:
            ax.plot(x, y, color=COLORS[0], lw=1.35)
        ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
        self.save(fig, name)

    def heat(self, name, seq, title, xlabel="Khung thời gian", ylabel="Hệ số", size=(7, 3.4)):
        fig, ax = plt.subplots(figsize=size, layout="constrained")
        v = np.asarray(seq)
        if "transition" in name:
            im = ax.imshow(v.T, aspect="auto", origin="lower", interpolation="nearest",
                           cmap="Blues", vmin=0, vmax=1)
            for x, y in np.ndindex(v.shape):
                value = v[x, y]
                ax.text(x, y, f"{value:.3f}", ha="center", va="center",
                        color="white" if value > .55 else "#18324a")
            fig.colorbar(im, ax=ax, shrink=.84)
        else:
            limit = max(float(np.quantile(np.abs(v), .95)), 1e-6)
            im = ax.imshow(v.T, aspect="auto", origin="lower", interpolation="nearest",
                           cmap="RdBu_r", vmin=-limit, vmax=limit)
            fig.colorbar(im, ax=ax, shrink=.84, extend="both",
                         label="Thang màu · P95 của |giá trị|")
        ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
        self.save(fig, name)

    def acc(self, name, metrics, keys, cmap=None):
        fig, ax = plt.subplots(figsize=(7.3, 3.6), layout="constrained")
        i = np.arange(len(keys))
        for field, shift, color, title in [("validation", -.18, "#728ba2", "CV theo người nói"),
                                           ("test", .18, COLORS[0], "Test đã từng dùng ở BT1")]:
            b = ax.bar(i+shift, [100*metrics[k][field] for k in keys], width=.34, color=color, label=title)
            ax.bar_label(b, fmt="%.1f", fontsize=9, padding=2)
        ax.set(xticks=i, xticklabels=keys, ylim=(0, 107), ylabel="Accuracy (%)")
        ax.legend(loc="lower center")
        self.save(fig, name)

    def confusion(self, name, metrics, keys, field="confusion"):
        limit = max(np.max(metrics[k][field]) for k in keys)
        fig, axes = plt.subplots(1, len(keys), figsize=(4.05*len(keys)+.5, 3.55),
                                layout="constrained", squeeze=False)
        for k, ax in zip(keys, axes.flat):
            a = np.asarray(metrics[k][field])
            im = ax.imshow(a, cmap="Blues", vmin=0, vmax=limit)
            errors = a.copy()
            np.fill_diagonal(errors, 0)
            for i, j in np.ndindex(a.shape):
                ax.text(j, i, a[i, j], ha="center", va="center",
                        color="white" if a[i, j] > .58*limit else "#142d45")
                if (i == j and a[i, j] == np.max(a.diagonal())) or (
                    i != j and a[i, j] == errors.max() and errors.max() > 0
                ):
                    ax.add_patch(Rectangle((j-.47, i-.47), .94, .94, fill=False, lw=2,
                                           edgecolor="#ffac55" if i != j else "#23a282"))
            ax.grid(False)
            ax.set(title=k, xlabel="Dự đoán", ylabel="Nhãn thật", xticks=range(5),
                   yticks=range(5), xticklabels=LABELS, yticklabels=LABELS)
        fig.colorbar(im, ax=list(axes.flat), shrink=.8, label="Số WAV")
        self.save(fig, name)


def raw(ax, rec):
    t = np.arange(len(rec.signal)) / 16
    ax.plot(t, rec.signal, color=COLORS[0], lw=.65)
    ax.set(xlabel="Thời gian (ms)", ylabel="Biên độ PCM", title=rec.name)


def example_plots(out, rec, seg, cfg, train, metrics):
    nfft = cfg["fft_reference"]
    freq = np.fft.rfftfreq(nfft, 1/bt1.FS)
    seq, stage = mfcc(seg, cfg, trace=True)
    i = len(seg.frames)//2
    fr = np.arange(seg.frames.shape[1]) / 16
    p = out[0]
    fig, ax = plt.subplots(figsize=(7, 3.1), layout="constrained")
    raw(ax, rec)
    p.save(fig, "01_waveform")
    fig, ax = plt.subplots(figsize=(7, 3.1), layout="constrained")
    center = (seg.starts+seg.endpoint_frame/2)/16
    ax.plot(center, seg.energy/seg.threshold, label="E/T")
    ax.axhline(1, color=COLORS[2], ls="--", label="T = mean(E)/2")
    ax.axvspan(*[v/16 for v in seg.bounds], color=COLORS[1], alpha=.18, label="Vùng phát hiện")
    ax.set(xlabel="Thời gian (ms)", ylabel="Năng lượng / T", yscale="log")
    ax.legend()
    p.save(fig, "02_segmentation")
    fig, ax = plt.subplots(figsize=(7, 3.1), layout="constrained")
    raw(ax, rec)
    ax.axvspan(*[v/16 for v in seg.bounds], color=COLORS[1], alpha=.15, label="Vùng nguyên âm")
    ax.axvspan(*[v/16 for v in seg.thirds], color=COLORS[0], alpha=.25, label="1/3 giữa")
    ax.legend()
    p.save(fig, "03_stable_region")
    fig, ax = plt.subplots(figsize=(7, 3.1), layout="constrained")
    lo, hi = seg.thirds
    ax.plot(np.arange(lo, hi)/16, seg.x[lo:hi]/bt1.frame_gain(seg, True), color=COLORS[0])
    for k, pos in enumerate(seg.frame_starts):
        ax.hlines(-3-(k%4)*.19, pos/16, (pos+seg.frames.shape[1])/16, color=COLORS[2], lw=1.6)
    ax.set(xlabel="Thời gian gốc (ms)", ylabel="Biên độ / RMS",
           title=f"{rec.name} · {len(seg.frame_starts)} khung {bt1.framing(cfg)[0]/16:g} ms, dịch {bt1.framing(cfg)[1]/16:g} ms")
    p.save(fig, "04_framing")
    p.line("05_fft_spectrum", "Độ lớn FFT của khung giữa", freq, stage["magnitude"][i], "Hz", "|FFT|")
    prototypes = bt1.centroids(train.fft[nfft], train.labels)
    idx = next(j for j, r in enumerate(train.records) if r.name == rec.name)
    p.line("06_mean_fft", "Trung bình độ lớn FFT của WAV (hiện nửa phổ)", freq,
           train.fft[nfft][idx][:len(freq)], "Hz", "|FFT|")
    fig, ax = plt.subplots(figsize=(7.8, 3.6), layout="constrained")
    for l, vector, c in zip(LABELS, prototypes, COLORS):
        ax.plot(freq, vector[:len(freq)], color=c, label=f"/{l}/")
    ax.set(xlabel="Hz", ylabel="Độ lớn FFT", title="Năm centroid FFT học trên Train")
    ax.legend(ncol=5)
    p.save(fig, "07_fft_centroids")
    # Distances for this Train example use centroids from a fold excluding its speaker.
    _, d = bt1.classify(train.fft[nfft][idx:idx+1], bt1.centroids(
        train.fft[nfft][train.speakers != rec.speaker], train.labels[train.speakers != rec.speaker]))
    p.line("08_euclidean", f"{rec.name} · đối chứng giữ riêng người nói", LABELS, d[0],
           "Centroid", "Khoảng cách Euclidean", stem=True)
    p.confusion("09_confusion", metrics, ("FFT512", "FFT1024", "FFT2048"))
    p.acc("10_compare_nfft", metrics, ("FFT512", "FFT1024", "FFT2048"))
    p = out[1]
    p.line("01_selected_frame", f"{rec.name} · khung {i+1}", fr, stage["frame"][i], "ms", "Biên độ / RMS")
    p.line("02_windowing", "Cùng khung sau nhân Hamming", fr, stage["windowed"][i], "ms", "Biên độ / RMS")
    p.line("03_power_spectrum", "Phổ công suất một phía", freq, stage["power"][i], "Hz", "|FFT|² / NFFT")
    fig, ax = plt.subplots(figsize=(7, 3.1), layout="constrained")
    for k, filt in enumerate(stage["bank"]):
        ax.plot(freq, filt, color=COLORS[k % len(COLORS)], lw=1)
    ax.set(title="26 bộ lọc tam giác Mel, chuẩn hóa diện tích Slaney", xlabel="Hz", ylabel="Trọng số")
    p.save(fig, "04_mel_filter_bank")
    for name, key, title, unit in [("05_mel_energy", "energies", "Năng lượng qua từng lọc Mel", "Công suất"),
                                   ("06_log_mel", "logmel", "Log-Mel của khung giữa", "dB (ref = 1)")]:
        p.line(name, title, np.arange(cfg["mel_filters"])+1, stage[key][i], "Lọc Mel", unit, stem=True)
    p.line("07_mfcc13", "DCT-II của Log-Mel, giữ c0–c12", range(13), seq[i, :13], "Hệ số", "Giá trị", stem=True)
    p.heat("08_sequence", seq[:, :13], f"{rec.name} · chuỗi MFCC tĩnh")
    fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
    for l, v, c in zip(LABELS, bt1.centroids(train.mean_mfcc(), train.labels), COLORS):
        ax.plot(range(13), v, marker=".", color=c, label=f"/{l}/")
    ax.set(xlabel="Hệ số", ylabel="Giá trị", title="Năm centroid MFCC học từ Train")
    ax.legend(ncol=5)
    p.save(fig, "09_mfcc_centroids")
    p.confusion("15_confusion", metrics, ("A", "B"))
    p.acc("16_accuracy", metrics, ("A", "B"))
    return seq


def pca(ax, vectors, labels, title):
    x = vectors - vectors.mean(axis=0)
    _, s, basis = np.linalg.svd(x, full_matrices=False)
    y = x @ basis[:2].T
    v = 100*s[:2]**2/np.sum(s**2)
    for l, c in zip(LABELS, COLORS):
        pts = y[labels == l]
        ax.scatter(*pts.T, color=c, s=22, alpha=.72, label=f"/{l}/")
    ax.set(title=title, xlabel=f"PC1 ({v[0]:.1f}%)", ylabel=f"PC2 ({v[1]:.1f}%)")
    ax.legend(ncol=5, fontsize=8)


def speaker_plots(out, train, working, nfft):
    f0 = np.array([estimate_f0(s) for s in train.segments])
    x, y = train.fft[nfft], train.mean_mfcc()
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), layout="constrained")
    idx = np.flatnonzero(train.labels == "i")
    # Quantiles of measured pitch make the compared recordings reproducible.
    eligible = idx[np.isfinite(f0[idx])]
    ordered = eligible[np.argsort(f0[eligible])]
    chosen = ordered[np.round(np.linspace(0, len(ordered)-1, 4)).astype(int)]
    freq = np.fft.rfftfreq(nfft, 1/bt1.FS)
    for i, c in zip(chosen, COLORS):
        note = f"{train.records[i].speaker} · {f0[i]:.0f} Hz"
        axes[0].plot(freq, x[i,:len(freq)], label=note, color=c)
        axes[1].plot(range(1,13), y[i,1:], marker=".", color=c, label=note)
    axes[0].set(title="Cùng /i/ · phổ FFT từ nhiều người", xlabel="Hz", ylabel="Độ lớn FFT")
    axes[1].set(title="Cùng mẫu /i/ · MFCC (hình ẩn c0 để đọc)", xlabel="Hệ số c1–c12", ylabel="Giá trị")
    for ax in axes:
        ax.legend(fontsize=8)
    out.save(fig, "10_fft_mfcc_multi_speaker")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.25), layout="constrained")
    pca(axes[0], x, train.labels, "PCA của FFT · chỉ Train")
    pca(axes[1], y, train.labels, "PCA của MFCC trung bình · chỉ Train")
    out.save(fig, "11_pca_fft_mfcc")
    assoc = []
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.9), layout="constrained")
    for ax, vectors, key in zip(axes, (x, y), ("FFT", "MFCC")):
        labels = []
        for label, color in zip(LABELS, COLORS):
            pick = (train.labels == label) & np.isfinite(f0)
            a = pdist(np.log2(f0[pick])[:, None]) * 12
            b = pdist(vectors[pick])
            r = float(spearmanr(a, b).statistic)
            labels.append(r)
            assoc.append(dict(feature=key, vowel=label, speakers=int(pick.sum()),
                              pairs=len(a), spearman=r))
            ax.scatter(a, b, label=f"/{label}/", s=12, color=color, alpha=.38)
        ax.set(title=f"{key} · median Spearman giữa 5 lớp {np.median(labels):.2f}",
               xlabel="Chênh cao độ cùng nguyên âm (semitone)", ylabel="Khoảng cách đặc trưng")
        ax.legend(ncol=5, fontsize=8)
    out.save(fig, "12_f0_pair_distances")
    tabulate(working / "pitch_association.csv", assoc)
    tabulate(working / "train_f0.csv", [dict(file=r.name, speaker=r.speaker, vowel=r.label,
             f0_hz=float(f) if np.isfinite(f) else "") for r, f in zip(train.records, f0)])


def load_hmms(path):
    with np.load(path) as data:
        dim, states, mix = data["spec"]
        result = {}
        for l in LABELS:
            model = GMMHMM(n_components=int(states), n_mix=int(mix), covariance_type="diag",
                           implementation="log", init_params="", params="")
            model.n_features = int(dim)
            for key in ("startprob", "transmat", "weights", "means", "covars"):
                setattr(model, key+"_", data[f"{l}_{key}"])
            result[l] = model
    return result


def convergence(p, name, curves, title):
    fig, axes = plt.subplots(2, 3, figsize=(10.4, 5.1), layout="constrained")
    for (l, x), ax, c in zip(curves.items(), axes.flat, COLORS):
        ax.plot(np.arange(len(x))+1, x, color=c, lw=1.4)
        ax.set(title=f"/{l}/", xlabel="Vòng EM", ylabel="Log-likelihood")
    axes.flat[-1].axis("off")
    fig.suptitle(title)
    p.save(fig,name)


def sequence_plots(out, root, train, test, seq, metrics):
    p = out[2]
    m = load_hmms(root / "models/C1.npz")
    a = m["a"]
    p.heat("01_observation_mfcc", seq[:, :13], "MFCC 13 trước khi lấy Mean")
    p.line("02_mean_mfcc", "Cùng WAV sau khi lấy trung bình theo thời gian", range(13),
           seq[:, :13].mean(axis=0), "Hệ số", "Giá trị", stem=True)
    fig, axes = plt.subplots(1, 2, figsize=(9.9, 3.2), layout="constrained")
    v = seq[:, :13]
    np.testing.assert_allclose(v.mean(axis=0), v[::-1].mean(axis=0), atol=1e-12)
    shared = np.max(np.abs(v))
    for ax, q, title in zip(axes, (v, v[::-1]), ("Thứ tự gốc", "Đảo thứ tự có kiểm soát")):
        ax.imshow(q.T, aspect="auto", cmap="RdBu_r", vmin=-shared, vmax=shared,
                  origin="lower", interpolation="nearest")
        ax.set(title=f"{title} · log P(·|/a/) = {a.score(q):.1f}", xlabel="Khung", ylabel="Hệ số")
    p.save(fig,"03_order_counterfactual")
    fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
    for k in range(a.n_components):
        ax.scatter(k, 0, s=900, color=COLORS[0], zorder=2)
        ax.text(k, 0, str(k+1), ha="center", va="center", color="white", zorder=3)
        ax.text(k, .25, f"↺ {a.transmat_[k,k]:.3f}", ha="center")
        if k+1 < a.n_components:
            ax.annotate("", (k+.83,0), (k+.17,0), arrowprops=dict(arrowstyle="->"))
            ax.text(k+.5,-.15,f"{a.transmat_[k,k+1]:.3f}",ha="center")
    ax.set(xlim=(-.45, 2.45), ylim=(-.32,.5), title="HMM /a/ đã học · left-to-right")
    ax.axis("off")
    p.save(fig,"04_hmm_topology")
    p.line("05_initial_probability","Phân phối trạng thái khởi đầu /a/ (cố định)",
           range(1,4),a.startprob_,"Trạng thái","Xác suất",stem=True)
    p.heat("06_transition_matrix", a.transmat_.T, "P(trạng thái kế | trạng thái hiện tại)",
           "Trạng thái hiện tại (chỉ số từ 0)", "Trạng thái kế (chỉ số từ 0)")
    fig, ax = plt.subplots(figsize=(7.3, 3.6), layout="constrained")
    q = np.concatenate([x[:, [1, 2]] for r,x in zip(train.records, train.mfcc) if r.label == "a"])
    ax.scatter(*q.T, alpha=.2, s=12, color="#71849a", label="Khung /a/ Train")
    for k,c in enumerate(COLORS[:3]):
        pos, sd = a.means_[k,0,[1,2]], np.sqrt(a.covars_[k,0,[1,2]])
        ax.add_patch(Ellipse(pos, 4*sd[0],4*sd[1], fill=False,lw=2, ec=c, label=f"S{k+1} · bán trục 2σ"))
    ax.set(xlabel="c1", ylabel="c2", title="Gaussian emission trên hai chiều MFCC")
    ax.legend(fontsize=8)
    p.save(fig, "07_emissions")
    states = a.decode(v, algorithm="viterbi")[1]+1
    fig, axes = plt.subplots(2,1,figsize=(8.1,4.7),layout="constrained",sharex=True)
    axes[0].imshow(v.T,aspect="auto",origin="lower",interpolation="nearest",cmap="RdBu_r")
    axes[0].set(ylabel="Hệ số",title="Quan sát của WAV ví dụ và đường Viterbi dưới HMM /a/")
    axes[1].step(np.arange(len(states)), states, where="mid", color=COLORS[0])
    axes[1].set(yticks=range(1,4),xlabel="Khung",ylabel="Trạng thái")
    p.save(fig, "08_viterbi")
    convergence(p, "09_em_curves",read(root/"results/final_em.json")["C1"], "Năm HMM tĩnh 13 chiều")
    p.confusion("10_confusion",metrics,("B","C1"))
    p.acc("11_accuracy",metrics,("B","C1"))
    p=out[3]
    rv=rows(root/"results/test_predictions.csv")
    # Choose the fixed held-out example (first WAV in the dataset, determined by path order).
    target = test.records[0].name
    paired = [next(r for r in rv if r["file"]==target and r["experiment"]==k) for k in ("B","C1")]
    fig, axes = plt.subplots(1,2,figsize=(10,3.4),layout="constrained")
    for ax, r, color in zip(axes, paired, COLORS):
        s = [float(r[f"score_{l}"]) for l in LABELS]
        ax.bar(LABELS,s,color=color)
        ax.set(title=f"{r['experiment']} · chọn /{r['predicted']}/",
               ylabel="Euclidean (chọn nhỏ nhất)" if r["experiment"]=="B" else "Log-likelihood (chọn lớn nhất)",
               xlabel="Nhãn mô hình")
    fig.suptitle(f"Cùng WAV {target} · nhãn thật /{paired[0]['true']}/")
    p.save(fig,"01_distance_and_likelihood")
    tabulate(root/"results/example_scores.csv",paired)
    changes=rows(root/"results/changed_predictions.csv")
    pair=[r for r in changes if r["model_1"]=="B" and r["model_2"]=="C1"]
    for k in ("B","C1"):
        failures = [r for r in rv if r["experiment"] == k and r["true"] != r["predicted"]]
        tabulate(root / f"results/errors_{k}.csv", failures or [
            dict(experiment=k,file="",speaker="",true="",predicted="",result="0 lỗi",
                 score_type="",**{f"score_{l}": "" for l in LABELS})])
    fig, ax=plt.subplots(figsize=(8.6,max(2.6,.32*len(pair)+1.4)),layout="constrained")
    ax.axis("off")
    cells=[[r["file"],r["true"],r["pred_1"],r["pred_2"],r["change"]] for r in pair]
    if not cells:
        cells=[["Cùng dự đoán","—","—","—","—"]]
    table=ax.table(cellText=cells,colLabels=["WAV","Nhãn thật","Mean","HMM","Thay đổi"],
                   loc="center",cellLoc="center",colWidths=[.31,.15,.15,.15,.20])
    table.scale(1,1.35)
    ax.set_title("WAV có dự đoán thay đổi giữa B và C1")
    p.save(fig,"02_changed_predictions")
    return paired


def dynamics(p, seq, metrics, hop_ms):
    for i, (name, block, title) in enumerate((
        ("static",seq[:,:13],"MFCC tĩnh · 13 chiều"),
        ("delta",seq[:,13:26],"Delta bậc một · 13 chiều"),
        ("delta_delta",seq[:,26:],"Delta bậc hai · 13 chiều"),
        ("with_delta",seq[:,:26],"MFCC + Delta · 26 chiều"),
        ("with_both",seq,"MFCC + Delta + Delta-Delta · 39 chiều")),1):
        p.heat(f"{i:02d}_{name}",block,title)
    fig, axes = plt.subplots(3,1,figsize=(7.8,5.4),layout="constrained", sharex=True)
    for ax, block, label in zip(axes,(seq[:,:13],seq[:,13:26],seq[:,26:]),("Tĩnh","Delta","Delta-Delta")):
        for n, c in zip((1,2,3), COLORS):
            ax.plot(np.arange(len(seq))*hop_ms,block[:,n],label=f"c{n}",color=c)
        ax.set_ylabel(label)
    axes[0].legend(ncol=3, loc="upper right")
    axes[-1].set_xlabel("Thời gian tương đối (ms)")
    p.save(fig,"06_coefficient_trajectories")
    p.confusion("07_confusion",metrics,("C1","C2","C3"))
    p.acc("08_accuracy",metrics,("C1","C2","C3"))


def grid_plots(p, root, lock):
    grid = rows(root / "results/hmm_grid.csv")
    dkeys=("dimensions","states","mixtures")
    fig, axes = plt.subplots(1,3,figsize=(11.6,3.6),layout="constrained")
    for k,ax,title in zip(dkeys, axes, ("Số chiều MFCC","Số trạng thái","Gaussian mỗi trạng thái")):
        opts=sorted({int(r[k]) for r in grid})
        samples=[[100*float(r["validation_mean"]) for r in grid if int(r[k])==v and r["validation_mean"]]
                 for v in opts]
        ax.boxplot(samples, tick_labels=opts, showmeans=True)
        ax.set(title=title, ylabel="Accuracy CV (%)")
    p.save(fig,"01_hyperparameter_effects")
    fig, axes = plt.subplots(1,3,figsize=(10.8,3.45),layout="constrained")
    low=min(100*float(r["validation_mean"]) for r in grid if r["validation_mean"])
    high=max(100*float(r["validation_mean"]) for r in grid if r["validation_mean"])
    for d,ax in zip((13,26,39),axes):
        mat=np.full((3,3),np.nan)
        for r in grid:
            if int(r["dimensions"])==d and r["validation_mean"]:
                mat[int(r["states"])-3,int(r["mixtures"])-1]=100*float(r["validation_mean"])
        im=ax.imshow(mat, vmin=low, vmax=high,cmap="viridis")
        for i,j in np.ndindex(mat.shape):
            val=mat[i,j]
            ax.text(j,i,f"{val:.1f}",color="white" if val<(low+high)/2 else "#17233d",ha="center",va="center")
        if d==lock["spec"][0]:
            ax.add_patch(Rectangle((lock["spec"][2]-1-.47,lock["spec"][1]-3-.47),
                                   .94,.94,fill=False,edgecolor="#ff9f51",lw=2.6))
        ax.grid(False)
        ax.set(title=f"{d} chiều",xticks=range(3),yticks=range(3),xticklabels=(1,2,3),
               yticklabels=(3,4,5),xlabel="Mixture",ylabel="Trạng thái")
    fig.colorbar(im,ax=list(axes),label="Accuracy CV (%)",shrink=.8)
    p.save(fig,"02_grid_heatmap")
    fig,ax=plt.subplots(figsize=(10.4,7.1),layout="constrained")
    order=grid[::-1]
    bars=ax.barh([r["id"] for r in order],[100*float(r["validation_mean"] or 0) for r in order],
                 xerr=[100*float(r["validation_std"] or 0) for r in order],
                 color=[COLORS[2] if r["id"]==lock["id"] else COLORS[0] for r in order],
                 capsize=2)
    ax.set(xlabel="Accuracy trung bình ± SD giữa các fold (%)",ylabel="Cấu hình")
    p.save(fig,"03_ranked_grid")
    p.line("04_training_time","Tổng thời gian fit của 7 fold (giây)",range(1,len(grid)+1),
           [float(r["fit_ms"])/1000 for r in grid],"Hạng accuracy","Giây",stem=True)
    curves=read(root/"results/validation_em.json")
    fig,axes=plt.subplots(1,2,figsize=(9,3.65),layout="constrained")
    example_ids=(grid[0]["id"],grid[-1]["id"])
    for ax,name in zip(axes,example_ids):
        for label,c in zip(LABELS,COLORS):
            history=curves[name]["1"].get(label,[])
            ax.plot(np.arange(len(history))+1, history,color=c,label=f"/{label}/")
        ax.set(title=f"{name} · fold 1",xlabel="Vòng EM",ylabel="Log-likelihood Train")
    axes[0].legend(fontsize=8,ncol=5)
    p.save(fig,"05_representative_convergence")
    fig, ax=plt.subplots(figsize=(9.2,5.8),layout="constrained")
    ax.axis("off")
    table_data=[[r["rank"],r["id"],f"{100*float(r['validation_mean']):.2f}",
                 r["converged_models"],r["max_iter_models"],r["decrease_models"]] for r in grid[:12]]
    table=ax.table(cellText=table_data,colLabels=["Hạng","Cấu hình","CV (%)","Hội tụ","Chạm giới hạn","Giảm"],
                   loc="center",cellLoc="center")
    table.scale(1,1.36)
    ax.set_title("12 hạng đầu · đủ 27 cấu hình trong CSV")
    p.save(fig,"06_ranking_table")


def final_plots(out, root, metrics, lock):
    p=out[6]
    p.confusion("01_selected_confusion",metrics,("D",))
    values=metrics["D"]["per_class"]
    p.line("02_accuracy_per_vowel","Accuracy từng nguyên âm · D",LABELS,
           [100*values[l] for l in LABELS],"Nhãn thật","Accuracy (%)",stem=True)
    convergence(p,"03_final_em",read(root/"results/final_em.json")["D"],f"Re-train trên toàn bộ Train · {lock['id']}")
    p=out[7]
    p.acc("01_accuracy_summary",metrics,SET)
    fig, ax=plt.subplots(figsize=(8.5,3.6),layout="constrained")
    pairs=(("A","B"),("B","C1"),("C1","C2"),("C2","C3"),("C1","D"))
    xv=np.arange(len(pairs))
    for field,shift,color in [("validation",-.18,"#7a8da2"),("test",.18,COLORS[0])]:
        b=ax.bar(xv+shift,[100*(metrics[j][field]-metrics[i][field]) for i,j in pairs],
                 width=.34,color=color,label=field)
        ax.bar_label(b,fmt="%+.1f",fontsize=8)
    ax.set(xticks=xv,xticklabels=[f"{i} → {j}" for i,j in pairs],ylabel="Chênh accuracy (điểm %)")
    ax.margins(y=.22)
    ax.axhline(0,lw=.8,color="#465666")
    ax.legend()
    p.save(fig,"02_accuracy_change")
    p.confusion("03_confusion_summary",metrics,("A","B","C1","D"))
    fig, axes=plt.subplots(1,3,figsize=(12,4.2),layout="constrained")
    for ax,fields,title in [(axes[0],("extract_ms","score_ms"),"Trích đặc trưng và so khớp (ms)"),
                            (axes[1],("dimensions",),"Kích thước đặc trưng (chiều)"),
                            (axes[2],("parameters",),"Tổng tham số tự do của 5 lớp")]:
        for i,k in enumerate(fields):
            ax.bar(np.arange(len(SET))+.33*i, [metrics[n][k] for n in SET],width=.3 if len(fields)>1 else .65,
                   color=COLORS[i],label={"extract_ms":"Trích","score_ms":"So khớp"}.get(k,k))
        ax.set(title=title,xticks=np.arange(len(SET))+.165*(len(fields)>1),xticklabels=SET)
        if len(fields)>1:
            ax.legend()
    p.save(fig,"04_runtime_dimensions_complexity")


def all_figures(root:Path, train, test, lock):
    metrics=read(root/"results/metrics.json")
    out=[Plot(root/"outputs"/name) for name in NAMES]
    cfg=lock["config"]
    i=next(j for j,r in enumerate(train.records) if r.name==cfg["example"])
    seq=example_plots(out,train.records[i],train.segments[i],cfg,train,metrics)
    speaker_plots(out[1],train,root/"results",cfg["fft_reference"])
    sequence_plots(out,root,train,test,seq,metrics)
    dynamics(out[4],seq,metrics,bt1.framing(cfg)[1]/16)
    grid_plots(out[5],root,lock)
    final_plots(out,root,metrics,lock)
