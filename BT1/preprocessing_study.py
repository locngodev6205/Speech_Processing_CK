"""Khảo sát Train, độc lập với cấu hình chính thức. Chạy python preprocessing_study.py."""
from fractions import Fraction
from itertools import product
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from vowel_fft import DATA, FS, OUTPUT, feature_matrix, leave_one_speaker_out, load_split, segment, write_csv

RATIOS = tuple(Fraction(x) for x in ("0.10", "0.20", "0.25", "1/3", "0.40", "0.50", "0.60", "0.75", "1"))
LENGTHS = (10, 15, 20, 25, 30, 35, 40, 50)
HOPS = (2.5, 5, 7.5, 10, 12.5, 15, 20, 25)
BASE = (Fraction(1, 3), 25, 10)
NFFT = 1024
OUT = OUTPUT / "preprocessing_study"


def region(seg, ratio):
    start, stop = seg.bounds
    duration = stop - start
    # Làm tròn mỗi biên xuống như pipeline gốc, lệch tâm lý tưởng dưới một mẫu.
    left = start + int(duration * (1 - ratio) / 2)
    right = start + int(duration * (1 + ratio) / 2)
    return left, right


def features(clips, count, shift, window, nfft=NFFT):
    vectors, details, influence = [], [], []
    for x in clips:
        pad = max(0, count - len(x))
        gain = np.sqrt(np.mean(x**2))
        signal = np.pad(x, (0, pad)) if pad else x
        frames = sliding_window_view(signal, count)[::shift]
        spectra = np.abs(np.fft.fft(frames / gain * window, n=nfft, axis=1))
        mean = spectra.mean(axis=0)
        vectors.append(mean)
        n = len(frames)
        details.append((n, pad, max(0, len(x) - count - (n - 1) * shift), len(x)))
        influence.append(float(np.linalg.norm(spectra-mean, axis=1).mean() /
                               ((n-1)*np.linalg.norm(mean))) if n>1 else np.nan)
    return np.stack(vectors), np.asarray(details), influence


def save(fig, name):
    for ext in ("png", "svg"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=220, facecolor="white")
    plt.close(fig)


def stability(records, segments, labels):
    # Năm tâm khung cách đều quanh 1/6, 1/2, 5/6. Cùng độ dài và bước dịch.
    rows = []
    count, shift = 320, 40
    for rec, seg in zip(records, segments):
        a, b = seg.bounds
        row = dict(file=rec.name, label=rec.label)
        for name, fraction in zip(("first","middle","last"), (1/6,1/2,5/6)):
            center = round(a + (b-a)*fraction)
            starts = center-count//2 + np.arange(-2,3)*shift
            assert starts[0] >= a and starts[-1]+count <= b
            frames = sliding_window_view(seg.x, count)[starts]
            spec = np.abs(np.fft.rfft(frames*np.hamming(count), n=NFFT))
            spec /= np.linalg.norm(spec,axis=1,keepdims=True)
            row[name] = float(np.mean(1-np.sum(spec[1:]*spec[:-1],axis=1)))
        rows.append(row)
    write_csv(OUT/"stability.csv",rows)
    values = np.array([[r[k] for k in ("first","middle","last")] for r in rows])
    fig, ax = plt.subplots(figsize=(8,4.5),layout="constrained")
    ax.boxplot(values,showfliers=False)
    ax.set(xticks=[1,2,3],xticklabels=["Đầu","Giữa","Cuối"],ylabel="1 − cosine phổ giữa hai khung kề",
           title="Biến thiên phổ cục bộ · 140 WAV Train")
    save(fig,"05_local_stability")
    return values


def plots(example, details, rows):
    ratios = [float(r*100) for r in RATIOS]
    x = example.x
    a,b = example.bounds
    fig, ax = plt.subplots(figsize=(10,5),layout="constrained")
    ax.plot(np.arange(a,b)*1000/FS,x[a:b],color="#526575",lw=.6)
    peak=max(abs(x[a:b]))
    for i,r in enumerate(RATIOS):
        l,h=region(example,r)
        y=peak*(1.2+i*.18)
        ax.plot(np.array([l,h])*1000/FS,[y,y],marker="|")
        ax.annotate(f"{float(r*100):.2f}%",(h*1000/FS,y),xytext=(5,0),textcoords="offset points")
    ax.margins(x=.12)
    ax.set(title="01MDA/a.wav · cùng tâm vùng nguyên âm",xlabel="Thời gian trong WAV (ms)",ylabel="Biên độ sau bỏ DC")
    save(fig,"01_regions")

    fig, axes = plt.subplots(1,2,figsize=(12,5),layout="constrained")
    for i,length in enumerate(LENGTHS):
        axes[0].barh(i,length,left=-length/2,height=.56,color="#187299")
    axes[0].set(yticks=range(8),yticklabels=LENGTHS,xlabel="ms quanh tâm khung",ylabel="Khung (ms)",title="Cùng tâm, khác độ dài")
    for i,hop in enumerate(HOPS):
        for j in range(3):
            axes[1].barh(i+(j-1)*.22,25,left=j*hop,height=.19,alpha=.8)
    axes[1].set(yticks=range(8),yticklabels=HOPS,xlabel="Thời gian (ms)",ylabel="Bước dịch (ms)",title="Ba khung 25 ms cho mỗi bước dịch")
    save(fig,"02_frame_geometry")

    fig, ax = plt.subplots(figsize=(10,4.7),layout="constrained")
    center=sum(example.thirds)//2
    for length in LENGTHS:
        n=int(length*FS/1000)
        frame=x[center-n//2:center+n//2]
        w=np.hamming(n)
        mag=np.abs(np.fft.rfft(frame*w,n=NFFT))/w.sum()
        ax.plot(np.fft.rfftfreq(NFFT,1/FS),20*np.log10(np.maximum(mag,1e-9)),label=f"{length} ms")
    ax.set(xlim=(0,2600),ylim=(-78,-10),xlabel="Hz",ylabel="20 log₁₀(|FFT| / Σw) (dB)",title="01MDA/a.wav · cùng tâm · NFFT 1024")
    ax.legend(ncols=4)
    save(fig,"03_fft_lengths")

    keys = ("ratio_pct","frame_ms","hop_ms")
    groups = [[r for r in rows if r[f"ofat_{k}"]] for k in keys]
    fig, axes = plt.subplots(3,3,figsize=(13,10),layout="constrained")
    for j,(key,group) in enumerate(zip(keys,groups)):
        group.sort(key=lambda r:r[key])
        xx=[r[key] for r in group]
        get=lambda r: tuple(r[k] for k in keys)
        axes[0,j].plot(xx,[r["accuracy_pct"] for r in group],"o-")
        axes[0,j].set(title=("Tỷ lệ vùng giữa (%)","Độ dài khung (ms)","Bước dịch (ms)")[j],ylabel="LOSO (%)")
        axes[1,j].boxplot([details[get(r)][:,0] for r in group],showfliers=False)
        axes[1,j].set(xticks=np.arange(1,len(xx)+1),xticklabels=[f"{n:.3g}" for n in xx],ylabel="Khung / WAV")
        axes[2,j].plot(xx,[r["feature_ms"] for r in group],"o-")
        axes[2,j].set(ylabel="Trích đặc trưng 140 WAV (ms)")
    save(fig,"04_ofat_frames_timing")

    fig, axes = plt.subplots(3,3,figsize=(14,10),layout="constrained",sharex=True,sharey=True)
    low=min(r["accuracy_pct"] for r in rows)
    high=max(r["accuracy_pct"] for r in rows)
    lookup={tuple(r[k] for k in keys):r["accuracy_pct"] for r in rows}
    for ax,r in zip(axes.flat,ratios):
        cells=[[lookup.get((r,l,h),np.nan) for h in HOPS] for l in LENGTHS]
        im=ax.imshow(cells,aspect="auto",vmin=low,vmax=high,cmap="viridis")
        ax.set(title=f"Giữ {r:.3g}%",xticks=range(8),xticklabels=HOPS,yticks=range(8),yticklabels=LENGTHS)
    fig.supxlabel("Bước dịch (ms)");fig.supylabel("Độ dài khung (ms)")
    fig.colorbar(im,ax=axes,label="LOSO (%)")
    save(fig,"06_interaction")


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","axes.grid":True,"grid.alpha":.2,"svg.fonttype":"path"})
    train=load_split(DATA,"Train")
    segments=[segment(rec.signal) for rec in train]
    labels=np.array([rec.label for rec in train])
    details, rows, files = {}, [], []
    for ratio,length,hop in product(RATIOS,LENGTHS,HOPS):
        if hop>length:
            continue
        n,step=int(length*FS/1000),int(hop*FS/1000)
        win=np.hamming(n)
        clips=[s.x[slice(*region(s,ratio))] for s in segments]
        measurements=[]
        for _ in range(3):
            t=perf_counter()
            v,d,influence=features(clips,n,step,win)
            measurements.append((perf_counter()-t)*1000)
        is_base=(ratio,length,hop)==BASE
        if is_base:
            np.testing.assert_array_equal(v,feature_matrix(segments,NFFT,True))
        correct=int(np.count_nonzero(leave_one_speaker_out(v,train)==labels))
        pct=float(ratio*100)
        shift_corr=float(win[:-step]@win[step:]/(win@win))
        retained=np.asarray(influence)
        finite=np.isfinite(retained)
        rows.append(dict(ratio_pct=pct,frame_ms=length,hop_ms=hop,nfft=NFFT,baseline=is_base,
                         ofat_ratio_pct=length==25 and hop==10,ofat_frame_ms=ratio==BASE[0] and hop==10,
                         ofat_hop_ms=ratio==BASE[0] and length==25, correct=correct,total=len(train),
                         accuracy_pct=100*correct/len(train),frame_median=float(np.median(d[:,0])),
                         frame_total=int(d[:,0].sum()),short_files=int((d[:,1]>0).sum()),
                         short_pad_samples=int(d[:,1].sum()),unused_tail_samples=int(d[:,2].sum()),
                         unused_tail_files=int((d[:,2]>0).sum()),fft_zeros_per_frame=NFFT-n,
                         overlap_pct=100*(1-step/n),hamming_overlap_correlation=shift_corr,
                         jackknife_relative=float(np.median(retained[finite])) if finite.any() else "",
                         jackknife_files=int(finite.sum()),feature_ms=float(np.median(measurements))))
        details[pct,length,hop]=d
        for rec,(frames,pad,tail,used) in zip(train,d):
            files.append(dict(file=rec.name,ratio_pct=pct,frame_ms=length,hop_ms=hop,
                              region_samples=int(used),frames=int(frames),short_pad=int(pad),unused_tail=int(tail)))
    write_csv(OUT/"configurations.csv",rows)
    write_csv(OUT/"framing_by_wav.csv",files)
    values=stability(train,segments,labels)
    print("Variability median:",np.median(values,axis=0),
          "middle less than both:",int(((values[:,1]<values[:,0])&(values[:,1]<values[:,2])).sum()))
    plots(segments[next(i for i,r in enumerate(train) if r.name=="01MDA/a.wav")],details,rows)


if __name__ == "__main__":
    main()
