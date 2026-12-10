"""Paired charts from a single real frame and the frozen CV/Test evaluations."""
import matplotlib.pyplot as plt
import numpy as np

from src import preprocessing as core
from src.evaluation import tabulate
from src.feature_extraction import mfcc
from src.visualization import Plot

COLORS = {"Power": "#2874a6", "Magnitude": "#a35427"}


def make_figures(out, record, segment, cfg, metrics, folds):
    chart = Plot(out)
    traces, vectors = {}, {}
    k = len(segment.frames) // 2
    for name in COLORS:
        vectors[name], traces[name] = mfcc(segment,cfg,trace=True,dimensions=13,spectrum=name.lower())
    a,b = traces.values()
    np.testing.assert_array_equal(a["windowed"],b["windowed"])
    np.testing.assert_array_equal(a["bank"],b["bank"])
    freq = np.fft.rfftfreq(cfg["fft_reference"],1/core.FS)
    sample_ms = np.arange(segment.frames.shape[1])*1000/core.FS
    start_ms = segment.frame_starts[k]*1000/core.FS
    caption = f"{record.name} · khung {k+1}/{len(segment.frames)} · bắt đầu {start_ms:g} ms"
    fig, axes = plt.subplots(1,2,figsize=(10.3,3.7),layout="constrained",sharey=True)
    for ax, stage, title in zip(axes,("frame","windowed"),("Khung RMS","Sau nhân Hamming")):
        ax.plot(sample_ms,a[stage][k],color=COLORS["Power"])
        ax.set(title=title,xlabel="ms tính từ đầu khung",ylabel="Biên độ / RMS")
    fig.suptitle(caption)
    chart.save(fig,"01_same_frame")
    fig,axes=plt.subplots(1,2,figsize=(10.3,3.7),layout="constrained",sharex=True)
    for ax,key,label in zip(axes,("magnitude","power"),("Magnitude · |FFT|","Power · |FFT|² / 512")):
        ax.plot(freq,a[key][k],color=COLORS[key.title()])
        ax.set(title=label,xlabel="Tần số (Hz)",ylabel="Độ lớn" if key=="magnitude" else "Công suất")
    fig.suptitle("Hai đầu vào từ cùng FFT một phía")
    chart.save(fig,"02_spectra")
    fig,ax=plt.subplots(figsize=(8.5,3.55),layout="constrained")
    colors=plt.get_cmap("tab20").colors
    for j,q in enumerate(a["bank"]):
        ax.plot(freq,q,color=colors[j%len(colors)],lw=1.1)
    ax.set(title="Cùng 26 bộ lọc tam giác · Slaney, 0–8.000 Hz",xlabel="Tần số (Hz)",ylabel="Trọng số")
    chart.save(fig,"03_shared_bank")

    index=np.arange(1,cfg["mel_filters"]+1)
    fig,axes=plt.subplots(1,2,figsize=(10.3,3.55),layout="constrained",sharex=True)
    for ax,(key,c) in zip(axes,COLORS.items()):
        ax.bar(index,traces[key]["energies"][k],color=c)
        ax.set(title=key,xlabel="Bộ lọc Mel",ylabel="Đầu ra tuyến tính")
    fig.suptitle("Đầu ra Mel trước Log · mỗi nhánh dùng đơn vị riêng")
    chart.save(fig,"04_filter_outputs")
    fig,ax=plt.subplots(figsize=(8.5,3.55),layout="constrained")
    for key,c in COLORS.items():
        ax.plot(index,traces[key]["logmel"][k],marker=".",color=c,label=key)
    ax.set(title="Cùng phép log cho hai đầu ra Mel",xlabel="Bộ lọc Mel",ylabel="10 log₁₀(giá trị đã chặn sàn)")
    ax.legend()
    chart.save(fig,"05_log_mel")
    fig,axes=plt.subplots(1,2,figsize=(10.4,3.65),layout="constrained")
    j=np.arange(13)
    for ax,inds,title in [(axes[0],j,"MFCC đủ 13 hệ số"),(axes[1],j[1:],"Phóng to c1–c12")]:
        for off,(name,c) in zip((-.18,.18),COLORS.items()):
            ax.bar(inds+off,vectors[name][k,inds],width=.34,color=c,label=name)
        ax.set(title=title,xlabel="Chỉ số hệ số",ylabel="Giá trị MFCC",xticks=inds)
        ax.legend()
    fig.suptitle(caption)
    chart.save(fig,"06_mfcc_vectors")
    tabulate(out/"frame_mfcc.csv",[dict(file=record.name,frame=k+1,start_ms=start_ms,
                coefficient=f"c{j}",power=float(vectors["Power"][k,j]),
                magnitude=float(vectors["Magnitude"][k,j]),
                magnitude_minus_power=float(vectors["Magnitude"][k,j]-vectors["Power"][k,j]))
                for j in range(13)])
    tabulate(out/"frame_mel.csv",[dict(filter=i+1,power_linear=float(a["energies"][k,i]),
              magnitude_linear=float(b["energies"][k,i]),power_log=float(a["logmel"][k,i]),
              magnitude_log=float(b["logmel"][k,i])) for i in range(len(index))])
    fig,axes=plt.subplots(1,2,figsize=(10.6,3.75),layout="constrained")
    for off,(name,c) in zip((-.18,.18),COLORS.items()):
        result=metrics[name]
        bars=axes[0].bar(np.arange(2)+off,[100*result[k] for k in ("cv_mean","test_accuracy")],
                         width=.34,label=name,color=c)
        axes[0].bar_label(bars,fmt="%.2f",padding=2,fontsize=9)
        r=[v for v in folds if v["variant"]==name]
        axes[1].plot([v["fold"] for v in r],[100*v["accuracy"] for v in r],marker="o",color=c,label=name)
    axes[0].set(xticks=range(2),xticklabels=("CV người nói","Test đối chứng"),ylim=(0,108),ylabel="Accuracy (%)")
    axes[0].legend(loc="lower center")
    axes[1].set(xticks=range(1,cfg["folds"]+1),xlabel="Fold",ylabel="Accuracy (%)",title="Cùng cách chia người nói")
    axes[1].legend()
    chart.save(fig,"07_accuracy")
    for i,split in enumerate(("cv","test"),8):
        key=f"{split}_confusion"
        chart.confusion(f"{i:02d}_{split}_confusion",metrics,tuple(COLORS),field=key)
