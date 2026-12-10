"""Đánh giá lại ba cấu hình đã chốt, không dò tham số bằng Test."""
from fractions import Fraction
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np

from preprocessing_study import BASE, OUT, features, region
from vowel_fft import (DATA, FFTS, FS, LABELS, SPLITS, centroids, classify, confusion_counts,
                       feature_matrix, leave_one_speaker_out, load_split, segment, write_csv)

PRESETS = (
    ("baseline", "Baseline", BASE),
    ("middle_short", "1/3 · 10/2,5 ms", (BASE[0], 10, 2.5)),
    ("whole_short", "100% · 10/2,5 ms", (Fraction(1), 10, 2.5)),
)
DEST = OUT / "test_reevaluation"


def extract(clips, length, hop, nfft):
    n, step = int(length*FS/1000), int(hop*FS/1000)
    w = np.hamming(n)
    times = []
    for _ in range(7):
        start = perf_counter()
        vectors, details, _ = features(clips, n, step, w, nfft)
        times.append((perf_counter()-start)*1000)
    return vectors, int(details[:,0].sum()), float(np.median(times))


def plot(summary, matrices):
    fig, axes = plt.subplots(1,3,figsize=(12,4.3),layout="constrained",sharey=True)
    for ax,nfft in zip(axes,FFTS):
        for j,(field,label,color) in enumerate((("loso_pct","Train LOSO","#27648c"),
                                                  ("test_pct","Test đã dùng","#a85631"))):
            group=[row for row in summary if row["nfft"]==nfft]
            pos=np.arange(3)+(j-.5)*.33
            bars=ax.bar(pos,[row[field] for row in group],.33,label=label,color=color)
            ax.bar_label(bars,fmt="%.2f",padding=3,fontsize=8)
        ax.set(xticks=np.arange(3),xticklabels=["Baseline","1/3\n10/2,5 ms","100%\n10/2,5 ms"],
               title=f"NFFT {nfft}",ylim=(0,106))
    axes[0].set_ylabel("Tỷ lệ đúng (%)")
    axes[-1].legend(loc="lower right")
    fig.suptitle("Train LOSO và đánh giá lại trên cùng 70 WAV Test")
    for ext in ("png","svg"):
        fig.savefig(DEST/f"loso_vs_test.{ext}",dpi=220,facecolor="white")
    plt.close(fig)
    fig, axes = plt.subplots(3,3,figsize=(10,9),layout="constrained")
    for i,(tag,label,_) in enumerate(PRESETS):
        for j,nfft in enumerate(FFTS):
            ax = axes[i,j]
            cm = matrices[tag,nfft]
            ax.imshow(cm,vmin=0,vmax=14,cmap="Blues")
            for a,b in np.ndindex(cm.shape):
                ax.text(b,a,str(cm[a,b]),ha="center",va="center",
                        color="white" if cm[a,b]>8 else "#233648")
            ax.set(xticks=range(5),yticks=range(5),xticklabels=LABELS,yticklabels=LABELS,
                   title=f"{label} · {nfft}")
    fig.supxlabel("Nhãn dự đoán")
    fig.supylabel("Nhãn thật")
    for ext in ("png","svg"):
        fig.savefig(DEST/f"confusions.{ext}",dpi=220,facecolor="white")
    plt.close(fig)


def main():
    DEST.mkdir(parents=True,exist_ok=True)
    train, test = (load_split(DATA,name) for name in ("Train","Test"))
    assert len(train)==140 and len(test)==70
    assert not ({r.speaker for r in train}&{r.speaker for r in test})
    train_seg, test_seg = ([segment(r.signal) for r in split] for split in (train,test))
    labels, truth = (np.array([r.label for r in split]) for split in (train,test))
    summary, predictions, changes = [], [], []
    matrices, saved, baseline = {}, {}, {}
    for tag, _, (ratio,length,hop) in PRESETS:
        a,b = ([s.x[slice(*region(s,ratio))] for s in segs] for segs in (train_seg,test_seg))
        for nfft in FFTS:
            train_v,tr_frames,tr_ms=extract(a,length,hop,nfft)
            test_v,te_frames,te_ms=extract(b,length,hop,nfft)
            model=centroids(train_v,labels)
            pred,dist=classify(test_v,model)
            cv=leave_one_speaker_out(train_v,train)
            cm=confusion_counts(truth,pred)
            matrices[tag,nfft]=cm
            saved[f"{tag}_{nfft}"]=model
            if tag == "middle_short":
                np.testing.assert_array_equal(train_v,feature_matrix(train_seg,nfft,True))
                np.testing.assert_array_equal(test_v,feature_matrix(test_seg,nfft,True))
            if tag == "baseline":
                baseline[nfft]=pred
            fixes=losses=changed_wrong=0
            for rec, p, old, d in zip(test,pred,baseline[nfft],dist):
                wav=str((DATA/SPLITS["Test"]/rec.name).resolve(strict=True))
                predictions.append(dict(config=tag,nfft=nfft,file=rec.name,true=rec.label,predicted=p,
                                        wav=wav,**{f"d_{k}":float(v) for k,v in zip(LABELS,d)}))
                if p!=old:
                    if p==rec.label:
                        kind="sai→đúng"
                        fixes+=1
                    elif old==rec.label:
                        kind="đúng→sai"
                        losses+=1
                    else:
                        kind="sai→sai khác"
                        changed_wrong+=1
                    changes.append(dict(config=tag,nfft=nfft,file=rec.name,true=rec.label,baseline=old,
                                        predicted=p,change=kind,wav=wav))
            loso_correct=int(np.count_nonzero(cv==labels))
            test_correct=int(cm.trace())
            summary.append(dict(config=tag,nfft=nfft,ratio_pct=100*float(ratio),frame_ms=length,hop_ms=hop,
                                loso_correct=loso_correct,loso_pct=100*loso_correct/len(train),
                                test_correct=test_correct,test_pct=100*test_correct/len(test),
                                train_frames=tr_frames,test_frames=te_frames,total_frames=tr_frames+te_frames,
                                train_ms=tr_ms,test_ms=te_ms,total_ms=tr_ms+te_ms,
                                fixes=fixes,losses=losses,changed_wrong=changed_wrong))
    write_csv(DEST/"summary.csv",summary)
    write_csv(DEST/"predictions.csv",predictions)
    if changes:
        write_csv(DEST/"changes.csv",changes)
    write_csv(DEST/"confusion.csv",[
        dict(config=tag,nfft=nfft,true=label,**dict(zip(LABELS,row)))
        for (tag,nfft),cm in matrices.items() for label,row in zip(LABELS,cm)
    ])
    np.savez_compressed(DEST/"centroids.npz",labels=np.array(LABELS),**saved)
    plot(summary,matrices)


if __name__=="__main__":
    main()
