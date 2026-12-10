"""Compare the frozen profiles using authentic WAVs and the stored evaluations."""
from pathlib import Path
import sys
import json
from itertools import product

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from run import profile,EXPERIMENT
from src import preprocessing as pre
from src import evaluation as ev
from src.feature_extraction import mfcc
from src.visualization import rows

FIG=EXPERIMENT/"figures"
NAMES=("10ms","25ms")
COLOR=("#296d9b","#a75c32")


def save(fig,name):
    for ext in ("png","svg"):
        fig.savefig(FIG/f"{name}.{ext}",dpi=160)
    plt.close(fig)


def read(root,name):
    return json.loads((root/"results"/f"{name}.json").read_text())


def features(folder,configs):
    corpus={}
    counts=[]
    for split in ("Train","Test"):
        recordings=pre.load_split(folder,split)
        corpus[split]=[]
        for rec in recordings:
            seg=[pre.segment(rec.signal,frame_spec=pre.framing(cfg)) for cfg in configs]
            assert seg[0].thirds==seg[1].thirds and seg[0].bounds==seg[1].bounds
            assert not any(s.padded for s in seg)
            n=[len(s.frames) for s in seg]
            for (f,h),s in zip(map(pre.framing,configs),seg):
                assert s.frames.shape[1]==f and (np.diff(s.frame_starts)==h).all()
            counts.append(dict(split=split,file=rec.name,speaker=rec.speaker,vowel=rec.label,
                               segment_ms=(seg[0].thirds[1]-seg[0].thirds[0])/16,
                               frames_10ms=n[0],frames_25ms=n[1],below_25ms=False,
                               short_of_5_states_25ms=n[1]<5))
            corpus[split].append((rec,seg))
    ev.tabulate(EXPERIMENT/"frame_statistics.csv",counts)
    summaries=[]
    for split,group,name in product(corpus,("all",*pre.LABELS),NAMES):
        selected=[r for r in counts if r["split"]==split and (group=="all" or r["vowel"]==group)]
        x=np.asarray([r[f"frames_{name}"] for r in selected])
        summaries.append(dict(split=split,group=group,profile=name,wavs=len(x),total=int(x.sum()),
                              mean=float(x.mean()),median=float(np.median(x)),min=int(x.min()),
                              max=int(x.max()),std=float(x.std())))
    ev.tabulate(EXPERIMENT/"frame_summary.csv",summaries)
    return corpus,counts,summaries


def visuals(corpus,counts,configs):
    rec,segments=next(x for x in corpus["Train"] if x[0].name==configs[0]["example"])
    center=np.mean(segments[0].thirds)
    full=[]
    fig,axes=plt.subplots(2,1,figsize=(10,5.5),sharex=True,layout="constrained")
    for ax,c,s,cfg in zip(axes,COLOR,segments,configs):
        a,b=s.thirds
        f,h=pre.framing(cfg)
        ax.plot(np.arange(a,b)/16,s.x[a:b],color="#273848",lw=.8)
        for i,start in enumerate(s.frame_starts):
            ax.axvspan(start/16,(start+f)/16,color=c,alpha=.13)
            ax.hlines(ax.get_ylim()[0]*(1-.08*(i%4)),start/16,(start+f)/16,color=c,lw=1.4)
        ax.set(title=f"{f/16:g}/{h/16:g} ms · {len(s.frames)} khung · vùng đậm do chồng lấn",
               ylabel="Biên độ PCM")
        all_mfcc, trace=mfcc(s,cfg,trace=True)
        centers=(s.frame_starts+f/2)/16
        k=int(abs(centers-center/16).argmin())
        full.append((all_mfcc,trace,centers,k,f,h))
        ev.dump(FIG/f"example_{f}_metadata.json",dict(file=rec.name,frame=k+1,center_ms=float(centers[k])))
    axes[-1].set_xlabel("Thời gian gốc (ms)")
    fig.suptitle(rec.name)
    save(fig,"01_framing")
    fig,axs=plt.subplots(1,3,figsize=(12,3.8),layout="constrained")
    for (x,t,centers,k,f,h),c in zip(full,COLOR):
        label=f"{f/16:g} ms · {centers[k]:g} ms tâm"
        axs[0].plot(np.arange(f)/16,np.hamming(f),color=c,label=label)
        freq=np.fft.rfftfreq(512,1/16000)
        axs[1].plot(freq,t["magnitude"][k],color=c,label=label)
        axs[2].plot(freq,t["power"][k],color=c,label=label)
    axs[0].set(xlabel="ms trong khung",ylabel="Trọng số",title="Hamming")
    for ax,ttl,unit in zip(axs[1:],("FFT magnitude","Power"),("|FFT|","|FFT|²/512")):
        ax.set(xlim=(0,4000),xlabel="Hz",ylabel=unit,title=ttl)
    axs[1].legend(fontsize=8)
    save(fig,"02_window_spectra")
    fig,axs=plt.subplots(2,1,figsize=(10,6),layout="constrained",sharex=True)
    limits=[np.min([v[0][:,:13].min() for v in full]),np.max([v[0][:,:13].max() for v in full])]
    for ax,(x,t,centers,k,f,h) in zip(axs,full):
        dt=h/32
        im=ax.imshow(x[:,:13].T,extent=(centers[0]-dt,centers[-1]+dt,-.5,12.5),origin="lower",
                     aspect="auto",interpolation="nearest",vmin=limits[0],vmax=limits[1],cmap="RdBu_r")
        ax.set(title=f"{f/16:g}/{h/16:g} ms · {len(x)} × 13",ylabel="Hệ số MFCC")
    axs[-1].set_xlabel("Tâm khung (ms)")
    fig.colorbar(im,ax=list(axs),label="MFCC")
    save(fig,"03_mfcc")
    fig,axs=plt.subplots(2,2,figsize=(10,6),layout="constrained")
    for i,split in enumerate(corpus):
        for j,name in enumerate(NAMES):
            ax=axs[i,j]
            vals=[[r[f"frames_{name}"] for r in counts if r["split"]==split and r["vowel"]==l] for l in pre.LABELS]
            ax.boxplot(vals,tick_labels=pre.LABELS)
            ax.set(title=f"{split} · {name}",ylabel="Số khung/WAV",xlabel="Nguyên âm")
    save(fig,"04_frame_counts")
    edges=[]
    for split in corpus:
        for i,cfg in enumerate(configs):
            vv=[mfcc(s[i],cfg,dimensions=13) for r,s in corpus[split]]
            a=np.concatenate([v[:-1] for v in vv])
            b=np.concatenate([v[1:] for v in vv])
            r=np.corrcoef(a.T,b.T).diagonal(offset=13)
            edges.extend(dict(split=split,profile=NAMES[i],coefficient=j,pearson=float(p)) for j,p in enumerate(r))
    ev.tabulate(EXPERIMENT/"adjacent_mfcc_correlation.csv",edges)


def compare(roots):
    legacy,new=roots
    metrics=[read(p,"metrics") for p in roots]
    grid=[{r["id"]:r for r in rows(p/"results/hmm_grid.csv")} for p in roots]
    lock=[read(p,"locked") for p in roots]
    val=[read(p,"validation_predictions") for p in roots]
    folds=rows(new/"results/folds.csv")
    test=[rows(p/"results/test_predictions.csv") for p in roots]
    spec=dict(ev.HMM_BASELINES, D_cu=tuple(lock[0]["spec"]))
    result,changes=[],[]
    for alias in (*spec,"D_selection"):
        specs=(spec[alias],)*2 if alias in spec else tuple(tuple(l["spec"]) for l in lock)
        keys=[alias if alias.startswith("C") else "D" if alias=="D_selection" or i==0 else "D_fixed"
              for i in range(2)]
        for i, key in enumerate(keys):
            mm=metrics[i][key]
            g=grid[i][ev.tag(specs[i])]
            result.append(dict(experiment=alias,profile=NAMES[i],hmm=ev.tag(specs[i]),cv=mm["validation"],
                               cv_sd=mm["val_std"],test=mm["test"],correct=mm["correct"],fit_ms=mm["fit_ms"],
                               extract_ms=mm["extract_ms"],score_ms=mm["score_ms"],parameters=mm["parameters"],
                               cv_converged=g["converged_models"],cv_max_iter=g["max_iter_models"],
                               cv_decrease=g["decrease_models"],cv_successful_folds=g["successful_folds"]))
        for stage in ("CV","Test"):
            if stage=="CV":
                left=[(r["file"],r["label"],p) for r,p in zip(folds,val[0][ev.tag(specs[0])])]
                right=[(r["file"],r["label"],p) for r,p in zip(folds,val[1][ev.tag(specs[1])])]
            else:
                left,right=[[(r["file"],r["true"],r["predicted"]) for r in src if r["experiment"]==key]
                            for src,key in zip(test,keys)]
            assert [r[:2] for r in left]==[r[:2] for r in right]
            changes.extend(dict(experiment=alias,split=stage,file=r[0],true=r[1],before=r[2],after=s[2],
                                change=("Sai→Đúng" if s[2]==r[1] else "Đúng→Sai" if r[2]==r[1] else "Sai→Sai"))
                           for r,s in zip(left,right) if r[2]!=s[2])
    ev.tabulate(EXPERIMENT/"comparison.csv",result)
    ev.tabulate(EXPERIMENT/"changed_predictions.csv",changes)
    fig,axes=plt.subplots(1,2,figsize=(11,4.2),layout="constrained")
    for ax,k in zip(axes,("cv","test")):
        for i,(name,c) in enumerate(zip(NAMES,COLOR)):
            y=[100*r[k] for r in result if r["profile"]==name]
            b=ax.bar(np.arange(5)+(-.18+i*.36),y,width=.34,color=c,label=name)
            ax.bar_label(b,fmt="%.1f",fontsize=8,padding=2)
        ax.set(title="CV theo người nói" if k=="cv" else "Test đã từng dùng",
               ylim=(0,105),xticks=range(5),xticklabels=("C1","C2","C3","D cũ","Mỗi bản tự chọn"),ylabel="Accuracy (%)")
        ax.legend(loc="lower center")
    save(fig,"05_accuracy")


if __name__=="__main__":
    configs,roots=zip(*(profile(name) for name in NAMES))
    data=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT.parent.parent/"Dataset_vowels"
    FIG.mkdir(exist_ok=True)
    corpus, counts, _=features(data,configs)
    visuals(corpus,counts,configs)
    compare(roots)
