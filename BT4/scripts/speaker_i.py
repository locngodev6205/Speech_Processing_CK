"""Audit all recordings and reproduce fold-2 S7_G2 scores for speaker I."""
from collections import Counter
import logging
from pathlib import Path
import sys

import numpy as np
from scipy.signal import spectrogram

from extend_hmm import ROOT,SPEAKER,context,fit_parallel,read_json
from src import evaluation as ev, recognition
from src.preprocessing import read_wav,segment
from src.visualization import plt,save


def acoustic(data, words, records, cfg):
    rows=[]
    for r in records:
        raw=read_wav(r.path,16000)
        s=segment(raw,cfg)
        a,b=s.bounds
        x=s.x[a:b]
        z=np.concatenate((s.x[:a],s.x[b:]))
        p=abs(np.fft.rfft(x*np.hanning(len(x))))**2
        rms=lambda v: float(np.sqrt(np.mean(v*v))) if len(v) else 0.
        ratio=20*np.log10(max(rms(x),1e-12)/max(rms(z),1e-12))
        before=s.energy_starts+cfg["energy_frame"]<=a
        after=s.energy_starts>=b
        peak=float(s.energy.max())
        rows.append(dict(file=r.file,speaker=r.speaker,code=r.code,word=words[r.code],sample_rate=16000,
            channels=1,bit_depth=16,raw_ms=len(raw)/16,retained_ms=len(x)/16,frames=len(s.frames),
            peak=float(abs(raw).max()),clip_fraction=float(np.mean(abs(raw)>=.999)),
            rms_raw=rms(raw),rms_retained=rms(x),region_to_edge_rms_db=ratio,
            zcr=float(np.mean(np.signbit(x[1:])!=np.signbit(x[:-1]))),
            spectral_centroid_hz=float(np.dot(p,np.fft.rfftfreq(len(x),1/16000))/p.sum()),
            left_ms=a/16,right_ms=(len(raw)-b)/16,
            edge_left_ste=float(s.energy[before].max(initial=0))/peak,
            edge_right_ste=float(s.energy[after].max(initial=0))/peak))
    ev.csv_out(SPEAKER/"acoustic_diagnostics.csv",rows)
    key=("file","speaker","word","frames","left_ms","right_ms","retained_ms","edge_left_ste","edge_right_ste")
    ev.csv_out(SPEAKER/"segmentation_diagnostics.csv",[{k:r[k] for k in key} for r in rows])
    base=[read_json(ROOT/"results/cv_folds"/f"S7_G2_F{i}.json") for i in range(1,6)]
    correct=Counter(p["speaker"] for f in base for p in f["predictions"] if p["correct"])
    speakers=sorted(correct.keys() | {r.speaker for r in records})
    columns=list(rows[0])[6:]
    result=[]
    for speaker in [*speakers,"others"]:
        subset=[r for r in rows if (r["speaker"]!="I" if speaker=="others" else r["speaker"]==speaker)]
        result.append(dict(speaker=speaker,correct=sum(correct.values())-correct["I"] if speaker=="others" else correct[speaker],
            wavs=len(subset),**{k:float(np.median([r[k] for r in subset])) for k in columns}))
    ev.csv_out(SPEAKER/"speaker_comparison.csv",result)
    others=[s for s in speakers if s!="I"]
    representative=("I",max(others,key=lambda s:correct[s]),
                    min(others,key=lambda s:abs(correct[s]-864/20)),
                    min(others,key=lambda s:correct[s]))
    ev.dump(SPEAKER/"representatives.json",list(representative))
    fig,axes=plt.subplots(2,3,figsize=(13,6),layout="constrained")
    metrics=("raw_ms","retained_ms","rms_retained","region_to_edge_rms_db","zcr","spectral_centroid_hz")
    labels=("WAV gốc (ms)","Vùng giữ (ms)","RMS vùng giữ","RMS trong/ngoài (dB)",
            "Tỷ lệ đổi dấu mẫu","Trọng tâm phổ (Hz)")
    for ax,key,label in zip(axes.flat,metrics,labels):
        ax.boxplot([[r[key] for r in rows if r["speaker"]==s] for s in representative]+
                   [[r[key] for r in rows if r["speaker"]!="I"]],tick_labels=(*representative,"19 còn lại"),showfliers=False)
        ax.set_ylabel(label)
    save(fig,SPEAKER/"figures/acoustics")
    return base


def example_plot(indices, records, features, cfg, words):
    fig,axes=plt.subplots(4,len(indices),figsize=(5*len(indices),9),squeeze=False,layout="constrained")
    max_t=max(len(read_wav(records[i].path,16000))/16 for i in indices)
    signal_max=max(abs(read_wav(records[i].path,16000)).max() for i in indices)
    for j,i in enumerate(indices):
        r=records[i]
        x=read_wav(r.path,16000)
        s=segment(x,cfg)
        a,b=s.bounds
        axes[0,j].plot(np.arange(len(x))/16,x,lw=.55)
        axes[0,j].set(title=f"{r.file} · {words[r.code]}",ylabel="Biên độ",ylim=(-signal_max,signal_max))
        axes[1,j].plot((s.energy_starts+240)/16,s.energy/s.energy.max())
        axes[1,j].axhline(s.threshold/s.energy.max(),color="crimson",ls="--")
        axes[1,j].set(ylabel="STE / đỉnh",ylim=(0,1.05))
        f,t,p=spectrogram(x,16000,nperseg=256,noverlap=192)
        axes[2,j].pcolormesh(t*1000,f,10*np.log10(np.maximum(p,1e-12)),vmin=-105,vmax=-35,
                             cmap="magma",rasterized=True)
        axes[2,j].set(ylabel="Hz")
        axes[3,j].imshow(features[i].T,origin="lower",aspect="auto",cmap="RdBu_r",vmin=-250,vmax=100,
                        extent=(a/16+7.5,a/16+7.5+len(features[i])*10,-.5,38.5))
        axes[3,j].set(ylabel="Hệ số MFCC",xlabel="Thời gian WAV (ms)")
        for ax in axes[:,j]:
            ax.axvline(a/16,color="#31a565",lw=.8);ax.axvline(b/16,color="#31a565",lw=.8)
            ax.set_xlim(0,max_t)
    save(fig,SPEAKER/f"figures/segments_{records[indices[0]].code}")


def run(data, workers):
    cfg,words,records,features,folds=context(data)
    base=acoustic(data,words,records,cfg)
    train,val=folds[1]
    assert "I" not in {records[i].speaker for i in train}
    models,diag,_=fit_parallel(train,7,2,45,workers)
    actual=recognition.scores([features[i] for i in val],models)
    preds=list(ev.prediction_rows([records[i] for i in val],words,actual))
    assert [x["predicted_code"] for x in preds]==[x["predicted_code"] for x in base[1]["predictions"]]
    np.testing.assert_allclose([x["best"] for x in preds],[x["best"] for x in base[1]["predictions"]],atol=1e-6)
    codes=list(words)
    out,changes,distances,tracks=[],[],[],[]
    relevant={"VC052","VC008"}
    oof_correct={x["file"] for f in base for x in f["predictions"] if x["correct"]}
    params=[]
    for c,m in models.items():
        params.extend(dict(code=c,word=words[c],state=s+1,mixture=g+1,weight=float(m.weights_[s,g]),
            stay=float(m.transmat_[s,s]),next=float(m.transmat_[s,s+1]) if s<6 else 0.,
            variance_mean=float(np.mean(m.covars_[s,g])),variance_median=float(np.median(m.covars_[s,g])),
            variance_c1=float(m.covars_[s,g,1]),variance_c2=float(m.covars_[s,g,2]))
            for s,g in np.ndindex(m.weights_.shape))
    ev.csv_out(SPEAKER/"fold2_parameters.csv",params)
    for i,p,v in zip(val,preds,actual):
        if p["speaker"]!="I":
            continue
        rank=list(np.argsort(-v,kind="stable"))
        true=codes.index(p["true_code"])
        x=features[i]
        out.append(dict(**p,frames=len(x),truth_score=v[true],truth_rank=rank.index(true)+1,
            top1=codes[rank[0]],top3=" ".join(codes[k] for k in rank[:3]),top5=" ".join(codes[k] for k in rank[:5]),
            top1_hit=rank.index(true)<1,top3_hit=rank.index(true)<3,top5_hit=rank.index(true)<5,
            true_minus_best=v[true]-v[rank[0]],true_score_per_frame=v[true]/len(x),
            best_score_per_frame=v[rank[0]]/len(x),**dict(zip(codes,v))))
        for label in sorted({p["true_code"],p["predicted_code"]}|relevant):
            m=models[label]
            _,path=m.decode(x,algorithm="viterbi")
            tracks.extend(dict(file=p["file"],model=label,frame=j+1,state=int(state)+1)
                          for j,state in enumerate(path))
            train_x=np.concatenate([features[k] for k in train if records[k].code==label])
            for block,a in zip(("static","delta","delta2"),(0,13,26)):
                u=x[:,a:a+13]
                ref=train_x[:,a:a+13]
                distances.append(dict(file=p["file"],model=label,block=block,
                    mean_distance_sd=float(np.sqrt(np.mean((u.mean(0)-ref.mean(0))**2/np.maximum(ref.var(0),1e-10)))),
                    variance_ratio=float(np.mean(u.var(0)/np.maximum(ref.var(0),1e-10)))))
    assert len(out)==52
    ev.csv_out(SPEAKER/"predictions_and_scores.csv",out)
    ev.csv_out(SPEAKER/"feature_distances.csv",distances)
    ev.csv_out(SPEAKER/"viterbi_paths.csv",tracks)
    counts=Counter(p["predicted_code"] for p in out)
    ev.csv_out(SPEAKER/"prediction_distribution.csv",[
        dict(code=c,word=words[c],predictions=n,false=sum(p["predicted_code"]==c and not p["correct"] for p in out),
             confused_from=" | ".join(p["true_word"] for p in out if p["predicted_code"]==c and not p["correct"]))
        for c,n in counts.most_common()])
    ev.dump(SPEAKER/"top_k_metrics.json",dict(fold=2,states=7,mixtures=2,files=len(out),
        **{f"top{k}":sum(p["truth_rank"]<=k for p in out) for k in (1,3,5)},
        median_rank=float(np.median([p["truth_rank"] for p in out]))))
    fig,ax=plt.subplots(1,2,figsize=(11,4),layout="constrained")
    ax[0].hist([p["truth_rank"] for p in out],bins=np.arange(1,54)-.5)
    ax[0].set(xlabel="Thứ hạng nhãn thật",ylabel="Số WAV",title="Speaker I · Forward ngoài fold")
    top=counts.most_common(10)
    ax[1].bar([words[c] for c,_ in top],[n for _,n in top],color="#267282")
    ax[1].tick_params(axis="x",rotation=45)
    ax[1].set(ylabel="Số dự đoán",title="Các nhãn được dự đoán nhiều nhất")
    save(fig,SPEAKER/"figures/forward")
    correct=next(p for p in out if p["correct"])
    wrong=max((p for p in out if not p["correct"]),key=lambda p:p["truth_rank"])
    fig,axs=plt.subplots(2,4,figsize=(14,7),layout="constrained")
    for axes,p in zip(axs,(correct,wrong)):
        idx=next(i for i in val if records[i].file==p["file"])
        refs=[i for i in train if records[i].code==p["true_code"] and records[i].file in oof_correct]
        example_plot([idx,refs[0]],records,features,cfg,words)
        train_x=np.concatenate([features[i] for i in train if records[i].code==p["true_code"]])
        for z,name,color in ((train_x,"Train fold 2","#267282"),(features[idx],"Speaker I","#c96943")):
            axes[0].scatter(z[:,1],z[:,2],s=7,alpha=.26,label=name,color=color)
            for ax,k in zip(axes[1:],(0,13,26)):
                ax.errorbar(range(13),z[:,k:k+13].mean(0),yerr=z[:,k:k+13].std(0),fmt=".",alpha=.7,color=color)
        axes[0].set(xlabel="c1",ylabel="c2",title=p["file"]+" · "+p["true_word"])
        axes[0].legend(fontsize=8)
        for ax,label in zip(axes[1:],("MFCC tĩnh","Delta","Delta-Delta")):
            ax.set(title=label,xlabel="Chỉ số hệ số",ylabel="Mean ± SD")
    save(fig,SPEAKER/"figures/features")
    print("Speaker I",read_json(SPEAKER/"top_k_metrics.json"),flush=True)


if __name__=="__main__":
    logging.getLogger("hmmlearn.base").setLevel(logging.ERROR)
    run(Path(sys.argv[1]),int(sys.argv[2]))
