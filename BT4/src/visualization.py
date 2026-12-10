"""Authentic figures for BT4, using a headless Matplotlib backend."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def save(fig, stem):
    stem.parent.mkdir(exist_ok=True, parents=True)
    for ext in (".png",".svg"):
        fig.savefig(stem.with_suffix(ext),dpi=160,bbox_inches="tight",facecolor="white")
    plt.close(fig)


def confusion_plot(path, matrix, codes, title):
    fig,ax=plt.subplots(figsize=(12,11),layout="constrained")
    image=ax.imshow(matrix,cmap="Blues")
    ticks=np.arange(len(codes))
    ax.set(xticks=ticks,yticks=ticks,xticklabels=codes,yticklabels=codes,
           xlabel="Dự đoán",ylabel="Nhãn thật",title=f"Confusion matrix · {title}")
    ax.tick_params(axis="x",labelrotation=90,labelsize=5)
    ax.tick_params(axis="y",labelsize=5)
    fig.colorbar(image,ax=ax,label="Số WAV")
    save(fig,path)


def preparation(root, records, cfg, words):
    import csv
    from scipy.signal import spectrogram
    from .preprocessing import read_wav, segment
    from .feature_extraction import mfcc

    out=root/"outputs"
    rate=cfg["sample_rate"]
    stats=list(csv.DictReader((root/"results/frame_statistics.csv").open(encoding="utf-8-sig")))
    from .evaluation import csv_out
    csv_out(root/"results/frame_by_word.csv",[
        dict(code=code,word=words[code],min_frames=min(vals),max_frames=max(vals),
             mean_frames=float(np.mean(vals)),median_frames=float(np.median(vals)),
             mean_duration_ms=float(np.mean([float(r["duration_ms"]) for r in stats if r["code"]==code])))
        for code in words for vals in [[int(r["frames"]) for r in stats if r["code"]==code]]])
    risky=sorted(stats,key=lambda x: -float(x["cut_energy_ratio"]))[:3]
    examples=[records[0],*[next(r for r in records if r.file==x["file"]) for x in risky]]
    fig, ax=plt.subplots(1,2,figsize=(10,3.5),layout="constrained")
    ax[0].hist([int(r["frames"]) for r in stats],bins=32,color="#267282")
    ax[0].set(xlabel="Frame/WAV",ylabel="Số WAV",title="1.040 WAV Train")
    ax[1].hist([10*np.log10(float(r["cut_energy_ratio"])) for r in stats if float(r["cut_energy_ratio"])>0],
               bins=32,color="#267282")
    ax[1].set(xlabel="Năng lượng đỉnh ngoài vùng / đỉnh toàn WAV (dB)",
              ylabel="Số WAV",title="Mức năng lượng ở vùng bị cắt")
    save(fig,out/"00_dataset/coverage")
    for index,record in enumerate(examples):
        raw=read_wav(record.path,rate)
        s=segment(raw,cfg)
        a,b=s.bounds
        x=s.x
        t=np.arange(len(x))/rate
        third=(b-a)//3
        fig,ax=plt.subplots(5,1,figsize=(11,11),layout="constrained")
        fig.suptitle(f"{record.file} · {words[record.code]} · Train")
        ax[0].plot(t,raw,lw=.55); ax[0].axvspan(a/rate,b/rate,alpha=.22,color="seagreen",label="Vùng giữ")
        ax[0].axvspan((a+third)/rate,(b-third)/rate,alpha=.26,color="darkorange",label="1/3 giữa để đối chiếu")
        ax[0].legend();ax[0].set(ylabel="Biên độ",title="Waveform WAV gốc")
        ax[1].plot((s.energy_starts+cfg["energy_frame"]/2)/rate,s.energy)
        ax[1].axhline(s.threshold,ls="--",color="crimson",label="mean(E)/2")
        for edge in (a,b):
            ax[1].axvline(edge/rate,color="seagreen")
        ax[1].legend();ax[1].set(ylabel="STE")
        for axis,x_view,offset,title in ((ax[3],raw,0,"Spectrogram toàn WAV"),
                                         (ax[4],x[a:b],a/rate,"Spectrogram vùng giữ")):
            freq,times,power=spectrogram(x_view,rate,nperseg=256,noverlap=192)
            im=axis.pcolormesh(times+offset,freq,10*np.log10(np.maximum(power,1e-12)),
                              shading="auto",vmin=-100,vmax=-30,cmap="magma",rasterized=True)
            axis.set(title=title,ylabel="Hz",ylim=(0,8000))
        ax[2].plot(t[a:b],x[a:b],lw=.65);ax[2].set(title="Waveform vùng giữ",ylabel="Biên độ")
        for axis in ax:
            axis.set_xlabel("Thời gian gốc (s)")
        fig.colorbar(im,ax=ax[3:],label="PSD (dB)")
        save(fig,out/f"01_preprocessing/example_{index}")
    r=examples[0]
    s=segment(read_wav(r.path,rate),cfg)
    sequence, trace=mfcc(s,cfg,trace=True)
    k=len(sequence)//2
    fig,ax=plt.subplots(3,3,figsize=(13,9),layout="constrained")
    fig.suptitle(f"MFCC từ {r.file} · {words[r.code]} · frame {k+1}/{len(sequence)}")
    first=s.starts[k]
    sl=slice(first,first+cfg["frame_size"]+cfg["hop"])
    ax[0,0].plot(np.arange(sl.start,sl.stop)/16,s.x[sl],lw=.7)
    for j in (0,1):
        a=(first+j*cfg["hop"])/16
        ax[0,0].axvspan(a,a+25,alpha=.21,color=("blue","orange")[j])
    ax[0,0].set(title="Hai frame liền nhau · overlap 15 ms",xlabel="ms")
    ax[0,1].plot(np.arange(400)/16,trace["frame"][k],alpha=.5,label="Gốc")
    ax[0,1].plot(np.arange(400)/16,trace["windowed"][k],label="Hamming")
    ax[0,1].set(title="Nhân cửa sổ",xlabel="ms");ax[0,1].legend()
    freq=np.fft.rfftfreq(512,1/rate)
    ax[0,2].plot(freq,trace["power"][k])
    ax[0,2].set(title="Power = |FFT|² / 512",xlabel="Hz")
    ax[1,0].plot(freq,trace["bank"].T)
    ax[1,0].set(title="26 bộ lọc Slaney",xlabel="Hz")
    ax[1,1].stem(np.arange(1,27),trace["logmel"][k])
    ax[1,1].set(title="Log-Mel",xlabel="Bộ lọc",ylabel="dB")
    ax[1,2].stem(np.arange(13),sequence[k,:13])
    ax[1,2].set(title="DCT-II → MFCC",xlabel="Hệ số")
    for i,(low,high,title) in enumerate(((13,26,"Delta"),(26,39,"Delta-Delta"),(0,39,"Chuỗi MFCC 39 chiều"))):
        axis=ax[2,i]
        data=sequence[:,low:high].T
        im=axis.imshow(data,aspect="auto",origin="lower",cmap="RdBu_r",
                       extent=(7.5,(len(sequence)-1)*10+17.5,low-.5,high-.5))
        fig.colorbar(im,ax=axis,shrink=.72)
        axis.set(title=title,xlabel="Thời gian tương đối (ms)",ylabel="Chỉ số đặc trưng")
    save(fig,out/"02_mfcc/pipeline")


def train_figures(root,records,features,cfg,models,em,snapshots,ranked,oof,words,mock_rows,mock_score):
    from collections import Counter
    from matplotlib.patches import Ellipse
    from .preprocessing import read_wav, segment
    from .evaluation import csv_out

    out=root/"outputs"
    preparation(root,records,cfg,words)
    fig,ax=plt.subplots(2,3,figsize=(13,8),layout="constrained")
    heat=np.full((len(cfg["states"]),len(cfg["mixtures"])),np.nan)
    for r in ranked:
        heat[cfg["states"].index(r["states"]),cfg["mixtures"].index(r["mixtures"])]=100*r["accuracy"]
    image=ax[0,0].imshow(heat,cmap="Blues",aspect="auto")
    for i,j in np.ndindex(heat.shape):
        ax[0,0].text(j,i,f"{heat[i,j]:.2f}",ha="center",
                     color="white" if heat[i,j]>np.nanmean(heat) else "#101721")
    ax[0,0].set(xticks=range(len(cfg["mixtures"])),xticklabels=cfg["mixtures"],
                yticks=range(len(cfg["states"])),yticklabels=cfg["states"],
                xlabel="Gaussian/state",ylabel="State",title="OOF Accuracy (%)")
    fig.colorbar(image,ax=ax[0,0])
    for m in cfg["mixtures"]:
        ordered=sorted((r for r in ranked if r["mixtures"]==m),key=lambda r:r["states"])
        ax[0,1].plot([r["states"] for r in ordered],[100*r["accuracy"] for r in ordered],
                     marker="o",label=f"{m} G/state")
    for s in cfg["states"]:
        ordered=sorted((r for r in ranked if r["states"]==s),key=lambda r:r["mixtures"])
        ax[0,2].plot([r["mixtures"] for r in ordered],[100*r["accuracy"] for r in ordered],
                     marker="o",label=f"{s} state")
    ax[0,1].set(xlabel="State",ylabel="CV (%)");ax[0,1].legend()
    ax[0,2].set(xlabel="Gaussian/state",ylabel="CV (%)");ax[0,2].legend(fontsize=8)
    for axis,key,label in zip(ax[1],("accuracy","fit_s","parameters"),
                             ("CV (%)","Tổng thời gian fit các fold (s)","Tham số của 52 mô hình")):
        sets=sorted(ranked,key=lambda r:(r["states"],r["mixtures"]))
        axis.bar([f'{r["states"]}×{r["mixtures"]}' for r in sets],
                 [r[key]*(100 if key=="accuracy" else 1) for r in sets],color="#267282")
        axis.set_ylabel(label);axis.tick_params(axis="x",rotation=60,labelsize=7)
    save(fig,out/"06_grid/grid")

    fig,axis=plt.subplots(figsize=(8,4),layout="constrained")
    for m in cfg["mixtures"]:
        group=[r for r in ranked if r["mixtures"]==m]
        axis.scatter([r["parameters"] for r in group],[100*r["accuracy"] for r in group],
                     label=f"{m} Gaussian/state")
        for r in group:
            axis.annotate(str(r["states"]),(r["parameters"],100*r["accuracy"]),
                          xytext=(3,4),textcoords="offset points",fontsize=8)
    axis.set(xlabel="Tham số của 52 mô hình",ylabel="Validation OOF (%)",
             title="Accuracy theo độ phức tạp · ký số là số state")
    axis.legend()
    save(fig,out/"06_grid/accuracy_cost")

    errors=Counter((r["true_code"],r["predicted_code"]) for r in oof if not r["correct"])
    top=errors.most_common(10)
    pairs=[dict(true=a,predicted=b,true_word=words[a],predicted_word=words[b],count=n)
           for (a,b),n in top]
    csv_out(root/"results/confusion_pairs.csv",pairs,["true","predicted","true_word","predicted_word","count"])
    codes=list(words)
    representatives=list(dict.fromkeys([c for (a,b),_ in top[:2] for c in (a,b)] or codes[:3]))
    fig,ax=plt.subplots(1,2,figsize=(12,4.7),layout="constrained")
    ax[0].barh([f'{p["true_word"]} → {p["predicted_word"]}' for p in pairs][::-1],
               [p["count"] for p in pairs][::-1],color="#ac5943")
    ax[0].set(title="Nhầm lẫn OOF thường gặp",xlabel="Số WAV")
    for c in representatives:
        points=np.concatenate([x[:,1:3] for r,x in zip(records,features) if r.code==c])
        ax[1].scatter(*points.T,s=7,alpha=.28,label=words[c])
    ax[1].set(xlabel="c1",ylabel="c2",title="Frame Train · các từ trong cặp nhầm OOF")
    ax[1].legend()
    save(fig,out/"07_validation/errors_and_mfcc")

    details=representatives
    if len(details)>1:
        fig,axis=plt.subplots(figsize=(6,5),layout="constrained")
        matrix=np.array([[errors[a,b] for b in details] for a in details])
        axis.imshow(matrix,cmap="Oranges")
        for i,j in np.ndindex(matrix.shape):
            axis.text(j,i,str(matrix[i,j]),ha="center",va="center")
        axis.set(xticks=range(len(details)),yticks=range(len(details)),
                 xticklabels=[words[c] for c in details],yticklabels=[words[c] for c in details],
                 xlabel="Từ dự đoán",ylabel="Từ thật",title="Ô nhầm lẫn OOF · bỏ đường chéo")
        save(fig,out/"07_validation/confusion_focus")
    fig,axes=plt.subplots(2,1,figsize=(12,7),layout="constrained")
    for axis,key,title in zip(axes,("true_code","speaker"),("Theo từ","Theo speaker")):
        buckets=sorted({r[key] for r in oof})
        vals=[np.mean([r["correct"] for r in oof if r[key]==b]) for b in buckets]
        axis.bar(buckets,100*np.asarray(vals),color="#267282")
        axis.tick_params(axis="x",labelrotation=90,labelsize=6)
        axis.set(title=title,ylabel="OOF Accuracy (%)",ylim=(0,105))
    save(fig,out/"07_validation/accuracy_groups")

    fig,ax=plt.subplots(1,2,figsize=(12,5),layout="constrained")
    for c in codes:
        d=em[c]
        ax[0].plot(np.arange(len(d["history"]))+1,np.asarray(d["history"])/d["observations"],
                   alpha=.34)
    ax[0].set(xlabel="Iteration",ylabel="Log-likelihood / frame",title="EM · 52 HMM fit toàn Train")
    status=Counter(d["status"] for d in em.values())
    ax[1].bar(list(status),list(status.values()),color="#267282")
    ax[1].set(ylabel="Số HMM",title="Trạng thái dừng")
    save(fig,out/"04_em/em")

    for c in representatives[:2]:
        history=snapshots[c]
        np.savez_compressed(root/f"results/gaussians_{c}.npz", **{
            key:np.stack([h[key] for h in history]) for key in history[0]})
        csv_out(root/f"results/gaussians_{c}.csv",[
            dict(iteration=i,state=s+1,mixture=m+1,mean_c1=mean[1],mean_c2=mean[2],
                 variance_c1=snap["covars"][s,m,1],variance_c2=snap["covars"][s,m,2],
                 weight=snap["weights"][s,m],stay=snap["transmat"][s,s],
                 advance=snap["transmat"][s,s+1] if s+1<len(snap["transmat"]) else 0)
            for i,snap in enumerate(history) for s,group in enumerate(snap["means"])
            for m,mean in enumerate(group)])
        levels=sorted(set((0,1,len(history)//2,len(history)-1)))
        fig,axes=plt.subplots(2,len(levels),figsize=(3.8*len(levels),7),layout="constrained")
        axes=np.array(axes).reshape(2,len(levels))
        means=np.vstack([snap["means"].reshape(-1,39) for snap in history])[:,1:3]
        span=np.maximum(np.ptp(means,axis=0),2)*.35
        for axis,i in zip(axes[0],levels):
            snap=history[i]
            for s,(group,variances) in enumerate(zip(snap["means"],snap["covars"])):
                for m,(mean,var) in enumerate(zip(group,variances)):
                    axis.add_patch(Ellipse(mean[1:3],*(2*np.sqrt(var[1:3])),alpha=.30,
                                           color=f"C{s}"))
                    axis.scatter(mean[1],mean[2],s=12,color=f"C{s}")
                    axis.annotate(f"{s+1}.{m+1}",mean[1:3],fontsize=6)
            axis.set(xlabel="c1",ylabel="c2",title=f"Gaussian · iteration {i}",
                     xlim=(means[:,0].min()-span[0],means[:,0].max()+span[0]),
                     ylim=(means[:,1].min()-span[1],means[:,1].max()+span[1]))
        tracks = (
            ("Mean c1 · state 1", [snap["means"][0,:,1] for snap in history]),
            ("Variance c1 · state 1", [snap["covars"][0,:,1] for snap in history]),
            ("Mixture weights · state 1", [snap["weights"][0] for snap in history]),
            ("P tự lặp · từng state", [np.diag(snap["transmat"]) for snap in history]),
        )
        for axis,(title,values) in zip(axes[1],tracks):
            axis.plot(values)
            axis.set(title=title,xlabel="Iteration")
        fig.suptitle(f"{c} · {words[c]} · dữ liệu Train")
        save(fig,out/f"03_hmm/gaussians_{c}")

        r,x=next((r,x) for r,x in zip(records,features) if r.code==c)
        s=segment(read_wav(r.path,cfg["sample_rate"]),cfg)
        _,path=models[c].decode(x,algorithm="viterbi")
        centers=(s.starts+cfg["frame_size"]/2)/16
        a,b=s.bounds
        fig,ax=plt.subplots(3,1,figsize=(10,6.5),sharex=True,layout="constrained")
        ax[0].plot(np.arange(a,b)/16,s.x[a:b],lw=.6)
        ax[0].set(ylabel="Biên độ",title=f"Viterbi · {r.file} · {words[c]}")
        ax[1].imshow(x.T,origin="lower",aspect="auto",cmap="RdBu_r",
                     extent=(centers[0]-5,centers[-1]+5,-.5,38.5))
        ax[1].set(ylabel="Hệ số")
        ax[2].step(centers,path+1,where="mid")
        ax[2].set(ylabel="State",xlabel="Thời gian gốc (ms)")
        for edge in (centers[np.where(np.diff(path)!=0)[0]]+5):
            for axis in ax:
                axis.axvline(edge,color="#be5353",ls="--",alpha=.8)
        save(fig,out/f"05_decoding/viterbi_{c}")

    i=max(range(len(mock_rows)),key=lambda j: not mock_rows[j]["correct"])
    row=mock_rows[i]
    fig,axis=plt.subplots(figsize=(12,4),layout="constrained")
    color=["#bd5947" if c==row["predicted_code"] else "#227d6e" if c==row["true_code"]
           else "#93aebd" for c in codes]
    axis.bar(codes,mock_score[i]-max(mock_score[i]),color=color)
    axis.tick_params(axis="x",rotation=90,labelsize=6)
    axis.set(ylabel="Log-likelihood − điểm cao nhất",xlabel="52 mô hình",
             title=f'Mock fold 1 · {row["file"]} · {row["true_word"]} → {row["predicted_word"]}')
    save(fig,out/"05_decoding/forward")
    matched=next(r for r in records if r.file==row["file"])
    ref=next(r for r in records if r.speaker==matched.speaker and r.code==row["predicted_code"])
    fig,axs=plt.subplots(2,2,figsize=(11,7),layout="constrained")
    for j,rec in enumerate((matched,ref)):
        segment_=segment(read_wav(rec.path,cfg["sample_rate"]),cfg)
        a,b=segment_.bounds
        x=next(x for r,x in zip(records,features) if r.file==rec.file)
        axs[0,j].plot(np.arange(b-a)/16,segment_.x[a:b],lw=.6)
        axs[0,j].set(title=f"{rec.file} · {words[rec.code]}",ylabel="Biên độ",
                     xlabel="ms từ mốc bắt đầu vùng giữ")
        im=axs[1,j].imshow(x.T,origin="lower",aspect="auto",cmap="RdBu_r",
                           extent=(7.5,(len(x)-1)*10+17.5,-.5,38.5),vmin=-250,vmax=100)
        axs[1,j].set(xlabel="ms · chỉ số tâm tương đối",ylabel="Hệ số MFCC")
    fig.colorbar(im,ax=axs[1,:],label="Giá trị đặc trưng")
    save(fig,out/"07_validation/mock_error_detail")
    confusion_plot(out/"07_validation/confusion",
                   [[sum(r["true_code"]==a and r["predicted_code"]==b for r in oof)
                     for b in codes] for a in codes],codes,"Validation OOF")
    fig,ax=plt.subplots(figsize=(11,2.7),layout="constrained")
    ax.axis("off")
    ax.text(.5,.72,"WAV → Phân đoạn cả từ → Chuỗi MFCC 39 chiều → 52 điểm Forward",
            ha="center",fontsize=14,color="#18324a")
    ax.text(.5,.43,"Điểm cao nhất → Nhãn dự đoán → Accuracy và confusion matrix khi có nhãn",
            ha="center",fontsize=12)
    ax.text(.5,.16,"Test chính thức do giảng viên cung cấp tại buổi thi",
            ha="center",fontsize=11)
    save(fig,out/"08_test/flow")
