"""Replay saved D on Train and render its state emissions without changing baseline."""
import sys
from itertools import combinations
from pathlib import Path
import json
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from hmmlearn.hmm import GMMHMM
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import evaluation as ev, preprocessing as pre, hmm_model as hm
from src.feature_extraction import mfcc
from src.visualization import load_hmms

LABELS = "aeiou"
STATES = ["#1765a0", "#d16a24", "#238a68", "#823ba1", "#b54154"]
VOWELS = ["#1765a0", "#d16a24", "#238a68", "#823ba1", "#b54154"]
FIELDS = ("means", "covars", "transmat", "weights")
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.grid": True, "grid.alpha": .2})


class TraceHMM(GMMHMM):
    def capture(self):
        self.snapshots.append({k: getattr(self,k+"_").copy() for k in FIELDS})

    def _init(self, X, lengths=None):
        super()._init(X,lengths)
        self.snapshots=[]
        self.capture()
        traces.append(self)

    def _do_mstep(self, stats):
        super()._do_mstep(stats)
        self.capture()


traces = []


def save(fig, folder, name):
    for ext in ("svg","png"):
        fig.savefig(folder / f"{name}.{ext}",dpi=175,facecolor="white")
    plt.close(fig)


def pooled_limits(data):
    bounds = [(x[:,1:3].min(axis=0),x[:,1:3].max(axis=0)) for x in data]
    return np.min([p[0] for p in bounds],axis=0),np.max([p[1] for p in bounds],axis=0)


def bounds(ax, low, high):
    margin=(high-low)*.035
    ax.set(xlim=(low[0]-margin[0],high[0]+margin[0]),ylim=(low[1]-margin[1],high[1]+margin[1]),
           xlabel="MFCC c1",ylabel="MFCC c2")


def ellipse(ax, param):
    for k, (means, variances) in enumerate(zip(param["means"], param["covars"])):
        for j, (center, variance) in enumerate(zip(means, variances)):
            width,height=4*np.sqrt(variance[1:3])
            ax.add_patch(Ellipse(center[1:3],width,height,fill=False,edgecolor=STATES[k],lw=1.65))
            ax.scatter(*center[1:3],marker="+",color=STATES[k],s=72,zorder=4)


def key(colors, labels):
    return [Line2D([],[],color=c,marker="o",ls="",label=t) for c,t in zip(colors,labels)]


def replay(samples, cfg, spec, folder, artifact_root=ROOT):
    colors = STATES[:spec[1]]
    traces.clear()
    with patch.object(hm,"GMMHMM",TraceHMM):
        models, history, status = hm.fit_models(samples,range(len(samples.records)),spec,cfg)
    ref=np.load(artifact_root/"models/D.npz")
    saved=json.loads((artifact_root/"results/final_em.json").read_text())["D"]
    rows, updates, summaries=[],[],{}
    for i,(label,hmm) in enumerate(zip(LABELS,traces)):
        snapshots=hmm.snapshots
        assert len(snapshots)==len(history[label])+1
        diff={k:float(np.max(abs(getattr(models[label],k+"_")-ref[f"{label}_{k}"])))
              for k in (*FIELDS,"startprob")}
        em_diff=float(np.max(abs(np.array(history[label])-saved[label])))
        n_frames=sum(len(x) for r,x in zip(samples.records,samples.mfcc) if r.label==label)
        sequences=[x for r,x in zip(samples.records,samples.mfcc) if r.label==label]
        x=np.concatenate(sequences)
        post=float(hmm.score(x,[len(s) for s in sequences]))
        assert all(np.isfinite(p["covars"]).all() and (p["covars"]>0).all() for p in snapshots)
        assert all(np.allclose(p["weights"].sum(axis=1),1) for p in snapshots)
        for j,p in enumerate(snapshots):
            likelihood=history[label][j] if j<len(history[label]) else post
            previous=history[label][j-1] if j else likelihood
            rows.append(dict(label=label,iteration=j,log_likelihood=float(likelihood),
                             frames=n_frames,per_frame=float(likelihood/n_frames),
                             improvement=float(likelihood-previous),
                             **{k:p[k].tolist() for k in FIELDS},stop_status=status[label][0] if j==len(snapshots)-1 else None))
            if j:
                updates.append(dict(label=label,iteration=j,log_likelihood=float(likelihood),
                                    **{k+"_rms":float(np.sqrt(np.mean((p[k]-snapshots[j-1][k])**2))) for k in FIELDS}))
        summaries[label]=dict(status=status[label][0],iterations=len(history[label]),
                              last_monitored_delta=history[label][-1]-history[label][-2],
                              final_scored_likelihood=post,parameter_max_abs_diff=diff,history_max_abs_diff=em_diff)
        if label in "aiu":
            chosen=np.linspace(0,len(snapshots)-1,5).round().astype(int)
            lo,hi=pooled_limits([x]+[p["means"].reshape(-1,spec[0]) for p in snapshots])
            for p in snapshots:
                center=p["means"].reshape(-1,spec[0])[:,1:3]; span=2*np.sqrt(p["covars"].reshape(-1,spec[0])[:,1:3])
                lo=np.minimum(lo,(center-span).min(axis=0));hi=np.maximum(hi,(center+span).max(axis=0))
            fig,axes=plt.subplots(1,5,figsize=(15.3,4.4),layout="constrained")
            for ax,j in zip(axes,chosen):
                ax.scatter(x[:,1],x[:,2],s=6,c="#6e7f91",alpha=.22)
                ellipse(ax,snapshots[j]);bounds(ax,lo,hi)
                ax.set_title("Khởi tạo" if j==0 else f"Sau {j} cập nhật")
            fig.suptitle(f"/{label}/ · Gaussian các state qua EM · ellipse 2σ")
            fig.legend(handles=key(colors,[f"S{k}" for k in range(1,len(colors)+1)]),loc="outside lower center",ncol=4)
            save(fig,folder,f"01_em_snapshots_{label}")
    ev.dump(folder/"em_history.json",rows)
    ev.dump(folder/"replay_verification.json",summaries)
    ev.tabulate(folder/"parameter_changes.csv",updates)
    fig,axes=plt.subplots(1,5,figsize=(15,4.35),layout="constrained")
    for ax,label,hmm in zip(axes,LABELS,traces):
        means=np.asarray([p["means"][:,0,1:3] for p in hmm.snapshots])
        for k,c in enumerate(colors):
            path=means[:,k]
            ax.plot(*path.T,"o-",ms=3,color=c)
            ax.scatter(*path[0],facecolors="white",edgecolors=c,s=56)
            ax.scatter(*path[-1],marker="X",color=c,s=60)
        ax.set(title=f"/{label}/",xlabel="c1",ylabel="c2")
    fig.suptitle("Quỹ đạo tâm theo cập nhật EM · ○ khởi tạo, × cuối")
    fig.legend(handles=key(colors,[f"S{k}" for k in range(1,len(colors)+1)]),loc="outside lower center",ncol=4)
    save(fig,folder,"02_mean_trajectories")

    fig,axes=plt.subplots(5,2,figsize=(11.5,14),layout="constrained")
    for (a,b),label in zip(axes,LABELS):
        r=[v for v in rows if v["label"]==label]; u=[v for v in updates if v["label"]==label]
        a.plot([v["iteration"] for v in r],[v["log_likelihood"] for v in r],"o-",ms=3,color="#1765a0")
        a.set(title=f"/{label}/ · {summaries[label]['status']}",ylabel="Log-likelihood",xlabel="Số cập nhật đã áp dụng")
        a.ticklabel_format(axis="y",style="plain",useOffset=False)
        for idx,k in enumerate(FIELDS):
            b.plot([v["iteration"] for v in u],[v[k+"_rms"] for v in u],label=k,color=VOWELS[idx])
        b.set(yscale="symlog",ylabel="RMS thay đổi",xlabel="Cập nhật",title=f"/{label}/ · dịch chuyển tham số")
    axes[0,1].legend(fontsize=8,ncol=4)
    save(fig,folder,"03_log_likelihood_and_stability")

    fig,axes=plt.subplots(2,2,figsize=(11,7),layout="constrained")
    for ax,k in zip(axes.flat,FIELDS):
        for l,c in zip(LABELS,VOWELS):
            u=[v for v in updates if v["label"]==l]
            ax.plot([v["iteration"] for v in u],[v[k+"_rms"] for v in u],".-",label=f"/{l}/",color=c)
        ax.set(title=k,xlabel="Cập nhật",ylabel="RMS thay đổi",yscale="symlog")
    axes[0,0].legend(ncol=5)
    save(fig,folder,"04_parameter_changes")


def distributions(samples,folder,artifact_root=ROOT):
    models=load_hmms(artifact_root/"models/D.npz")
    colors=STATES[:next(iter(models.values())).n_components]
    data={l:[] for l in LABELS}
    rows=[]
    for r,x in zip(samples.records,samples.mfcc):
        y=models[r.label].decode(x[:,:models[r.label].n_features],algorithm="viterbi")[1]
        data[r.label].append((x,y))
        rows.extend(dict(vowel=r.label,c1=float(v[1]),c2=float(v[2]),state=int(k+1))
                    for v,k in zip(x,y))
    ev.tabulate(folder/"train_frames.csv",rows)
    grouped={l:(np.concatenate([x for x,y in pairs]),np.concatenate([y for x,y in pairs]))
             for l,pairs in data.items()}
    all_points=np.concatenate([x[:,1:3] for x,_ in grouped.values()])
    edges=[np.linspace(a.min(),a.max(),21) for a in all_points.T]
    hist={label:np.histogram2d(*x[:,1:3].T,bins=edges)[0]/len(x)
          for label,(x,_) in grouped.items()}
    ev.tabulate(folder/"overlap.csv",[
        dict(vowel_a=a,vowel_b=b,bins_per_axis=20,
             overlapping_histogram_mass=float(np.minimum(hist[a],hist[b]).sum()))
        for a,b in combinations(LABELS,2)])
    points=[x for x,y in grouped.values()]
    for model in models.values():
        points.extend(((model.means_+2*np.sqrt(model.covars_)).reshape(-1,model.n_features),
                       (model.means_-2*np.sqrt(model.covars_)).reshape(-1,model.n_features)))
    lo,hi=pooled_limits(points)
    fig,ax=plt.subplots(figsize=(9,6),layout="constrained")
    for l,c in zip(LABELS,VOWELS):
        x,_=grouped[l];ax.scatter(x[:,1],x[:,2],c=c,s=10,alpha=.37,label=f"/{l}/")
    bounds(ax,lo,hi);ax.set_title(f"Toàn bộ {len(rows):,} frame Train · hai chiều MFCC gốc")
    ax.legend(ncol=5)
    save(fig,folder,"01_mfcc_c1_c2")
    fig,axes=plt.subplots(2,3,figsize=(13,8.6),layout="constrained")
    for l,ax in zip(LABELS,axes.flat):
        x,y=grouped[l]
        params={k:getattr(models[l],k+"_") for k in ("means","covars")}
        def panel(ax):
            for k,c in enumerate(colors):
                q=x[y==k];ax.scatter(q[:,1],q[:,2],c=c,s=7,alpha=.25)
            ellipse(ax,params);bounds(ax,lo,hi);ax.set_title(f"/{l}/ · {len(x)} frame")
        panel(ax)
        f,b=plt.subplots(figsize=(8,5.65),layout="constrained");panel(b)
        f.legend(handles=key(colors,[f"S{k}" for k in range(1,len(colors)+1)]),loc="outside lower center",ncol=4)
        save(f,folder,f"02_viterbi_states_{l}")
    axes.flat[-1].axis("off")
    fig.legend(handles=key(colors,[f"S{k}" for k in range(1,len(colors)+1)]),loc="outside lower center",ncol=4)
    fig.suptitle("Mô hình D · gán Viterbi từng WAV, ellipse 2σ · chung trục")
    save(fig,folder,"03_all_vowels_same_axes")


def main():
    import argparse
    p=argparse.ArgumentParser()
    data=next((q for q in (ROOT.parent/"Dataset_vowels",ROOT.parent.parent/"Dataset_vowels") if q.is_dir()),None)
    p.add_argument("--profile",choices=("10ms","25ms"),default="10ms")
    p.add_argument("--data",type=Path,default=data,required=data is None)
    args=p.parse_args()
    from run import profile
    cfg,artifact_root=profile(args.profile)
    if args.profile=="10ms":
        artifact_root=ROOT
    lock=json.loads((artifact_root/"results/locked.json").read_text())
    assert cfg==lock["config"]
    records=pre.load_split(args.data,"Train")
    seq=[mfcc(pre.segment(r.signal,frame_spec=pre.framing(cfg)),cfg,dimensions=lock["spec"][0])
         for r in records]
    samples=SimpleNamespace(records=records,mfcc=seq)
    assert ev.signature(samples)==lock["train_sha256"]
    assert (len({r.speaker for r in records}),len(records))==(28,140)
    for section,work in (("09_gmm_convergence",lambda o: replay(samples,cfg,lock["spec"],o,artifact_root)),
                         ("10_vowel_distributions",lambda o: distributions(samples,o,artifact_root))):
        folder=artifact_root/"outputs"/section;folder.mkdir(exist_ok=True,parents=True)
        ev.dump(folder/"protocol.json",dict(config=cfg,model=lock["spec"],data="Train only",
                                           train_sha256=lock["train_sha256"],axes=["c1","c2"]))
        work(folder)


if __name__=="__main__":
    main()
