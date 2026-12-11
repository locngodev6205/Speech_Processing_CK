"""Diagnose how removing Gaussian dimensions changes fold-2 model score gaps."""
from pathlib import Path
import logging
import sys

import numpy as np

from extend_hmm import SPEAKER,context,fit_parallel,read_csv
from src import evaluation as ev,recognition
from src.hmm_model import arrays,restore
from src.visualization import plt,save


def main():
    logging.getLogger("hmmlearn.base").setLevel(logging.ERROR)
    _,words,records,features,folds=context(Path(sys.argv[1]))
    rows=[]
    for speaker in sorted({r.speaker for r in records}):
        x=np.concatenate([x for r,x in zip(records,features) if r.speaker==speaker])
        rows += [dict(speaker=speaker,dimension=j,block=("static","delta","delta2")[j//13],
                      mean=float(mean),variance=float(var),frames=len(x))
                 for j,(mean,var) in enumerate(zip(x.mean(0),x.var(0)))]
    ev.csv_out(SPEAKER/"feature_moments_by_speaker.csv",rows)
    train,validation=folds[1]
    indices=[i for i in validation if records[i].speaker=="I"]
    models,_,_=fit_parallel(train,7,2,45,int(sys.argv[2]))
    prior=read_csv(SPEAKER/"predictions_and_scores.csv")
    byfile={r["file"]:r for r in prior}
    vocabulary=list(words)
    full=recognition.scores([features[i] for i in indices],models)
    np.testing.assert_allclose(full,[[float(byfile[records[i].file][c]) for c in vocabulary] for i in indices])
    rows=[]
    for block,a in zip(("static","delta","delta2"),(0,13,26)):
        keep=np.r_[0:a,a+13:39]
        projected={}
        for code,model in models.items():
            params=arrays(model)
            params.update({k:params[k][:,:,keep] for k in ("means","covars")})
            projected[code]=restore(params)
        score=recognition.scores([features[i][:,keep] for i in indices],projected)
        for i,v,base in zip(indices,score,full):
            r=records[i]
            t=vocabulary.index(r.code)
            p=int(np.argmax(base))
            rows.append(dict(file=r.file,block_omitted=block,frames=len(features[i]),
                             truth=r.code,full_winner=vocabulary[p],
                             full_truth_minus_winner=(base[t]-base[p])/len(features[i]),
                             projected_truth_minus_winner=(v[t]-v[p])/len(features[i]),
                             projected_truth_rank=int(np.where(np.argsort(-v,kind="stable")==t)[0][0])+1))
    ev.csv_out(SPEAKER/"block_sensitivity.csv",rows)
    fig,axes=plt.subplots(1,3,figsize=(12,4),layout="constrained",sharex=True,sharey=True)
    for ax,block in zip(axes,("static","delta","delta2")):
        points=[r for r in rows if r["block_omitted"]==block and r["truth"]!=r["full_winner"]]
        x=[r["full_truth_minus_winner"] for r in points]
        y=[r["projected_truth_minus_winner"] for r in points]
        a,b=min(x+y),max(x+y)
        ax.plot([a,b],[a,b],color="#777",ls="--")
        ax.scatter(x,y,s=14,alpha=.6,color="#2c7785")
        ax.axhline(0,color="#aa5248",lw=.7)
        ax.set(title=f"Bỏ block {block}",xlabel="Biên thật − nhãn top-1 gốc / frame",ylabel="Biên sau khi bỏ block / frame")
    save(fig,SPEAKER/"figures/block_sensitivity")


if __name__=="__main__":
    main()
