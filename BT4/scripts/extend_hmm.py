"""Reuse verified BT4 features and folds for extended state and EM experiments."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
import logging
from multiprocessing import get_context
from pathlib import Path
import sys
from time import perf_counter, time

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src import dataset, evaluation as ev, recognition, training
from src.hmm_model import arrays, complexity, fit_one, restore

EXP=ROOT/"experiments"
STATE=EXP/"extended_states"
EM=EXP/"em_iteration_study"
SPEAKER=EXP/"speaker_I_analysis"
SELECTION=EXP/"selection"


def read_json(path):
    return json.loads(path.read_text())


def read_csv(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def context(data):
    saved=ROOT/"results"
    lock=read_json(ROOT/"models/final/locked.json")
    cfg=read_json(saved/"protocol.json")["config"]
    words=dataset.vocabulary(data/"TextLabels.docx")
    records=list(dataset.discover(data/"train",words))
    manifest,issues=dataset.audit(records)
    signature=hashlib.sha256(json.dumps([manifest,words],ensure_ascii=False,sort_keys=True).encode()).hexdigest()
    assert not issues and signature==lock["train_sha256"] and len(records)==1040
    pipeline=recognition.pipeline_hash()
    assert pipeline==lock["pipeline_sha256"]
    key=hashlib.sha256(json.dumps([signature,cfg,pipeline],sort_keys=True).encode()).hexdigest()
    cache=ROOT/".cache"/f"{key}.npz"
    with np.load(cache,allow_pickle=False) as z:
        features=np.split(z["mfcc"],z["splits"])
    frame_rows=read_csv(saved/"frame_statistics.csv")
    assert [(r.file,len(x)) for r,x in zip(records,features)]==[(r["file"],int(r["frames"])) for r in frame_rows]
    assert all(x.shape[1]==39 and np.isfinite(x).all() for x in features)
    mapping={r["speaker"]:int(r["fold"]) for r in read_csv(saved/"speaker_folds.csv")}
    folds=[(np.array([i for i,r in enumerate(records) if mapping[r.speaker]!=f]),
            np.array([i for i,r in enumerate(records) if mapping[r.speaker]==f])) for f in range(1,6)]
    ev.dump(EXP/"provenance.json",dict(train_sha256=signature,pipeline_sha256=pipeline,
        cache_sha256=sha(cache),cache_name=cache.name,total_frames=sum(map(len,features)),
        fold_sha256=sha(saved/"speaker_folds.csv"),
        baseline_fold_sha256={p.name:sha(p) for p in sorted((saved/"cv_folds").glob("*.json")) if p.name.split("_")[0] in {"S3","S4","S5","S6","S7"}}))
    training.CORPUS=cfg,words,records,features,folds,ROOT
    return cfg,words,records,features,folds


def run_fold(job):
    states,mixes,fold,limit=job
    cfg,*rest=training.CORPUS
    training.CORPUS=(dict(cfg,max_iter=limit),*rest)
    try:
        out=training.grid_fold((states,mixes,fold))
    finally:
        training.CORPUS=(cfg,*rest)
    return dict(out,max_iter=limit)


def pool_results(jobs, target, workers):
    results={}
    pending={}
    for s,m,f,n in jobs:
        p=target/f"S{s}_G{m}_F{f+1}_I{n}.json"
        if p.exists():
            results[s,m,f,n]=read_json(p)
        else:
            pending[s,m,f,n]=p
    with ProcessPoolExecutor(max_workers=workers,mp_context=get_context("fork")) as pool:
        futures={pool.submit(run_fold,j):j for j in pending}
        from concurrent.futures import as_completed
        for future in as_completed(futures):
            j=futures[future]
            row=future.result()
            ev.dump(pending[j],row)
            results[j]=row
            print(j,row.get("correct"),row.get("error",""),flush=True)
    return list(results.values())


def aggregate(runs,out,words):
    groups={}
    for r in runs:
        groups.setdefault((r["states"],r["mixtures"],r["max_iter"]),[]).append(r)
    rows=[]
    for (s,m,n),rs in sorted(groups.items()):
        good=sorted((r for r in rs if "error" not in r),key=lambda r:r["fold"])
        predictions=[p for r in good for p in r["predictions"]]
        diagnostics=[d for r in good for d in r["diagnostics"].values()]
        speaker={k:[p["correct"] for p in predictions if p["speaker"]==k]
                 for k in sorted({p["speaker"] for p in predictions})}
        accuracy=[np.mean(x) for x in speaker.values()]
        statuses=Counter(d["status"] for d in diagnostics)
        counts=Counter((p["true_code"],p["predicted_code"]) for p in predictions)
        it=[d["iterations"] for d in diagnostics]
        row=dict(states=s,mixtures=m,max_iter=n,folds=len(good),correct=sum(p["correct"] for p in predictions),
            total=len(predictions),accuracy=float(np.mean([p["correct"] for p in predictions])) if good else None,
            fold_sd=float(np.std([r["correct"]/r["total"] for r in good])) if good else None,
            parameters=52*complexity(39,s,m),fit_s=sum(r["fit_s"] for r in good),
            infer_s=sum(r["infer_s"] for r in good),converged=statuses["converged"],
            max_iter_reached=statuses["max_iter"],decrease=statuses["decrease"],
            numeric_warning=statuses["numeric_warning"],nonconverged=len(diagnostics)-statuses["converged"],
            mean_iter=float(np.mean(it)) if it else None,max_actual=max(it,default=0),
            speaker_I=float(np.mean(speaker["I"])) if "I" in speaker else None,
            speaker_min=float(min(accuracy)) if good else None,
            speaker_median=float(np.median(accuracy)) if good else None,
            speaker_sd=float(np.std(accuracy)) if good else None,
            speakers_ge80=int(sum(x>=.8 for x in accuracy)),speakers_100=int(sum(x==1 for x in accuracy)))
        rows.append(row)
        if good:
            prefix=f"S{s}_G{m}_I{n}"
            ev.csv_out(out/"by_speaker"/f"{prefix}.csv",[
                dict(speaker=k,correct=sum(v),total=len(v),accuracy=float(np.mean(v))) for k,v in speaker.items()])
            ev.csv_out(out/"by_word"/f"{prefix}.csv",[
                dict(code=k,word=words[k],correct=counts[k,k],total=sum(counts[k,j] for j in words)) for k in words])
            ev.csv_out(out/"confusion"/f"{prefix}.csv",[
                dict(true=k,**{j:counts[k,j] for j in words}) for k in words])
    rows.sort(key=lambda r:(-r["folds"],-(r["accuracy"] or 0),r["parameters"],r["nonconverged"],
                            r["fold_sd"] or 0,r["fit_s"],r["states"],r["mixtures"],r["max_iter"]))
    ev.csv_out(out/"ranking.csv",rows)
    return rows


def fit_word(job):
    code,indices,s,m,opt,capture=job
    cfg,words,records,features,*_=training.CORPUS
    k=list(words).index(code)
    x=[features[i] for i in indices if records[i].code==code]
    model,h,status,w=fit_one(x,39,s,m,dict(cfg,max_iter=opt),cfg["seed"]+k,capture)
    return code,arrays(model),dict(history=h,status=status,warning=w,iterations=len(h),
             observations=sum(map(len,x))),model.monitor_.snapshots if capture else []


def fit_parallel(indices,s,m,n,workers,capture=False, pool=None):
    words=training.CORPUS[1]
    jobs=[(c,indices,s,m,n,capture) for c in words]
    models,diagnostics,snapshots={},{},{}
    def collect(items):
        for c,p,d,h in items:
            models[c],diagnostics[c],snapshots[c]=restore(p),d,h
    if pool is None:
        with ProcessPoolExecutor(max_workers=workers,mp_context=get_context("fork")) as p:
            collect(p.map(fit_word,jobs))
    else:
        collect(pool.map(fit_word,jobs))
    return models,diagnostics,snapshots


def baseline_runs(folds,records):
    files=[p for p in sorted((ROOT/"results/cv_folds").glob("*.json"))
           if p.name.split("_")[0] in {"S3","S4","S5","S6","S7"}]
    runs=[]
    for f in files:
        r=read_json(f)
        assert [p["file"] for p in r["predictions"]]==[records[i].file for i in folds[r["fold"]-1][1]]
        runs.append(dict(r,max_iter=45))
    assert len(runs)==75
    return runs


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("--workers",type=int,default=10)
    args=parser.parse_args()
    logging.getLogger("hmmlearn.base").setLevel(logging.ERROR)
    cfg,words,records,features,folds=context(args.data)
    baseline=baseline_runs(folds,records)
    audit=[]
    for s in (8,9,10):
        for m in (1,2,3):
            for f,(idx,_) in enumerate(folds,1):
                for c in words:
                    lengths=[len(features[i]) for i in idx if records[i].code==c]
                    supports=[sum(t//s+(state<t%s) for t in lengths) for state in range(s)]
                    audit.append(dict(states=s,mixtures=m,fold=f,word=c,observations=sum(lengths),
                        min_state_frames=min(supports),min_mixture_frames=min(supports)//m))
    ev.csv_out(STATE/"initialization_audit.csv",audit)
    extra=pool_results([(s,m,f,45) for s in (8,9,10) for m in (1,2,3) for f in range(5)],STATE/"folds",args.workers)
    grid=aggregate(baseline+extra,STATE,words)
    best=grid[0]
    assert best["folds"]==5
    specs=sorted({(7,2),(best["states"],best["mixtures"])})
    more=pool_results([(s,m,f,100) for s,m in specs for f in range(5)],EM/"folds",args.workers)
    compare=[r for r in baseline+extra if (r["states"],r["mixtures"]) in specs]+more
    aggregate(compare,EM,words)
    changed=[]
    for s,m in specs:
        for f in range(1,6):
            pair=sorted([r for r in compare if (r["states"],r["mixtures"],r["fold"])==(s,m,f) and "error" not in r],key=lambda z:z["max_iter"])
            if len(pair)!=2:
                continue
            for a,b in zip(*(r["predictions"] for r in pair)):
                if a["predicted_code"]!=b["predicted_code"]:
                    changed.append(dict(states=s,mixtures=m,fold=f,file=a["file"],truth=a["true_word"],
                        before=a["predicted_word"],after=b["predicted_word"],correct_45=a["correct"],correct_100=b["correct"]))
    ev.csv_out(EM/"changed_predictions.csv",changed,["states","mixtures","fold","file","truth","before","after","correct_45","correct_100"])
    ranked=aggregate(baseline+extra+more,SELECTION,words)
    winner=ranked[0]
    ev.dump(SELECTION/"winner.json",winner)
    print("WINNER",winner,flush=True)
    from finish_extension import finish
    finish(args.data,args.workers,specs,winner,baseline+extra+more,ranked)


if __name__=="__main__":
    main()
