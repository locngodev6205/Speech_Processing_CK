"""Refit, compare EM trajectories and promote the selected BT4 bundle."""
from collections import Counter
from importlib.metadata import version
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from extend_hmm import ROOT,EXP,STATE,EM,SPEAKER,SELECTION,context,fit_parallel,read_json
from src import evaluation as ev, recognition, training
from src.visualization import train_figures


def full(s,m,n,workers):
    cfg,words,records,features,_,_=training.CORPUS
    target=EM/"full_train"/f"S{s}_G{m}_I{n}"
    if (target/"summary.json").exists():
        return target
    t=perf_counter()
    models,em,snaps=fit_parallel(np.arange(len(records)),s,m,n,workers,True)
    fit_s=perf_counter()-t
    prior=read_json(ROOT/"models/final/locked.json")
    lock=dict(prior,states=s,mixtures=m,config=dict(cfg,max_iter=n),kind="final")
    path=recognition.save(target,models,lock)
    _,loaded=recognition.load(path)
    before=recognition.scores(features[:12],models)
    np.testing.assert_allclose(before,recognition.scores(features[:12],loaded))
    np.testing.assert_allclose(before,[[k.score(x) for k in models.values()] for x in features[:12]],atol=1e-7)
    ev.dump(target/"em.json",em)
    for code,history in snaps.items():
        if len(history)>=46 or code in {"VC002","VC007","VC008","VC052"}:
            target.joinpath("snapshots").mkdir(exist_ok=True)
            np.savez_compressed(target/"snapshots"/f"{code}.npz",**{
                key:np.stack([d[key] for d in history]) for key in history[0]})
    ev.dump(target/"summary.json",dict(fit_s=fit_s,count=len(models),statuses=dict(Counter(d["status"] for d in em.values()))))
    print("Full Train done",s,m,n,fit_s,flush=True)
    return target


def parameter_changes(specs):
    words=training.CORPUS[1]
    rows=[]
    for s,m in specs:
        path=EM/"full_train"
        a=path/f"S{s}_G{m}_I45"
        b=path/f"S{s}_G{m}_I100"
        before,after=(read_json(p/"em.json") for p in (a,b))
        for code,d in before.items():
            e=after[code]
            np.testing.assert_allclose(d["history"],e["history"][:len(d["history"])],atol=1e-7)
            if d["status"]!="max_iter":
                continue
            with np.load(a/"snapshots"/f"{code}.npz") as prior, np.load(b/"snapshots"/f"{code}.npz") as final:
                changes={k+"_rms":float(np.sqrt(np.mean((prior[k][-1]-final[k][-1])**2)))
                         for k in ("means","covars","weights","transmat")}
            rows.append(dict(states=s,mixtures=m,code=code,word=words[code],iter45=d["history"][-1],
                final=e["history"][-1],gain=e["history"][-1]-d["history"][-1],
                gain_per_frame=(e["history"][-1]-d["history"][-1])/e["observations"],
                iterations=e["iterations"],status=e["status"],**changes))
    ev.csv_out(EM/"parameter_changes_after_45.csv",rows)
    return rows


def archive():
    dest=EXP/"baseline_S7_G2_I45"
    if (dest/"READY").is_file():
        return
    dest.mkdir(parents=True,exist_ok=True)
    for p in ("config.json","models/final","models/mock","results/mock","results/mock_cli",
              "results/final_em.json","results/locked.json","results/run_summary.json"):
        src=ROOT/p
        dst=dest/p
        dst.parent.mkdir(parents=True,exist_ok=True)
        if src.is_dir():
            shutil.copytree(src,dst,dirs_exist_ok=True)
        else:
            shutil.copy2(src,dst)
    for p in (ROOT/"results").glob("validation_*"):
        shutil.copy2(p,dest/"results"/p.name)
    (dest/"READY").write_text("S7_G2 · max_iter 45 · 864/1040\n")


def finish(data,workers,specs,winner,runs,ranked):
    cfg,words,records,features,folds,_=training.CORPUS
    for s,m in specs:
        for n in (45,100):
            full(s,m,n,workers)
    parameter_changes(specs)
    archive()
    s,m,n=(winner[k] for k in ("states","mixtures","max_iter"))
    target=full(s,m,n,workers)
    old=EXP/"baseline_S7_G2_I45"
    old_lock=read_json(old/"models/final/locked.json")
    new_cfg=dict(cfg,max_iter=n,states=list(range(3,11)))
    lock=dict(old_lock,states=s,mixtures=m,config=new_cfg,cv=winner,
              versions={p:version(p) for p in old_lock["versions"]},
              selection=["all_5_folds","accuracy_desc","parameters_asc","nonconverged_asc",
                         "fold_sd_asc","fit_time_asc"])
    _,models=recognition.load(target/"words.npz")
    selected=[r for r in runs if (r["states"],r["mixtures"],r["max_iter"])==(s,m,n)]
    oof=[p for r in sorted(selected,key=lambda r:r["fold"]) for p in r["predictions"]]
    ev.report(SELECTION,"validation",oof,words)
    changed=(s,m,n)!=(7,2,45)
    valid=folds[0][1]
    if changed:
        mock_models,_,_=fit_parallel(folds[0][0],s,m,n,workers)
        mock_lock=dict(lock,kind="mock_validation_fold_1",
                       speakers=sorted({records[i].speaker for i in folds[0][0]}))
        mock=recognition.save(SELECTION/"mock_model",mock_models,mock_lock)
    else:
        mock=ROOT/"models/mock/words.npz"
        _,mock_models=recognition.load(mock)
        models=recognition.load(ROOT/"models/final/words.npz")[1]
    mock_score=recognition.scores([features[i] for i in valid],mock_models)
    mock_rows=list(ev.prediction_rows([records[i] for i in valid],words,mock_score))
    assert [r["predicted_code"] for r in mock_rows]==[r["predicted_code"] for r in next(r for r in selected if r["fold"]==1)["predictions"]]
    with TemporaryDirectory(prefix="bt4-extended-mock-") as tmp:
        for j in valid:
            path=Path(tmp)/records[j].file
            path.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(records[j].path,path)
        subprocess.run([sys.executable,str(ROOT/"run.py"),"--phase","test","--model",str(mock),
            "--data",tmp,"--out",str(SELECTION/"mock_cli")],check=True)
    em=read_json(target/"em.json") if changed else read_json(old/"results/final_em.json")
    if changed:
        # Keep the historical outputs in place. Regenerate final-model illustrations separately.
        figures=SELECTION/"current"
        figures.mkdir(exist_ok=True)
        for file in ("frame_statistics.csv",):
            (figures/"results").mkdir(exist_ok=True)
            shutil.copy2(ROOT/"results"/file,figures/"results"/file)
        representative=list(dict.fromkeys(c for (a,b),_ in Counter(
            (p["true_code"],p["predicted_code"]) for p in oof if not p["correct"]).most_common(2)
            for c in (a,b)))
        snapshots={}
        for c in representative[:2]:
            path=target/"snapshots"/f"{c}.npz"
            if path.exists():
                with np.load(path) as data:
                    snapshots[c]=[{k:data[k][i] for k in data.files} for i in range(len(data["means"]))]
            else:
                from extend_hmm import fit_word
                _,_,_,snapshots[c]=fit_word((c,np.arange(len(records)),s,m,n,True))
        # The historical grid plot accepts one value for each state/mixture pair.
        grid=[r for r in ranked if r["max_iter"]==45 and r["folds"]==5]
        train_figures(figures,records,features,new_cfg,models,em,snapshots,grid,oof,words,mock_rows,mock_score)
        recognition.save(ROOT/"models/final",models,dict(lock,kind="final"))
        recognition.save(ROOT/"models/mock",mock_models,mock_lock)
        ev.dump(ROOT/"config.json",dict(new_cfg,official_selection=dict(states=s,mixtures=m,max_iter=n)))
        ev.dump(ROOT/"results/locked.json",lock)
    summary=read_json(target/"summary.json") if changed else dict(
        fit_s=read_json(old/"results/run_summary.json")["fit_s"],statuses=dict(Counter(d["status"] for d in em.values())))
    if changed:
        for file in SELECTION.glob("validation_*"):
            shutil.copy2(file,ROOT/"results"/file.name)
        shutil.copytree(SELECTION/"mock_cli",ROOT/"results/mock_cli",dirs_exist_ok=True)
        ev.report(ROOT/"results/mock","mock",mock_rows,words,mock_score)
        ev.dump(ROOT/"results/final_em.json",em)
        prior=read_json(old/"results/run_summary.json")
        ev.dump(ROOT/"results/run_summary.json",dict(prior,selected=winner,fit_s=summary["fit_s"],
                                                   completed_folds=sum(r["folds"] for r in ranked)))
    ev.dump(SELECTION/"official.json",dict(changed=changed,winner=winner,full_train=summary,
          mock=read_json(SELECTION/"mock_cli/test_metrics.json")))
    print("Released locally",s,m,n,flush=True)


if __name__=="__main__":
    import logging
    logging.getLogger("hmmlearn.base").setLevel(logging.ERROR)
    context(Path(sys.argv[1]))
    for n in (45,100):
        full(7,2,n,int(sys.argv[2]))
