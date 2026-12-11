"""Speaker-disjoint CV with one cache, a frozen grid and full-Train refit."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
from importlib.metadata import version
import json
import logging
from multiprocessing import get_context
from time import perf_counter
import traceback

import numpy as np
from sklearn.model_selection import GroupKFold

from . import dataset, evaluation as ev, recognition
from .feature_extraction import mfcc
from .hmm_model import fit_one, complexity
from .preprocessing import read_wav, segment


def extract(records, cfg, cache, signature, results):
    key = hashlib.sha256(json.dumps([signature,cfg,recognition.pipeline_hash()],
                                   sort_keys=True).encode()).hexdigest()
    path = cache/f"{key}.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as data:
            return list(np.split(data["mfcc"],data["splits"])), float(data["seconds"])
    start = perf_counter()
    features, rows = [], []
    for r in records:
        s = segment(read_wav(r.path,cfg["sample_rate"]),cfg)
        x = mfcc(s,cfg,dimensions=39)
        features.append(x)
        a,b = s.bounds
        last = int(s.starts[-1]+cfg["frame_size"])
        starts = s.energy_starts
        cropped = (starts+cfg["energy_frame"] <= a) | (starts>=last)
        peak = float(s.energy.max())
        outside_peak = float(s.energy[cropped].max(initial=0))
        rows.append(dict(file=r.file,speaker=r.speaker,code=r.code,total_samples=len(s.x),start=a,end=b,
                         last_frame_end=last,frames=len(x),fallback=s.fallback,
                         cut_energy_ratio=outside_peak/peak if peak else 0,
                         duration_ms=(b-a)*1000/cfg["sample_rate"]))
    duration = perf_counter()-start
    ev.csv_out(results/"frame_statistics.csv",rows)
    cache.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(path,mfcc=np.concatenate(features),
                        splits=np.cumsum([len(x) for x in features])[:-1],seconds=duration)
    return features,duration


def fit_set(indices, states, mixtures, capture=False):
    cfg, words, records, features, _, _ = CORPUS
    groups = {code: [] for code in words}
    for idx in indices:
        groups[records[idx].code].append(features[idx])
    models, diagnostics, snapshots = {}, {}, {}
    for k, (code, sequences) in enumerate(groups.items()):
        model, history, status, warning = fit_one(sequences,39,states,mixtures,cfg,cfg["seed"]+k,capture)
        models[code] = model
        pooled = [sum(len(x)//states+(state<len(x)%states) for x in sequences) for state in range(states)]
        diagnostics[code] = dict(history=history, iterations=len(history), status=status,
                                 warning=warning, observations=sum(pooled), initialization_frames=pooled)
        if capture:
            snapshots[code] = model.monitor_.snapshots
    return models, diagnostics, snapshots


def grid_fold(job):
    states, mixtures, fold = job
    _, words, records, features, folds, _ = CORPUS
    train, valid = folds[fold]
    try:
        t = perf_counter()
        models, diag, _ = fit_set(train,states,mixtures)
        fit_s = perf_counter()-t
        t = perf_counter()
        matrix = recognition.scores([features[i] for i in valid],models)
        infer_s = perf_counter()-t
        predictions = list(ev.prediction_rows([records[i] for i in valid],words,matrix))
        return dict(states=states,mixtures=mixtures,fold=fold+1,fit_s=fit_s,infer_s=infer_s,
                    correct=sum(r["correct"] for r in predictions),total=len(predictions),
                    predictions=predictions,diagnostics=diag)
    except Exception:
        return dict(states=states,mixtures=mixtures,fold=fold+1,error=traceback.format_exc())


def train(data, label_path, cfg, root, workers):
    global CORPUS
    logging.getLogger("hmmlearn.base").setLevel(logging.ERROR)
    results = root/"results"
    cache = root/".cache"
    words = dataset.vocabulary(label_path)
    if list(words) != [f"VC{i:03d}" for i in range(1,53)]:
        raise ValueError("TextLabels phải chứa đủ VC001–VC052")
    records = list(dataset.discover(data,words))
    manifest, issues = dataset.audit(records)
    speakers = sorted({r.speaker for r in records})
    pairs = Counter((r.speaker,r.code) for r in records)
    missing = [(s,c) for s in "ABCDEFGHIJKLMNOPQRST" for c in words if (s,c) not in pairs]
    ev.dump(results/"dataset_validation.json",dict(valid=not issues and not missing,
                                                  missing=missing,issues=issues))
    if manifest:
        ev.csv_out(results/"dataset_manifest.csv",manifest)
    if issues or missing or speakers != list("ABCDEFGHIJKLMNOPQRST") or len(records)!=1040:
        raise ValueError("Train khác cấu trúc 20×52 hoặc có lỗi. Xem dataset_validation.json.")
    signature = hashlib.sha256(json.dumps([manifest,words],ensure_ascii=False,
                                          sort_keys=True).encode()).hexdigest()
    ev.csv_out(results/"vocabulary.csv",[dict(code=k,word=v) for k,v in words.items()])
    ev.dump(results/"dataset_summary.json",dict(speakers=speakers,words=len(words),wavs=len(records),
              formats=sorted({(r["sample_rate"],r["channels"],r["bits"]) for r in manifest}),
              duration_s=[min(r["duration_s"] for r in manifest),max(r["duration_s"] for r in manifest)],
              train_sha256=signature))
    features, seconds = extract(records,cfg,cache,signature,results)
    groups = [r.speaker for r in records]
    folds = list(GroupKFold(cfg["folds"]).split(records,groups=groups))
    mapping = {}
    for fold,(train_idx,valid) in enumerate(folds,1):
        assert not {groups[i] for i in train_idx} & {groups[i] for i in valid}
        mapping.update({groups[i]:fold for i in valid})
    ev.csv_out(results/"speaker_folds.csv",[dict(speaker=s,fold=f) for s,f in sorted(mapping.items())])
    protocol = ["oof_accuracy_desc","parameters_asc","nonconverged_asc","fold_sd_asc","states_asc","mixtures_asc"]
    ev.dump(results/"protocol.json",dict(config=cfg,selection=protocol,train_sha256=signature))
    CORPUS = cfg,words,records,features,folds,root
    specs = [(5,1),*((s,m) for m in cfg["mixtures"] for s in cfg["states"] if (s,m)!=(5,1))]
    jobs = [(s,m,f) for s,m in specs for f in range(len(folds))]
    print(f"Train {len(records)} WAV, features {seconds:.2f} s. Baseline 5×1.",flush=True)
    completed = []
    # Linux multiprocessing inherits immutable features once. One job contains all words of a fold.
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
        for phase in (jobs[:len(folds)], jobs[len(folds):]):
            for result in pool.map(grid_fold,phase):
                completed.append(result)
                ev.dump(results/"cv_folds"/f'S{result["states"]}_G{result["mixtures"]}_F{result["fold"]}.json',result)
                print({k:v for k,v in result.items() if k not in ("predictions","diagnostics")},flush=True)
    ranked = []
    for states,mixtures in specs:
        runs = [r for r in completed if (r["states"],r["mixtures"])==(states,mixtures)]
        good = [r for r in runs if "error" not in r]
        if not good:
            continue
        correct = sum(r["correct"] for r in good)
        total = sum(r["total"] for r in good)
        statuses = Counter(d["status"] for r in good for d in r["diagnostics"].values())
        ranked.append(dict(states=states,mixtures=mixtures,folds=len(good),correct=correct,total=total,
                           accuracy=correct/total,fold_sd=float(np.std([r["correct"]/r["total"] for r in good])),
                           parameters=52*complexity(39,states,mixtures),
                           fit_s=sum(r["fit_s"] for r in good),infer_s=sum(r["infer_s"] for r in good),
                           converged=statuses["converged"],nonconverged=sum(statuses.values())-statuses["converged"]))
        per_word = Counter((p["true_code"],p["correct"]) for r in good for p in r["predictions"])
        ev.csv_out(results/"cv_by_word"/f"S{states}_G{mixtures}.csv",
                   [dict(code=c,word=w,correct=per_word[c,True],total=per_word[c,True]+per_word[c,False])
                    for c,w in words.items()])
    ranked.sort(key=lambda r:(-r["folds"],-r["accuracy"],r["parameters"],r["nonconverged"],
                              r["fold_sd"],r["states"],r["mixtures"]))
    ev.csv_out(results/"cv_grid.csv",ranked)
    best = next(r for r in ranked if r["folds"]==len(folds))
    states, mixtures = best["states"],best["mixtures"]
    lock = dict(states=states,mixtures=mixtures,config=cfg,vocabulary=words,
                train_sha256=signature,pipeline_sha256=recognition.pipeline_hash(),cv=best,
                selection=protocol,versions={p:version(p) for p in ("numpy","scipy","librosa","hmmlearn","scikit-learn")})
    ev.dump(results/"locked.json",lock)
    selected = [r for r in completed if (r["states"],r["mixtures"])==(states,mixtures)]
    oof = [p for r in selected for p in r["predictions"]]
    ev.report(results,"validation",oof,words)
    train_idx,valid = folds[0]
    mock_models, _, _ = fit_set(train_idx,states,mixtures)
    mock_lock = dict(lock,kind="mock_validation_fold_1",speakers=sorted({groups[i] for i in train_idx}))
    mock_path = recognition.save(root/"models/mock",mock_models,mock_lock)
    _, mock_loaded = recognition.load(mock_path)
    mock_x = [features[i] for i in valid]
    mock_score = recognition.scores(mock_x,mock_loaded)
    assert np.allclose(recognition.scores(mock_x,mock_models),mock_score)
    mock_rows = list(ev.prediction_rows([records[i] for i in valid],words,mock_score))
    ev.report(results/"mock","mock",mock_rows,words,mock_score)
    t = perf_counter()
    models, em, snapshots = fit_set(range(len(records)),states,mixtures,True)
    fit_s = perf_counter()-t
    path = recognition.save(root/"models/final",models,dict(lock,kind="final"))
    _, restored = recognition.load(path)
    probe = features[:3]
    before = recognition.scores(probe,models)
    assert np.allclose(before,recognition.scores(probe,restored))
    assert np.allclose(before,[[m.score(x) for m in models.values()] for x in probe],atol=1e-7)
    ev.dump(results/"final_em.json",em)
    ev.dump(results/"run_summary.json",dict(fit_s=fit_s,feature_s=seconds,selected=best,
               train_frames=sum(map(len, features)),train_wavs=len(records),completed_folds=len(completed)))
    from .visualization import train_figures
    train_figures(root,records,features,cfg,models,em,snapshots,ranked,oof,words,mock_rows,mock_score)


def refit_locked(data, label_path, cfg, root):
    """Refit the selected topology using the locked Train and fixed feature config."""
    global CORPUS
    logging.getLogger("hmmlearn.base").setLevel(logging.ERROR)
    selected=cfg["official_selection"]
    lock=json.loads((root/"results/locked.json").read_text())
    assert all(lock[k]==selected[k] for k in ("states","mixtures"))
    feature_cfg={k:v for k,v in cfg.items() if k!="official_selection"}
    if (lock["pipeline_sha256"]!=recognition.pipeline_hash()
            or feature_cfg!=lock["config"] or feature_cfg["max_iter"]!=selected["max_iter"]):
        raise ValueError("Cấu hình khóa lệch. Chạy lại thực nghiệm trước khi đổi tham số.")
    words=dataset.vocabulary(label_path)
    records=list(dataset.discover(data,words))
    manifest,issues=dataset.audit(records)
    signature=hashlib.sha256(json.dumps([manifest,words],ensure_ascii=False,
                                        sort_keys=True).encode()).hexdigest()
    if issues or signature!=lock["train_sha256"]:
        raise ValueError("Train không khớp checksum đã khóa")
    features,_=extract(records,feature_cfg,root/".cache",signature,root/"results")
    CORPUS=feature_cfg,words,records,features,(),root
    models,diagnostics,_=fit_set(range(len(records)),selected["states"],selected["mixtures"])
    probe=features[:3]
    np.testing.assert_allclose(recognition.scores(probe,models),
                               [[m.score(x) for m in models.values()] for x in probe],atol=1e-7)
    path=recognition.save(root/"models/final",models,dict(lock,kind="final"))
    _,loaded=recognition.load(path)
    np.testing.assert_allclose(recognition.scores(probe,models),recognition.scores(probe,loaded))
    ev.dump(root/"results/final_em.json",diagnostics)
    print(f"Refit mô hình đã khóa: {path}")
