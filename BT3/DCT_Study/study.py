"""Read-only analysis of the frozen BT3 C1 frontend and Train folds."""
from dataclasses import dataclass, replace
from pathlib import Path
import csv
import json
import logging
import sys
from time import perf_counter

import numpy as np
from scipy.fft import dct, idct

ROOT = Path(__file__).resolve().parent
BT3 = ROOT.parent
RESULTS = ROOT / "results"
DEFAULT_DATA = BT3.parent.parent / "Dataset_vowels"
sys.path.insert(0, str(BT3))

from src import evaluation as ev
from src import preprocessing as pre
from src.feature_extraction import mfcc
from src.hmm_model import complexity, fit_models, score
from src.visualization import rows

N = 26
COUNTS = (1, 2, 3, 5, 8, 13, 20, 26)


@dataclass
class StudyData:
    train: ev.Samples
    config: dict
    bands: list
    dct_all: list
    frame: dict
    x: np.ndarray
    cosine: np.ndarray
    alpha: np.ndarray
    basis: np.ndarray
    coefficients: np.ndarray
    components: np.ndarray
    recon: np.ndarray
    metrics: list


def indexed_matrix(path, array, row_letter, column_letter):
    ev.tabulate(path, [{row_letter: i, **{f"{column_letter}{j}": float(x)
                                           for j, x in enumerate(row)}}
                       for i, row in enumerate(array)])


def load(data=DEFAULT_DATA):
    config = json.loads((BT3 / "config_10ms_2_5ms.json").read_text())
    lock = json.loads((BT3 / "results/locked.json").read_text())
    assert config == lock["config"] and config["mel_filters"] == N
    records = pre.load_split(Path(data), "Train")
    segments = [pre.segment(r.signal, frame_spec=pre.LEGACY_FRAMING) for r in records]
    traced = [mfcc(s, config, trace=True, dimensions=13, spectrum="power") for s in segments]
    official = [v for v, _ in traced]
    bands = [t["logmel"] for _, t in traced]
    all_coeff = [dct(x, type=2, axis=1, norm="ortho") for x in bands]
    for c, expected in zip(all_coeff, official):
        np.testing.assert_allclose(c[:, :13], expected, atol=1e-11, rtol=0)
    samples = ev.Samples(records, segments, {}, official, {})
    assert ev.signature(samples) == lock["train_sha256"]

    example = next(i for i, r in enumerate(records) if r.name == "01MDA/a.wav")
    s = segments[example]
    k = len(s.frames) // 2
    ms = s.frame_starts[k] * 1000 / pre.FS
    historical = rows(BT3/"outputs/08_magnitude_vs_power/frame_mel.csv")
    assert k+1 == 11 and ms == 515
    x = bands[example][k]
    np.testing.assert_allclose(x, [float(r["power_log"]) for r in historical], atol=1e-11, rtol=0)
    frame = dict(wav=records[example].name, index_1_based=k+1, start_ms=float(ms),
                 length_ms=s.frames.shape[1]*1000/pre.FS, n_frames=len(s.frames),
                 spectrum="abs(rFFT)**2/512", dct_type=2, norm="ortho")
    alpha = np.full(N, np.sqrt(2/N))
    alpha[0] = 1/np.sqrt(N)
    cosine = np.cos(np.pi * np.arange(N)[:, None] * (np.arange(N) + .5) / N)
    basis = alpha[:,None] * cosine
    np.testing.assert_array_equal(cosine[0], np.ones(N))
    np.testing.assert_allclose(basis @ basis.T, np.eye(N), atol=1e-13, rtol=0)
    c = all_coeff[example][k]
    np.testing.assert_allclose(basis @ x, c, atol=1e-11, rtol=0)
    components = c[:,None]*basis
    cumulative = components.cumsum(axis=0)
    masked = np.where(np.arange(N)[None,:] <= np.arange(N)[:,None], c, 0.)
    reconstructed = idct(masked, type=2, axis=1, norm="ortho")
    np.testing.assert_allclose(reconstructed, cumulative, atol=1e-11, rtol=0)
    np.testing.assert_allclose(reconstructed[-1], x, atol=1e-11, rtol=0)
    error = reconstructed - x
    power = c*c
    np.testing.assert_allclose(np.sum(x*x), np.sum(power),rtol=1e-13)
    metrics = [dict(k=k,rmse=float(np.sqrt(np.mean(e**2))),mae=float(np.mean(abs(e))),
                    energy_fraction=float(power[:k].sum()/power.sum()),
                    energy_fraction_excluding_c0=float(power[1:k].sum()/power[1:].sum()))
               for k,e in enumerate(error,1)]
    return StudyData(samples,config,bands,all_coeff,frame,x,cosine,alpha,basis,c,components,reconstructed,metrics)


def math_results(s):
    RESULTS.mkdir(exist_ok=True)
    ev.dump(RESULTS/"frame.json",s.frame)
    ev.tabulate(RESULTS/"log_mel_vector.csv",[dict(mel_filter_1_based=i+1,log_mel_db=float(v))
                                             for i,v in enumerate(s.x)])
    ev.tabulate(RESULTS/"dct_coefficients.csv",[
        dict(k=k,raw_cosine_product_sum=float(np.dot(s.cosine[k],s.x)),
             ortho_alpha=float(s.alpha[k]),manual=float(s.basis[k]@s.x),
             scipy=float(c),abs_error=float(abs(s.basis[k]@s.x-c)))
        for k,c in enumerate(s.coefficients)])
    indexed_matrix(RESULTS/"raw_cosine.csv",s.cosine,"k","n")
    indexed_matrix(RESULTS/"ortho_dct_matrix.csv",s.basis,"k","n")
    indexed_matrix(RESULTS/"idct_components.csv",s.components,"k","n")
    indexed_matrix(RESULTS/"reconstructions.csv",s.recon,"row_K_minus_1","n")
    ev.tabulate(RESULTS/"reconstruction_metrics.csv",s.metrics)
    ev.tabulate(RESULTS/"example_products.csv",[
        dict(k=k,mel_filter_1_based=n+1,log_mel_db=float(s.x[n]),
             cosine=float(s.cosine[k,n]),product=float(s.x[n]*s.cosine[k,n]))
        for k in (0,1,2,3,12) for n in range(N)])
    return dict(manual_max_error=float(np.max(abs(s.basis@s.x-s.coefficients))),
                inverse_max_error=float(np.max(abs(s.recon[-1]-s.x))),
                frame_db_mean=float(s.x.mean()))


def population(s):
    x = np.concatenate(s.bands)
    c = np.concatenate(s.dct_all)
    cov = np.cov(x, rowvar=False, ddof=1)
    eigenvalues, vectors = np.linalg.eigh(cov)
    eigenvalues = np.maximum(eigenvalues[::-1],0)
    # Unit eigenvectors are rows. Fix a display sign only.
    pcs = vectors[:,::-1].T
    for u in pcs:
        u *= np.sign(u[np.argmax(abs(u))])
    sim = abs(pcs @ s.basis.T)
    centered_c = (x-x.mean(axis=0)) @ s.basis.T
    pca_variance = eigenvalues.cumsum()/np.trace(cov)
    dct_variance = centered_c.var(axis=0,ddof=1).cumsum()/np.trace(cov)
    np.testing.assert_allclose(pca_variance[-1],1,atol=1e-12)
    np.testing.assert_allclose(dct_variance[-1],1,atol=1e-12)
    corr = {"Log-Mel 26":np.corrcoef(x,rowvar=False),
            "DCT 26":np.corrcoef(c,rowvar=False),
            "MFCC 13":np.corrcoef(c[:,:13],rowvar=False)}
    corr_metric = {k:float(np.abs(a[~np.eye(len(a),dtype=bool)]).mean()) for k,a in corr.items()}
    indexed_matrix(RESULTS/"log_mel_covariance.csv",cov,"n","band")
    indexed_matrix(RESULTS/"pca_vectors.csv",pcs,"pc_minus_1","band")
    indexed_matrix(RESULTS/"pca_vs_dct_cosine.csv",sim,"pc_minus_1","dct")
    for key,a in zip(("log_mel","dct","mfcc13"),corr.values()):
        indexed_matrix(RESULTS/f"correlation_{key}.csv",a,"row","col")
    ev.tabulate(RESULTS/"basis_matches.csv",[dict(pc=i+1,dct_same_index=i,
                same_index_cosine=float(row[i]),best_dct=int(row.argmax()),best_cosine=float(row.max()))
                for i,row in enumerate(sim)])
    ev.tabulate(RESULTS/"cumulative_variance.csv",[dict(k=i+1,pca_fraction=float(a),dct_fraction=float(b))
                           for i,(a,b) in enumerate(zip(pca_variance,dct_variance))])
    ev.tabulate(RESULTS/"correlation_summary.csv",[dict(feature=k,mean_abs_off_diagonal=v)
                            for k,v in corr_metric.items()])
    return dict(train_frames=len(x),pcs=pcs,sim=sim,corr=corr,corr_metric=corr_metric,
                pca_variance=pca_variance,dct_variance=dct_variance)


def hmm_control(s):
    logging.getLogger("hmmlearn.base").setLevel(logging.ERROR)
    cfg=s.config
    assignment=ev.fold_ids(s.train,cfg)
    original_folds=rows(BT3/"results/folds.csv")
    assert [(r.name,int(f)) for r,f in zip(s.train.records,assignment)] == [
        (r["file"],int(r["validation_fold"])) for r in original_folds]
    cv_ref=json.loads((BT3/"results/validation_predictions.json").read_text())[ev.tag((13,3,1))]
    classes=np.array(pre.LABELS)
    stats, confusions, details, file_predictions, histories = [], {}, [], [], {}
    variants = (("Log-Mel 26", s.bands), ("DCT 26", s.dct_all), ("MFCC 13", s.train.mfcc))
    for key, features in variants:
        dim=features[0].shape[1]
        samples=replace(s.train,mfcc=features)
        predicted=np.empty(len(assignment),dtype="<U1")
        fold_acc,fit_ms,score_ms=[],[],[]
        histories[key]={}
        for fold in np.unique(assignment):
            a,b=np.flatnonzero(assignment!=fold),np.flatnonzero(assignment==fold)
            assert not set(samples.speakers[a])&set(samples.speakers[b])
            t=perf_counter()
            model,curves,diagnostics=fit_models(samples,a,(dim,3,1),cfg)
            fit_ms.append(ev.elapsed(t))
            query=[features[j] for j in b]
            likelihood=score(query,model,dim)
            score_ms.append(ev.timed(lambda: score(query,model,dim),repetitions=7))
            assert np.isfinite(likelihood).all()
            predicted[b]=classes[likelihood.argmax(axis=1)]
            acc=float(np.mean(predicted[b]==samples.labels[b]))
            fold_acc.append(acc)
            histories[key][str(fold)]=curves
            details.append(dict(feature=key,fold=int(fold),accuracy=acc,fit_ms=fit_ms[-1],
                                score_ms=score_ms[-1],**{lab:diagnostics[lab][0] for lab in classes}))
        if key=="MFCC 13":
            np.testing.assert_array_equal(predicted,cv_ref)
        for i,r in enumerate(samples.records):
            file_predictions.append(dict(feature=key,file=r.name,speaker=r.speaker,fold=int(assignment[i]),
                                      true=r.label,predicted=predicted[i],correct=int(predicted[i]==r.label)))
        confusions[key]=ev.cm(samples.labels,predicted).tolist()
        stats.append(dict(feature=key,dimensions=dim,correct=int(np.sum(samples.labels==predicted)),
                          total=len(samples.records),cv_accuracy=float(np.mean(fold_acc)),
                          fold_sd=float(np.std(fold_acc)),gaussian_parameters=5*3*2*dim,
                          total_parameters=5*complexity(dim,3,1),fit_ms=float(sum(fit_ms)),
                          score_ms=float(sum(score_ms))))
        print(key,stats[-1]["correct"],"/",stats[-1]["total"],flush=True)
    ev.tabulate(RESULTS/"hmm_comparison.csv",stats)
    ev.tabulate(RESULTS/"hmm_folds.csv",details)
    ev.tabulate(RESULTS/"hmm_predictions.csv",file_predictions)
    ev.tabulate(RESULTS/"hmm_confusion.csv",[dict(feature=k,true=l,**dict(zip(pre.LABELS,row)))
                              for k,v in confusions.items() for l,row in zip(pre.LABELS,v)])
    ev.dump(RESULTS/"hmm_em.json",histories)
    return stats,confusions
