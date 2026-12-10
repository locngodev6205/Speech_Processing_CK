"""Split nghe theo người nói, lưới chỉ trên Train và kiểm thử từ cấu hình đã khóa."""
from dataclasses import dataclass
import csv
import hashlib
import itertools
import json
from pathlib import Path
from time import perf_counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import preprocessing as bt1
from .feature_extraction import mfcc
from .hmm_model import complexity, fit_models, score

LABELS = bt1.LABELS
NAMES = ("00_baseline_bt1", "01_fft_to_mfcc", "02_mean_to_hmm",
         "03_euclidean_to_log_likelihood", "04_delta_delta_delta",
         "05_hmm_hyperparameter_tuning", "06_final_test", "07_summary")
HMM_BASELINES = dict(C1=(13, 3, 1), C2=(26, 3, 1), C3=(39, 3, 1))


@dataclass
class Samples:
    records: list
    segments: list
    fft: dict
    mfcc: list
    time_ms: dict

    @property
    def labels(self):
        return np.array([r.label for r in self.records])

    @property
    def speakers(self):
        return np.array([r.speaker for r in self.records])

    def mean_mfcc(self):
        return np.array([x[:, :13].mean(axis=0) for x in self.mfcc])


def read(root, split, cfg):
    records = bt1.load_split(root, split)
    t = perf_counter()
    segments = [bt1.segment(r.signal, frame_spec=bt1.framing(cfg)) for r in records]
    times = {"preprocessing": (perf_counter() - t) * 1000}
    # Warm one call per method before measuring a median over the same real WAVs.
    mfcc(segments[0], cfg)
    t = perf_counter()
    seq = [mfcc(s, cfg) for s in segments]
    times["MFCC_dynamic"] = elapsed(t)
    times["MFCC_static"] = timed(lambda: [static(s, cfg) for s in segments])
    times["MFCC_26"] = timed(lambda: [features(s, cfg, 26) for s in segments])
    times["MFCC_dynamic"] = timed(lambda: [mfcc(s, cfg) for s in segments])
    fft = {}
    for n in bt1.FFTS:
        compute = lambda: bt1.feature_matrix(segments, n, True)
        fft[n] = compute()
        times[f"FFT_{n}"] = timed(compute)
    return Samples(records, segments, fft, seq, times)


def static(seg, cfg):
    return mfcc(seg, cfg, dimensions=13)


def features(seg, cfg, dimensions):
    return mfcc(seg, cfg, dimensions=dimensions)


def elapsed(t):
    return (perf_counter() - t) * 1000


def timed(fn, repetitions=7):
    times = []
    for _ in range(repetitions):
        t = perf_counter()
        fn()
        times.append(elapsed(t))
    return float(np.median(times))


def cm(labels, pred):
    return np.array([[np.sum((labels == a) & (pred == b)) for b in LABELS] for a in LABELS])


def tabulate(path, rows, columns=None):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def signature(samples):
    content = "\n".join(r.name + " " + r.pcm_sha256 for r in samples.records)
    return hashlib.sha256(content.encode()).hexdigest()


def fold_ids(samples, cfg):
    speakers = np.unique(samples.speakers)
    if len(speakers) < cfg["folds"]:
        raise ValueError("Không đủ speaker cho số fold cấu hình")
    groups = np.random.default_rng(cfg["seed"]).permutation(speakers)
    lookup = {speaker: fold for fold, block in enumerate(np.array_split(groups, cfg["folds"]), 1)
              for speaker in block}
    return np.array([lookup[speaker] for speaker in samples.speakers])


def matched_centroids(samples, fold, vectors):
    pred = np.empty(len(samples.records), dtype="<U1")
    for k in np.unique(fold):
        tr = fold != k
        mdl = bt1.centroids(vectors[tr], samples.labels[tr])
        pred[~tr], _ = bt1.classify(vectors[~tr], mdl)
    return pred


def run_combination(args):
    spec, samples, fold, cfg = args
    identities = np.unique(fold)
    pred = np.full(len(fold), "", dtype="<U1")
    records, histories, train_ms = [], {}, []
    for k in identities:
        start = perf_counter()
        tr, va = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
        message = ""
        try:
            models, hist, diag = fit_models(samples, tr, spec, cfg)
            train_ms.append(elapsed(start))
            scored = score([samples.mfcc[i] for i in va], models, spec[0])
            if not np.isfinite(scored).all():
                raise ValueError("log-likelihood validation không hữu hạn")
            pred[va] = np.asarray(LABELS)[scored.argmax(axis=1)]
        except (ValueError, np.linalg.LinAlgError, FloatingPointError) as failure:
            if len(train_ms) < len(records) + 1:
                train_ms.append(elapsed(start))
            diag = {l: ("failed", str(failure)) for l in LABELS}
            hist = {}
            message = str(failure)
        histories[str(k)] = hist
        valid = bool(np.all(pred[va] != ""))
        records.append(dict(fold=int(k), train_files=len(tr), validation_files=len(va),
                            accuracy=float(np.mean(pred[va] == samples.labels[va])) if valid else None,
                            training_ms=train_ms[-1],
                            **{f"status_{l}": diag[l][0] for l in LABELS},
                            **{f"warning_{l}": diag[l][1] for l in LABELS},
                            message=message))
    values = [r["accuracy"] for r in records if r["accuracy"] is not None]
    row = dict(id=tag(spec), dimensions=spec[0], states=spec[1], mixtures=spec[2],
               validation_mean=float(np.mean(values)) if values else None,
               validation_std=float(np.std(values, ddof=0)) if values else None,
               fit_ms=float(np.sum(train_ms)), successful_folds=len(values),
               converged_models=sum(r[f"status_{l}"] == "converged" for r in records for l in LABELS),
               max_iter_models=sum(r[f"status_{l}"] == "max_iter" for r in records for l in LABELS),
               decrease_models=sum(r[f"status_{l}"] == "decrease" for r in records for l in LABELS),
               warning_models=sum(r[f"status_{l}"] == "numeric_warning" for r in records for l in LABELS),
               failed_fold_models=sum(r[f"status_{l}"] == "failed" for r in records for l in LABELS),
               convergence_status=("failed_folds" if len(values) != len(records) else
                                   "all_converged" if all(r[f"status_{l}"] == "converged"
                                       for r in records for l in LABELS) else "mixed"),
               parameters_per_class=complexity(*spec))
    return row, records, histories, pred.tolist()


def tag(spec):
    return f"M{spec[0]}_S{spec[1]}_G{spec[2]}"


def selection(train, cfg, root, workers):
    fold = fold_ids(train, cfg)
    groups = [dict(file=r.name, speaker=r.speaker, label=r.label, validation_fold=int(f))
              for r, f in zip(train.records, fold)]
    tabulate(root / "folds.csv", groups)
    reference = {f"FFT{n}": matched_centroids(train, fold, train.fft[n]).tolist() for n in bt1.FFTS}
    reference["B"] = matched_centroids(train, fold, train.mean_mfcc()).tolist()
    specs = list(itertools.product(cfg["dimensions"], cfg["states"], cfg["mixtures"]))
    args = [(key, train, fold, cfg) for key in specs]
    results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for row, by_fold, curves, pred in pool.map(run_combination, args):
            results.append((row, by_fold, curves, pred))
            print(row["id"], row["validation_mean"], row["convergence_status"], flush=True)
    rows = [res[0] for res in results]
    # Exact accuracy ties go to fewer free parameters, then better convergence and lower fold spread.
    ranked = sorted(rows, key=lambda r: (r["successful_folds"] != cfg["folds"],
                      -round(r["validation_mean"] or 0, 12), r["parameters_per_class"],
                      -r["converged_models"], r["validation_std"] or 0, r["id"]))
    if ranked[0]["successful_folds"] != cfg["folds"]:
        raise RuntimeError("Không có cấu hình HMM chạy thành công trên toàn bộ fold")
    picked = [ranked[0][key] for key in ("dimensions", "states", "mixtures")]
    tabulate(root / "hmm_grid.csv", [dict(rank=i, **r) for i, r in enumerate(ranked, 1)])
    tabulate(root / "hmm_folds.csv", [dict(id=r[0]["id"], **fold_row) for r in results for fold_row in r[1]])
    dump(root / "validation_predictions.json", {**reference, **{r[0]["id"]: r[3] for r in results}})
    dump(root / "validation_em.json", {r[0]["id"]: r[2] for r in results})
    dump(root / "locked.json", dict(spec=picked, id=tag(picked), train_sha256=signature(train),
                                   config=cfg, validation_mean=ranked[0]["validation_mean"],
                                   rule="mean_accuracy_then_fewer_parameters_then_convergence_then_std"))
    return picked


def arrays(model):
    return {name: getattr(model, name + "_") for name in
            ("startprob", "transmat", "weights", "means", "covars")}


def final(train, test, spec, cfg, root, models_dir):
    train_ids, test_ids = set(train.speakers), set(test.speakers)
    if (train_ids & test_ids or {r.pcm_sha256 for r in train.records} &
                               {r.pcm_sha256 for r in test.records}):
        raise ValueError("Train/Test giao nhau theo speaker hoặc PCM")
    validation = json.loads((root / "validation_predictions.json").read_text())
    fold = fold_ids(train, cfg)
    models, train_ms, score_ms, dimensions, metrics = {}, {}, {}, {}, {}
    predicted, continuous, fit_history, diagnostics = {}, {}, {}, {}
    specs = {**HMM_BASELINES, "D": tuple(spec)}
    if bt1.framing(cfg) != bt1.LEGACY_FRAMING:
        specs["D_fixed"] = (13, 4, 1)
    val_ids = {key: tag(value) for key, value in specs.items()}
    val_ids.update(A=f"FFT{cfg['fft_reference']}", B="B")
    test_features = {n: f"FFT{n}" for n in bt1.FFTS}
    for n, code in test_features.items():
        t = perf_counter()
        prototype = bt1.centroids(train.fft[n], train.labels)
        train_ms[code] = elapsed(t)
        predicted[code], continuous[code] = bt1.classify(test.fft[n], prototype)
        score_ms[code] = timed(lambda: bt1.classify(test.fft[n], prototype))
        np.savez_compressed(models_dir / f"centroids_{code}.npz", labels=LABELS, prototypes=prototype)
    t = perf_counter()
    prototype = bt1.centroids(train.mean_mfcc(), train.labels)
    train_ms["B"] = elapsed(t)
    x = test.mean_mfcc()
    predicted["B"], continuous["B"] = bt1.classify(x, prototype)
    score_ms["B"] = timed(lambda: bt1.classify(x, prototype))
    np.savez_compressed(models_dir / "centroids_mfcc13.npz", labels=LABELS, prototypes=prototype)
    table = {}
    for name, experiment in specs.items():
        if experiment in table:
            source = table[experiment]
            models[name], fit_history[name], diagnostics[name] = models[source], fit_history[source], diagnostics[source]
            continuous[name], predicted[name] = continuous[source], predicted[source]
            train_ms[name], score_ms[name] = train_ms[source], score_ms[source]
        else:
            t = perf_counter()
            models[name], fit_history[name], diagnostics[name] = fit_models(
                train, np.arange(len(train.records)), experiment, cfg)
            train_ms[name] = elapsed(t)
            compute = lambda: score(test.mfcc, models[name], experiment[0])
            continuous[name] = compute()
            if not np.isfinite(continuous[name]).all():
                raise ValueError(f"{name} có likelihood Test không hữu hạn")
            predicted[name] = np.asarray(LABELS)[continuous[name].argmax(axis=1)]
            score_ms[name] = timed(compute)
            table[experiment] = name
        np.savez_compressed(models_dir / f"{name}.npz", labels=LABELS, spec=experiment, frame_samples=bt1.framing(cfg),
                            **{f"{l}_{k}": arr for l, model in models[name].items()
                               for k, arr in arrays(model).items()})
    loso_rows = []
    for nfft in bt1.FFTS:
        original = bt1.leave_one_speaker_out(train.fft[nfft], train.records)
        loso_rows.append(dict(nfft=nfft, correct=int(np.count_nonzero(original == train.labels)),
                              total=len(train.records), accuracy=float(np.mean(original == train.labels))))
    tabulate(root / "bt1_loso_reproduction.csv", loso_rows)
    fft_main = f"FFT{cfg['fft_reference']}"
    predicted["A"], continuous["A"] = predicted[fft_main], continuous[fft_main]
    train_ms["A"], score_ms["A"] = train_ms[fft_main], score_ms[fft_main]
    tests = {}
    predictions = []
    for name in ("A", "B", *specs, *test_features.values()):
        valid = np.array(validation[val_ids.get(name, name)])
        test_pred = predicted[name]
        train_correct = valid == train.labels
        test_correct = test_pred == test.labels
        confusion = cm(test.labels, test_pred)
        dimensions[name] = specs[name][0] if name in specs else (
            13 if name == "B" else cfg["fft_reference"] if name == "A" else int(name[3:]))
        dim = dimensions[name]
        extract = test.time_ms[(("MFCC_static" if dim == 13 else "MFCC_26" if dim == 26 else "MFCC_dynamic")
                                if name in ("B", *specs) else f"FFT_{dim}")]
        if name == "B":
            extract += timed(test.mean_mfcc)
        params = 5 * (complexity(*specs[name]) if name in specs else dim)
        folds = [np.mean(train_correct[fold == f]) for f in np.unique(fold)]
        metrics[name] = dict(validation=float(train_correct.mean()), val_std=float(np.std(folds)),
                             test=float(test_correct.mean()), correct=int(test_correct.sum()),
                             total=len(test.records), dimensions=dim, fit_ms=train_ms[name],
                             extract_ms=extract, score_ms=score_ms[name], parameters=params,
                             confusion=confusion.tolist(), val_confusion=cm(train.labels, valid).tolist(),
                             per_class=dict(zip(LABELS, (confusion.diagonal()/confusion.sum(axis=1)).tolist())))
        for i, r in enumerate(test.records):
            predictions.append(dict(experiment=name, file=r.name, speaker=r.speaker, true=r.label,
                                    predicted=test_pred[i], result="Đúng" if test_correct[i] else "Sai",
                                    score_type="log_likelihood" if name in specs else "euclidean_distance",
                                    **{f"score_{l}": float(z) for l, z in zip(LABELS, continuous[name][i])}))
        tests[name] = test_pred.tolist()
    rows = [dict(experiment=key, **{k: v for k, v in m.items() if k not in
                                   ("confusion", "val_confusion", "per_class")})
            for key, m in metrics.items()]
    tabulate(root / "summary.csv", rows)
    tabulate(root / "test_predictions.csv", predictions)
    tabulate(root / "accuracy_by_class.csv", [dict(experiment=name, true=l, accuracy=q)
             for name, result in metrics.items() for l, q in result["per_class"].items()])
    tabulate(root / "confusion.csv", [dict(experiment=name, true=l, **dict(zip(LABELS, r)))
             for name, value in metrics.items() for l, r in zip(LABELS, value["confusion"])])
    tabulate(root / "changed_predictions.csv", [
        dict(file=r.name, true=r.label, model_1=a, pred_1=tests[a][i],
             model_2=b, pred_2=tests[b][i],
             change=f"{'đúng' if tests[a][i] == r.label else 'sai'} → {'đúng' if tests[b][i] == r.label else 'sai'}")
        for a, b in [("A", "B"), ("B", "C1"), ("C1", "C2"), ("C2", "C3"), ("A", "D")]
        for i, r in enumerate(test.records) if tests[a][i] != tests[b][i]],
        columns=("file", "true", "model_1", "pred_1", "model_2", "pred_2", "change"))
    dump(root / "final_em.json", fit_history)
    dump(root / "final_diagnostics.json", diagnostics)
    dump(root / "metrics.json", metrics)
    test_stats = dict(zip(("train", "test"), (dict(wavs=len(c.records), speakers=len(set(c.speakers)),
                        frames=sum(len(x) for x in c.mfcc), min_frames=min(map(len, c.mfcc)),
                        sha256=signature(c), timing=c.time_ms) for c in (train, test))))
    test_stats["historical_test"] = True
    dump(root / "dataset.json", test_stats)
    return metrics, predicted, continuous, models, fit_history
