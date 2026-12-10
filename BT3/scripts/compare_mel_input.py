"""Compare the two Mel inputs without changing the original C1 outputs."""
import argparse
from dataclasses import replace
import json
import logging
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import evaluation as ev
from src import preprocessing as core
from src.feature_extraction import mfcc
from src.hmm_model import fit_models, score
from src.visualization import rows
from scripts.mel_input_figures import make_figures
from scripts.append_mel_excalidraw import append_mel_excalidraw

SECTION = "08_magnitude_vs_power"
VARIANTS = ("Power", "Magnitude")
LABELS = np.asarray(core.LABELS)


def load(root, split, config):
    records = core.load_split(root, split)
    segments = [core.segment(r.signal, frame_spec=core.LEGACY_FRAMING) for r in records]
    features = [mfcc(s, config, dimensions=13) for s in segments]
    return ev.Samples(records, segments, {}, features, {})


def magnitude(samples, config):
    features = [mfcc(s, config, dimensions=13, spectrum="magnitude") for s in samples.segments]
    return replace(samples, mfcc=features)


def run_train(train, cfg, folds, spec, out, original_oof):
    validations, diagnostics, histories, fitted = {}, {}, {}, {}
    train_sets = (train, magnitude(train, cfg))
    for name, samples in zip(VARIANTS, train_sets):
        print("CV", name, flush=True)
        result, details, em, prediction = ev.run_combination((spec, samples, folds, cfg))
        if result["successful_folds"] != cfg["folds"]:
            raise RuntimeError(f"{name} chưa chấm được toàn bộ fold")
        if name == "Power":
            np.testing.assert_array_equal(prediction, original_oof)
        validations[name] = (result, details, np.asarray(prediction))
        model, curves, statuses = fit_models(samples, range(len(train.records)), spec, cfg)
        fitted[name] = model
        diagnostics[name] = statuses
        histories[name] = dict(cv=em, full_train=curves)
        np.savez_compressed(out / f"models_{name.lower()}.npz", spec=spec, labels=LABELS,
                            **{f"{label}_{k}": v for label, hmm in model.items() for k,v in ev.arrays(hmm).items()})
    ev.dump(out / "em_diagnostics.json", diagnostics)
    ev.dump(out / "em_history.json", histories)
    return validations, fitted


def prediction_rows(name, samples, pred, phase, fold=None, likelihoods=None):
    for i, rec in enumerate(samples.records):
        yield dict(variant=name, split=phase, file=rec.name, speaker=rec.speaker, true=rec.label,
                   predicted=pred[i], correct=int(pred[i] == rec.label),
                   fold="" if fold is None else int(fold[i]),
                   **{f"logp_{l}": "" if likelihoods is None else float(likelihoods[i, j])
                      for j,l in enumerate(core.LABELS)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT.parent.parent / "Dataset_vowels")
    args = parser.parse_args()
    out = ROOT / "outputs" / SECTION
    out.mkdir(parents=True, exist_ok=True)
    logging.getLogger("hmmlearn.base").setLevel(logging.ERROR)
    config = json.loads((ROOT/"config_10ms_2_5ms.json").read_text())
    selected = json.loads((ROOT/"results/locked.json").read_text())
    if config != selected["config"]:
        raise ValueError("Cấu hình BT3 đã đổi so với C1 đã lưu.")
    spec = ev.HMM_BASELINES["C1"]
    train = load(args.data, "Train", config)
    if ev.signature(train) != selected["train_sha256"]:
        raise ValueError("Train lệch bộ dữ liệu C1.")
    folds = ev.fold_ids(train, config)
    saved_folds = rows(ROOT/"results/folds.csv")
    assert [(r.name,int(f)) for r,f in zip(train.records,folds)] == [
        (r["file"],int(r["validation_fold"])) for r in saved_folds]
    original_oof = json.loads((ROOT/"results/validation_predictions.json").read_text())[ev.tag(spec)]
    # Fix both variants before opening the Test WAVs. There is no model selection in this run.
    ev.dump(out/"protocol.json",dict(hmm_spec=spec, common_config=config, variants=VARIANTS,
            mel_input={"Power":"abs(rFFT)**2/NFFT","Magnitude":"abs(rFFT)"},
            log_mel="10 log10(max(filter_output, 1e-10)); ref=1; top_db=None",
            train_sha256=ev.signature(train), fold_assignments_checked=True, test_used_for_selection=False))
    cv, models = run_train(train, config, folds, spec, out, original_oof)
    test = load(args.data, "Test", config)
    originals = json.loads((ROOT/"results/dataset.json").read_text())
    assert ev.signature(test) == originals["test"]["sha256"]
    assert not set(train.speakers)&set(test.speakers)
    original = [r for r in rows(ROOT/"results/test_predictions.csv") if r["experiment"]=="C1"]
    all_pred, all_cm, report, fold_rows, predicted_test, class_rows = [], [], {}, [], {}, []
    for name, samples in zip(VARIANTS, (test, magnitude(test, config))):
        row, details, oof = cv[name]
        likelihoods = score(samples.mfcc, models[name],spec[0])
        assert np.isfinite(likelihoods).all()
        pred = LABELS[likelihoods.argmax(axis=1)]
        predicted_test[name] = pred
        if name=="Power":
            np.testing.assert_array_equal(pred,[r["predicted"] for r in original])
            np.testing.assert_allclose(likelihoods, [[float(r[f"score_{l}"]) for l in LABELS] for r in original],
                                       rtol=1e-10,atol=1e-8)
        report[name] = dict(cv_mean=row["validation_mean"],cv_std=row["validation_std"],
                            cv_correct=int(np.sum(oof==train.labels)),cv_total=len(train.records),
                            test_accuracy=float(np.mean(pred==test.labels)),
                            test_correct=int(np.sum(pred==test.labels)),test_total=len(test.records),
                            converged_cv_models=row["converged_models"],max_iter_cv_models=row["max_iter_models"],
                            decreased_cv_models=row["decrease_models"],warning_cv_models=row["warning_models"],
                            cv_confusion=ev.cm(train.labels,oof).tolist(),test_confusion=ev.cm(test.labels,pred).tolist())
        fold_rows.extend(dict(variant=name,**r) for r in details)
        all_pred.extend(prediction_rows(name,train,oof,"CV",fold=folds))
        all_pred.extend(prediction_rows(name,test,pred,"Test",likelihoods=likelihoods))
        for phase, matrix in [("CV", report[name]["cv_confusion"]),("Test",report[name]["test_confusion"])]:
            for i, (l, line) in enumerate(zip(LABELS,matrix)):
                all_cm.append(dict(variant=name,split=phase,true=l,**dict(zip(LABELS,line))))
                class_rows.append(dict(variant=name,split=phase,true=l,correct=line[i],total=sum(line),
                                       accuracy=line[i]/sum(line)))
    ev.tabulate(out/"predictions.csv",all_pred)
    ev.tabulate(out/"confusion.csv",all_cm)
    ev.tabulate(out/"per_class.csv",class_rows)
    ev.tabulate(out/"cv_folds.csv",fold_rows)
    ev.tabulate(out/"accuracy.csv",[dict(variant=name,**{k:v for k,v in d.items() if "confusion" not in k})
                                   for name,d in report.items()])
    correct_power = predicted_test["Power"] == test.labels
    correct_magnitude = predicted_test["Magnitude"] == test.labels
    changes = dict(power_only=int(np.sum(correct_power & ~correct_magnitude)),
                   magnitude_only=int(np.sum(correct_magnitude & ~correct_power)))
    ev.dump(out/"summary.json",dict(metrics=report,test_changes=changes,power_reproduced=True))
    idx=next(i for i,r in enumerate(train.records) if r.name==config["example"])
    make_figures(out,train.records[idx],train.segments[idx],config,report,fold_rows)
    append_mel_excalidraw(ROOT,out)
    print(json.dumps(dict(accuracy=report,changes=changes),ensure_ascii=False),flush=True)


if __name__=="__main__":
    main()
