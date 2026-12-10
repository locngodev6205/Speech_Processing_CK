"""Refit the frozen configurations and export paired outcomes and teaching examples."""
import argparse
import json
from pathlib import Path

from matplotlib.figure import Figure
import numpy as np
from sklearn.cluster import kmeans_plusplus
from threadpoolctl import threadpool_limits

from BT2.baseline import TRAIN_DIRECTORY
from speech_processing.evaluate import TEST_DIRECTORY
from speech_processing.mfcc import extract_mfcc_sequence
from speech_processing.templates import VOWELS
from .run import BASE, DATA, FOLDS, OUT, load_split, predict, read_rows, train_model, write_json, write_rows
from .select import paired


def plot_kmeans(train, centers, out):
    figure = Figure(figsize=(9,4), layout="constrained")
    projection, curve = figure.subplots(1,2)
    iterations = []
    for i, vowel in enumerate(VOWELS):
        frames = np.concatenate([values["mfcc"] for name,(values,_,_) in train.items()
                                 if Path(name).stem == vowel])
        color = f"C{i}"
        projection.scatter(frames[:,1], frames[:,2], s=5, alpha=.24, color=color,label=vowel)
        projection.scatter(centers[i,:,1],centers[i,:,2],s=65,color=color,marker="X",edgecolor="black")
        initial, _ = kmeans_plusplus(frames, len(centers[i]), random_state=42)
        current = initial
        history = []
        for step in range(301):
            sq = ((frames[:,None,:]-current[None,:,:])**2).sum(axis=2)
            labels = sq.argmin(axis=1)
            history.append(float(sq.min(axis=1).sum()))
            updated = np.stack([frames[labels==j].mean(axis=0) if (labels==j).any() else current[j]
                                for j in range(len(current))])
            if np.array_equal(current,updated):
                break
            current = updated
        if np.any(np.diff(history)>1e-7):
            raise ValueError("SSE increased")
        curve.plot(range(len(history)),history,color=color,marker=".",label=vowel)
        iterations.extend(dict(vowel=vowel, iteration=s, sse=e) for s,e in enumerate(history))
    projection.set(xlabel="c1",ylabel="c2",title="Khung train và tâm mô hình (X)")
    curve.set(xlabel="Số lần cập nhật tâm",ylabel="SSE trong 13 chiều",title="Lloyd · một khởi tạo minh họa, seed 42")
    projection.legend(ncols=5,fontsize=8)
    figure.suptitle(f"K-means · K={centers.shape[1]} · MFCC của ⅓ giữa (RMS theo cấu hình khóa)")
    figure.savefig(out / "kmeans_geometry.png",dpi=155)
    write_rows(out / "lloyd_sse.csv",iterations)


def test(data, out, reference):
    lock = json.loads((out / "selection.json").read_text())
    train_speakers = sorted(s for group in FOLDS for s in group)
    test_dir = data / TEST_DIRECTORY
    test_speakers = sorted(p.name for p in test_dir.iterdir() if p.is_dir())
    if len(test_speakers)!=14 or set(test_speakers)&set(train_speakers):
        raise ValueError("Unexpected official speaker split")
    folder = out / "final"
    folder.mkdir(parents=True, exist_ok=True)
    original = read_rows(reference / "predictions.csv")
    if len(original)!=560 or len({(r["configuration"],r["file"]) for r in original}) !=560:
        raise ValueError("Incomplete reference predictions")
    official = {(r["configuration"],r["file"]):r for r in original}
    by_variant = {"base":list(BASE)}
    for choice in lock.values():
        configs = by_variant.setdefault(choice["variant"],[])
        if choice["config"] not in configs:
            configs.append(choice["config"])
    all_rows, outcomes, traces = {}, [], []
    trace_name = "32MTP/u.wav"
    for variant, configs in by_variant.items():
        train = load_split(data/TRAIN_DIRECTORY, train_speakers, variant,configs)
        test_set = load_split(test_dir, test_speakers,variant,configs)
        for config in configs:
            model = train_model(train,train_speakers,config,variant)
            rows = predict(test_set,test_speakers,model,config,variant,"test",0)
            all_rows[variant,config] = rows
            if variant=="base":
                for row in rows:
                    ref = official[config,row["file"]]
                    if ref["predicted_label"] != row["pred"] or ref["true_label"] != row["true"]:
                        raise ValueError(f"Reference mismatch {row['file']} {config}")
                    if row["pred"] and not np.isclose(min(json.loads(row["distances"])),float(ref["distance"])):
                        raise ValueError("Reference distances differ")
            if (variant,config)==(lock["kmeans"]["variant"],lock["kmeans"]["config"]):
                plot_kmeans(train,model[1],folder)
            feature, centers, scaler = model
            raw = test_set[trace_name][0][feature]
            vector = raw.mean(axis=0)
            if scaler is not None:
                vector = scaler.transform(vector[None,:])[0]
            row = next(r for r in rows if r["file"]==trace_name)
            traces.append(dict(**row, vector=vector.tolist(), first_feature=raw[0].tolist(),
                               first_feature_type="mean spectrum" if feature.startswith("fft_") else "first frame"))
    scores = []
    for family, choice in lock.items():
        config, variant = choice["config"],choice["variant"]
        pairs = paired(all_rows["base",config],all_rows[variant,config])
        fixed=lost=0
        for a,b in pairs:
            change = int(b["correct"])-int(a["correct"])
            fixed += change==1
            lost += change==-1
            outcomes.append(dict(family=family, config=config, variant=variant, file=a["file"],true=a["true"],
                                 baseline=a["pred"],selected=b["pred"], change=change))
        scores.append(dict(family=family, config=config, variant=variant, total=len(pairs),
                           original=sum(a["correct"] for a,b in pairs), selected=sum(b["correct"] for a,b in pairs),
                           fixed=fixed,lost=lost))
    write_rows(folder/"predictions.csv",[r for group in all_rows.values() for r in group])
    write_rows(folder/"paired.csv",outcomes)
    write_rows(folder/"scores.csv",scores)
    write_json(folder/"trace_32MTP_u.json",traces)
    path = data/TRAIN_DIRECTORY/"04MHB/i.wav"
    for mode, expected in (("middle",10),("vowel",35)):
        seq = extract_mfcc_sequence(path,region=mode)
        if seq.shape != (expected,13) or not np.isfinite(seq).all():
            raise ValueError("BT3 MFCC interface mismatch")
    for row in scores:
        print(row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=DATA)
    parser.add_argument("--output",type=Path,default=OUT)
    parser.add_argument("--reference",type=Path,default=Path("results"))
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        test(args.data,args.output,args.reference)
