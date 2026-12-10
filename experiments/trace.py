"""Trace the same held-out training WAV through every independent feature change."""
import json
import numpy as np
from matplotlib.figure import Figure
from threadpoolctl import threadpool_limits

from BT2.baseline import TRAIN_DIRECTORY
from speech_processing.templates import VOWELS
from .run import DATA, FOLDS, OUT, configurations, load_split, read_rows, train_model, write_rows


def trace(data, out):
    names = ["08MLD/u.wav","06FTB/u.wav"]
    speakers = sorted(s for f in FOLDS for s in f)
    training = sorted(set(speakers)-set(FOLDS[0]))
    traces, curves = [], []
    figure = Figure(figsize=(10,5), layout="constrained")
    axes = figure.subplots(2,2,sharex=True,sharey="row")
    for variant in ("base","rms","logfft","scaled","power"):
        configs = configurations(variant,out)
        samples = load_split(data/TRAIN_DIRECTORY,speakers,variant,configs)
        rows = read_rows(out/variant/"validation.csv")
        for config in configs:
            feature, centers, scaler = train_model(samples,training,config,variant)
            for index,name in enumerate(names):
                row = next(r for r in rows if r["config"]==config and r["file"]==name)
                values = samples[name][0][feature]
                vector = values.mean(axis=0)
                if scaler is not None:
                    vector = scaler.transform(vector[None,:])[0]
                distances = np.array(json.loads(row["distances"])).reshape(5,-1).min(axis=1)
                ranks = np.argsort(distances,kind="stable")
                traces.append(dict(file=name,fold=1,config=config,variant=variant,
                                   start=row["start"],stop=row["stop"],middle_start=row["middle_start"],
                                   middle_stop=row["middle_stop"],frames=row["frames"],rms=row["rms"],
                                   dimension=len(vector), first4=json.dumps(vector[:4].tolist()),
                                   nearest=VOWELS[ranks[0]],second=VOWELS[ranks[1]],
                                   **dict(zip(VOWELS,distances,strict=True))))
                if config=="fft_512" and variant in ("base","logfft"):
                    ax = axes[int(variant=="logfft"),index]
                    for label,vec in (("WAV",vector),("/u/",centers[4,0]),("/i/",centers[2,0])):
                        ax.plot(np.fft.rfftfreq(512,1/16000),vec[:257],label=label,lw=1)
                        curves.append(dict(variant=variant,file=name,series=label,values=json.dumps(vec.tolist())))
                    ax.set_title(f"{name} · {variant} → /{row['pred']}/")
                    ax.set_ylabel("Biên độ FFT" if variant=="base" else "dB theo quy ước nhóm")
                    ax.legend(fontsize=8)
    for ax in axes[1]:
        ax.set_xlabel("Tần số (Hz)")
    figure.savefig(out/"logfft/comparison.png",dpi=145)
    write_rows(out/"logfft/example_vectors.csv",curves)
    write_rows(out/"trace_validation.csv",traces)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        trace(DATA,OUT)
