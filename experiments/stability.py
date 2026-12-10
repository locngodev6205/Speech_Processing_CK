"""Compare initializers on the original four training-speaker folds, with paired seeds."""
from collections import defaultdict

import matplotlib.pyplot as plt
from threadpoolctl import threadpool_limits

from BT2.baseline import TRAIN_DIRECTORY
from BT2.kmeans import fit_centers
from speech_processing.templates import VOWELS
from .run import DATA, OUT, FOLDS, load_split, predict, read_rows, write_rows

SEEDS = (*range(9), 42)
COUNTS = (2, 4)
INITIALIZERS = ("random", "k-means++")


def experiment():
    root = DATA / TRAIN_DIRECTORY
    speakers = sorted(s for group in FOLDS for s in group)
    if sorted(p.name for p in root.iterdir() if p.is_dir()) != speakers:
        raise ValueError("The training split differs from the fixed speaker folds")
    records = load_split(root, speakers, "base", ["mfcc_baseline"])
    for path, (_, _, error) in records.items():
        if error:
            raise ValueError(f"{path}: {error}")
    reference = {(r["config"], r["file"]): r["pred"] for r in read_rows(OUT / "base/validation.csv")}
    results = []
    scores = defaultdict(int)
    labels = defaultdict(set)
    for fold, held_out in enumerate(FOLDS, 1):
        train = sorted(set(speakers) - set(held_out))
        sequences = {v: [records[f"{s}/{v}.wav"][0]["mfcc"] for s in train] for v in VOWELS}
        for seed in SEEDS:
            for init in INITIALIZERS:
                models = fit_centers(sequences, COUNTS, init=init, seed=seed)
                for k, centers in models.items():
                    config = f"kmeans_{k}"
                    rows = predict(records, held_out, ("mfcc", centers, None), config, "base", "validation", fold)
                    for row in rows:
                        name, label = row["file"], row["pred"]
                        if seed == 42 and init == "k-means++" and label != reference[config, name]:
                            raise ValueError(f"Seed 42 differs from baseline for {config} {name}")
                        results.append(dict(seed=seed, init=init, k=k, fold=fold, file=name,
                                            true=row["true"], pred=label, correct=row["correct"]))
                        scores[seed, init, k] += row["correct"]
                        labels[init, k, name].add(label)
    folder = OUT / "stability"
    write_rows(folder / "predictions.csv", results)
    write_rows(folder / "scores.csv", [dict(seed=s, init=i, k=k, correct=n, total=len(records))
                                       for (s,i,k),n in sorted(scores.items())])
    summary = []
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(10.8,4.4), layout="constrained")
    for ax, init in zip(axes, INITIALIZERS):
        diff = [scores[s,init,2] - scores[s,init,4] for s in SEEDS]
        print(init, "K=2 wins/ties/losses:", sum(d>0 for d in diff), diff.count(0), sum(d<0 for d in diff))
        for k, offset, marker, color in ((2,-.12,"o","#007972"),(4,.12,"x","#ac4a21")):
            counts = [scores[s,init,k] for s in SEEDS]
            changed = sum(len(labels[init,k,path])>1 for path in records)
            summary.append(dict(init=init,k=k,min_correct=min(counts),max_correct=max(counts),
                                mean_correct=sum(counts)/len(SEEDS), unstable_wavs=changed))
            ax.scatter([i+offset for i in range(len(SEEDS))],counts,marker=marker,color=color,label=f"K={k}",s=48)
        ax.set_xticks(range(len(SEEDS)),SEEDS)
        ax.set(xlabel="Seed",title="Ngẫu nhiên" if init=="random" else "Greedy k-means++")
        ax.grid(axis="y",alpha=.2)
        ax.legend(ncols=2,loc="upper left")
    low,high=min(scores.values()),max(scores.values())
    axes[0].set(ylim=(low-1,high+2),ylabel="Số WAV đúng / 140")
    fig.suptitle("Cùng 28 người nói, thay cách khởi tạo tâm")
    fig.savefig(folder/"seed_scores.png",dpi=155)
    plt.close(fig)
    write_rows(folder/"summary.csv",summary)
    for row in summary:
        print(row)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        experiment()
