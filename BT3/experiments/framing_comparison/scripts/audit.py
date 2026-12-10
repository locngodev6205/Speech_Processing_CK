"""Export per-state initialization support and normalized EM histories."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    with path.open(encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def write(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    train = {r["file"]: r for r in read(ROOT / "frame_statistics.csv") if r["split"] == "Train"}
    support = []
    traces = []
    for ms, folder in ((10, "baseline_10ms_2_5ms"), (25, "proposed_25ms_10ms")):
        results = ROOT / folder / "results"
        folds = read(results / "folds.csv")
        for fold in range(1, 8):
            for vowel in "aeiou":
                counts = [int(train[r["file"]][f"frames_{ms}ms"]) for r in folds
                          if int(r["validation_fold"]) != fold and r["label"] == vowel]
                for states in (3, 4, 5):
                    for mixtures in (1, 2, 3):
                        for state in range(states):
                            pool = sum(n // states + (state < n % states) for n in counts)
                            support.append(dict(profile_ms=ms, fold=fold, vowel=vowel,
                                                states=states, mixtures=mixtures, state=state + 1,
                                                state_frames=pool,
                                                minimum_initial_mixture_frames=pool // mixtures))
        histories = json.loads((results / "final_em.json").read_text())
        for model, vowels in histories.items():
            for vowel, history in vowels.items():
                n = sum(int(r[f"frames_{ms}ms"]) for r in train.values() if r["vowel"] == vowel)
                for i, score in enumerate(history):
                    traces.append(dict(profile_ms=ms, model=model, vowel=vowel, iteration=i + 1,
                                       frames=n, log_likelihood=score, per_frame=score / n,
                                       improvement=score - history[i - 1] if i else ""))
    assert min(r["minimum_initial_mixture_frames"] for r in support) > 0
    write(ROOT / "initialization_audit.csv", support)
    write(ROOT / "log_likelihood_tracks.csv", traces)


if __name__ == "__main__":
    main()
