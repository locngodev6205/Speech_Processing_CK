"""Freeze winners from paired out-of-fold predictions before reading the official test."""
import argparse
import json

from .run import FOLDS, OUT, PROTOCOL, configurations, read_rows, write_json, write_rows
from pathlib import Path


def paired(base, trial):
    index = {r["file"]: r for r in base}
    if len(index) != len(base) or len(trial) != len(base) or {r["file"] for r in trial} != set(index):
        raise ValueError("Prediction keys differ or repeat")
    pairs = [(index[r["file"]], r) for r in trial]
    for a, b in pairs:
        if (a["true"],a["fold"],a["config"]) != (b["true"],b["fold"],b["config"]):
            raise ValueError(f"Inconsistent predictions at {a['file']}")
    return pairs


def select(out):
    priorities = PROTOCOL["candidate_priority"]
    baseline = read_rows(out / "base/validation.csv")
    counts = json.loads((out / "base/k_lock.json").read_text())
    by_family = dict(fft="fft_512", mfcc="mfcc_baseline", kmeans=f"kmeans_{counts['k']}", appendix="mfcc_baseline")
    locked, comparisons = {}, []
    for family, config in by_family.items():
        candidates = []
        for priority, variant in enumerate(priorities[family]):
            for cfg in configurations(variant, out):
                if cfg != config and not (family == "fft" and cfg.startswith("fft_")):
                    continue
                original = [r for r in baseline if r["config"] == cfg]
                alternative = [r for r in read_rows(out / variant / "validation.csv") if r["config"] == cfg]
                pairs = paired(original, alternative)
                gains = [sum(int(b["correct"])-int(a["correct"]) for a,b in pairs if int(a["fold"]) == i)
                         for i in range(1,len(FOLDS)+1)]
                total = sum(int(b["correct"]) for _,b in pairs)
                improved = sum(g>0 for g in gains)
                pp = 100*sum(gains)/len(pairs)
                eligible = pp >= PROTOCOL["minimum_gain_pp"] and improved >= PROTOCOL["minimum_improved_folds"]
                if eligible and cfg == config:
                    candidates.append((total, improved, -priority, variant))
                comparisons.append(dict(family=family, config=cfg, variant=variant, base_correct=total-sum(gains),
                    trial_correct=total, total=len(pairs), gain_pp=round(pp,4), folds_up=improved,
                    fold_deltas=" ".join(map(str,gains)), eligible=eligible, primary=cfg==config,
                    fixed=sum(a["correct"]=="0" and b["correct"]=="1" for a,b in pairs),
                    lost=sum(a["correct"]=="1" and b["correct"]=="0" for a,b in pairs),
                    u_to_i=sum(b["true"]=="u" and b["pred"]=="i" for _,b in pairs),
                    i_to_u=sum(b["true"]=="i" and b["pred"]=="u" for _,b in pairs)))
        locked[family] = dict(config=config, variant=max(candidates)[-1] if candidates else "base")
    write_rows(out / "validation_decisions.csv",comparisons)
    write_json(out / "selection.json",locked)
    print(locked)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=OUT)
    select(parser.parse_args().output)
