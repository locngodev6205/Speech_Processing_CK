"""Export a common prediction and metric format for CV, mock and official Test."""
import csv
import json
from collections import Counter

import numpy as np


def csv_out(path, records, columns=None):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns or list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def dump(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+"\n")


def prediction_rows(records, words, matrix):
    codes = list(words)
    for record, score in zip(records, matrix):
        best, second = np.argsort(-score, kind="stable")[:2]
        predicted = codes[best]
        yield dict(file=record.file, speaker=record.speaker, true_code=record.code,
                   true_word=words.get(record.code,""), predicted_code=predicted,
                   predicted_word=words[predicted],
                   correct=record.code==predicted if record.code else "",
                   best=float(score[best]), second=float(score[second]),
                   margin=float(score[best]-score[second]))


def report(out, prefix, rows, words, matrix=None, issues=()):
    codes = list(words)
    columns = ["file","speaker","true_code","true_word","predicted_code","predicted_word",
               "correct","best","second","margin"]
    csv_out(out/f"{prefix}_predictions.csv", rows, columns)
    bad = [r for r in rows if r["correct"] is False]
    csv_out(out/f"{prefix}_errors.csv", bad, columns)
    labels = [r for r in rows if r["true_code"]]
    metrics = dict(files=len(rows)+len(issues), scored=len(rows), labeled=len(labels),
                   correct=len(labels)-len(bad), issues=list(issues),
                   accuracy=(len(labels)-len(bad))/len(labels) if labels else None)
    dump(out/f"{prefix}_metrics.json", metrics)
    if matrix is not None:
        csv_out(out/f"{prefix}_scores.csv", [
            dict(file=r["file"], **dict(zip(codes, s))) for r,s in zip(rows,matrix)],
            ["file",*codes])
    if labels:
        counts = Counter((r["true_code"],r["predicted_code"]) for r in labels)
        confusion = [[counts[a,b] for b in codes] for a in codes]
        csv_out(out/f"{prefix}_confusion.csv",
                [dict(true=a, **dict(zip(codes,row))) for a,row in zip(codes,confusion)])
        csv_out(out/("accuracy_by_word.csv" if prefix=="test" else f"{prefix}_accuracy_by_word.csv"), [
            dict(code=a,word=words[a],correct=row[i],total=sum(row),
                 accuracy=row[i]/sum(row) if sum(row) else "")
            for i,(a,row) in enumerate(zip(codes,confusion))])
        speakers = sorted({r["speaker"] for r in labels})
        csv_out(out/f"{prefix}_accuracy_by_speaker.csv", [
            dict(speaker=s, correct=sum(r["correct"] for r in labels if r["speaker"]==s),
                 total=sum(r["speaker"]==s for r in labels)) for s in speakers])
        from .visualization import confusion_plot
        confusion_plot(out/f"{prefix}_confusion", confusion, codes, prefix)
    return metrics
