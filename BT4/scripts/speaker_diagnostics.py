"""Summarize acoustic proxies by Train speaker, joined to OOF outcomes."""
import csv
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path.cwd()))
from src.dataset import discover, vocabulary
from src.evaluation import csv_out
from src.preprocessing import read_wav, segment

root=Path(sys.argv[1]) if len(sys.argv)>1 else Path("../../Dataset_BT4")
config=json.loads(Path("config.json").read_text())
by_speaker={}
for r in discover(root/"train",vocabulary(root/"TextLabels.docx")):
    raw=read_wav(r.path,config["sample_rate"])
    s=segment(raw,config)
    a,b=s.bounds
    inside=s.x[a:b]
    outside=np.concatenate((s.x[:a],s.x[b:]))
    rms=float(np.sqrt(np.mean(inside**2)))
    edge_rms=float(np.sqrt(np.mean(outside**2))) if len(outside) else 0.0
    db=20*np.log10(max(rms,1e-12)/max(edge_rms,1e-12))
    by_speaker.setdefault(r.speaker,[]).append([len(inside)/16,rms,db,np.mean(abs(raw)>=.999)])
with Path("results/validation_accuracy_by_speaker.csv").open(encoding="utf-8-sig") as handle:
    accuracy={r["speaker"]:int(r["correct"])/int(r["total"]) for r in csv.DictReader(handle)}
columns=("duration_ms","in_region_rms","region_to_edge_rms_db","near_clip_fraction")
rows=[dict(speaker=s,accuracy=accuracy[s],**dict(zip(columns,np.median(x,axis=0))))
      for s,x in sorted(by_speaker.items())]
csv_out(Path("results/speaker_acoustic_diagnostics.csv"),rows)
for r in sorted(rows,key=lambda x:x["accuracy"])[:3]:
    print(r)
