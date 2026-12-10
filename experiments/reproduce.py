"""Run the complete experiment in a fresh directory and verify the archived evidence."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from threadpoolctl import threadpool_limits
from .audit import audit
from .final import test
from .run import DATA, OUT, read_rows, validation
from .select import select
from .trace import trace


def check_table(actual, expected):
    a,b = read_rows(actual),read_rows(expected)
    if len(a)!=len(b) or list(a[0])!=list(b[0]):
        raise ValueError(f"Table shape differs: {actual.name}")
    for i,(left,right) in enumerate(zip(a,b,strict=True)):
        for k,v in left.items():
            ref = right[k]
            if v==ref:
                continue
            try:
                ok = np.allclose(np.asarray(json.loads(v),dtype=float),np.asarray(json.loads(ref),dtype=float),
                                 rtol=1e-8,atol=1e-8)
            except (ValueError,TypeError):
                ok = False
            if not ok:
                raise ValueError(f"{actual.name} row {i+1}, {k}: {v} != {ref}")


def reproduce(data, reference, output):
    output.mkdir(parents=True,exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("Use an empty directory for the independent run")
    # Independently execute the baseline CLI from the course submission.
    original = output / "course_baseline"
    subprocess.run([sys.executable,"-B","-X","utf8","-m","speech_processing.evaluate",
                    "--data",str(data),"--output",str(original)],check=True,
                   env=dict(os.environ,OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1"))
    for name in ("predictions","accuracy","confusion_fft","confusion_kmeans","best_configurations"):
        check_table(original/f"{name}.csv",reference.parent/f"{name}.csv")
    for name,correct in (("fft",56),("kmeans",65)):
        rows = read_rows(original/f"confusion_{name}.csv")
        matrix = np.array([[int(row[k]) for k in "aeiou"] for row in rows])
        if matrix.shape!=(5,5) or matrix.sum()!=70 or matrix.trace()!=correct:
            raise ValueError(f"Invalid confusion matrix {name}")
    with threadpool_limits(limits=1):
        validation(data,output,"base")
        audit(data,output)
        for variant in ("rms","logfft","scaled","power"):
            validation(data,output,variant)
        select(output)
        test(data,output,original)
        trace(data,output)
    tables = [p for p in output.rglob("*.csv") if original not in p.parents]
    for p in tables:
        check_table(p,reference/p.relative_to(output))
    for rel in ("base/k_lock.json","selection.json"):
        if json.loads((output/rel).read_text()) != json.loads((reference/rel).read_text()):
            raise ValueError(f"Lock differs: {rel}")
    for row in read_rows(output/"final/scores.csv"):
        if int(row["selected"])-int(row["original"]) != int(row["fixed"])-int(row["lost"]):
            raise ValueError("Inconsistent paired scores")
    print(f"Verified 560 course predictions, both matrices, both locks and {len(tables)} experiment tables.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=DATA)
    parser.add_argument("--reference",type=Path,default=OUT)
    parser.add_argument("--output",type=Path)
    args = parser.parse_args()
    if args.output:
        reproduce(args.data,args.reference,args.output)
    else:
        with tempfile.TemporaryDirectory(prefix="bt12_replay_") as tmp:
            reproduce(args.data,args.reference,Path(tmp))
