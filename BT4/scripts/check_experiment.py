"""Check consistency of saved BT4 experiment artifacts. Run from BT4."""
from collections import Counter
import csv
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path.cwd()))
from src.recognition import load

results=Path('results')
def read_rows(path):
    with path.open(encoding='utf-8-sig') as s:
        return list(csv.DictReader(s))
folds={x["speaker"]:int(x["fold"]) for x in read_rows(results/'speaker_folds.csv')}
assert list(sorted(Counter(folds.values()).values()))==[4]*5
runs=[json.loads(p.read_text()) for p in (results/'cv_folds').glob('*.json')]
assert len(runs)==75
assert all(r.get('total')==208 and len(r['diagnostics'])==52 for r in runs)
assert all({folds[x['speaker']] for x in r['predictions']}=={r['fold']} for r in runs)
assert min(min(d['initialization_frames'])//r['mixtures'] for r in runs for d in r['diagnostics'].values())>=1
words=read_rows(results/'vocabulary.csv')
lock,models=load('models/final/words.npz')
assert list(models)==[x['code'] for x in words]
assert len(models)==52 and lock['config']['dimensions']==39
mock=read_rows(results/'mock_cli/test_predictions.csv')
expected=read_rows(results/'mock/mock_predictions.csv')
oof=next(r["predictions"] for r in runs
         if (r["states"],r["mixtures"],r["fold"])==(lock["states"],lock["mixtures"],1))
assert {r["file"]:r["predicted_code"] for r in oof}=={
    r["file"]:r["predicted_code"] for r in expected}
by_file={r['file']:r for r in mock}
assert len(mock)==len(expected)==208
for r in expected:
    x=by_file[r['file']]
    assert (x['true_code'],x['predicted_code'])==(r['true_code'],r['predicted_code'])
    np.testing.assert_allclose(float(x['best']),float(r['best']),atol=1e-6)
score=read_rows(results/'mock_cli/test_scores.csv')
assert len(score)==208 and len(score[0])==53
canvas=json.loads(Path('BT4_Experiments.excalidraw').read_text())
assert {e['fileId'] for e in canvas['elements'] if e['type']=='image'}==set(canvas['files'])
print('PASS 75 CV folds with 52 fits each, bundle, 208 Mock CLI outputs, canvas')
