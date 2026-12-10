"""Audit discarded edge energy on Train without refitting any HMM."""
from pathlib import Path
import json
import sys

sys.path.insert(0,str(Path.cwd()))
from src.dataset import vocabulary, discover
from src.evaluation import csv_out
from src.preprocessing import segment, read_wav

root=Path(sys.argv[1]) if len(sys.argv)>1 else Path('../../Dataset_BT4')
cfg=json.loads(Path('config.json').read_text())
rows=[]
for rec in discover(root/'train',vocabulary(root/'TextLabels.docx')):
    s=segment(read_wav(rec.path,cfg['sample_rate']),cfg)
    active=s.energy_starts[s.energy>s.threshold]
    metrics={}
    for margin_ms in (0,50,100,150):
        margin=margin_ms*16
        a=max(0,int(active[0])-margin) if len(active) else 0
        b=min(len(s.x),int(active[-1])+cfg['energy_frame']+margin) if len(active) else len(s.x)
        covered=a+(b-a-cfg['frame_size'])//cfg['hop']*cfg['hop']+cfg['frame_size']
        skipped=(s.energy_starts+cfg['energy_frame']<=a)|(s.energy_starts>=covered)
        metrics[f'cut_energy_ratio_{margin_ms}ms']=s.energy[skipped].max(initial=0)/s.energy.max()
    rows.append(dict(file=rec.file,**metrics))
csv_out(Path('results/edge_margin_audit.csv'),rows)
for margin_ms in (0,50,100,150):
    x=[r[f'cut_energy_ratio_{margin_ms}ms'] for r in rows]
    print(margin_ms, sum(v>=.01 for v in x),max(x))


import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.visualization import save

margins=(0,50,100,150)
counts=[sum(r[f"cut_energy_ratio_{margin}ms"]>=.01 for r in rows) for margin in margins]
fig,axis=plt.subplots(figsize=(8,4),layout="constrained")
bars=axis.bar([str(x) for x in margins],counts,color=["#7196a1","#7196a1","#267282","#7196a1"])
axis.bar_label(bars,padding=3)
axis.set(xlabel="Đệm mỗi biên (ms)",ylabel="Số WAV Train",
         title="Khung ngoài vùng có STE ≥ 1% đỉnh của WAV")
save(fig,Path("outputs/01_preprocessing/edge_margin_audit"))
