"""Classify a WAV with the selected, framing-tagged BT3 model."""
import argparse
import json
from pathlib import Path
import sys
import warnings

import numpy as np
from scipy.io import wavfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from run import profile
from src import preprocessing as pre
from src.feature_extraction import mfcc
from src.visualization import load_hmms


def main():
    p=argparse.ArgumentParser()
    p.add_argument("wav",type=Path)
    p.add_argument("--profile",choices=("25ms","10ms"),default="25ms")
    a=p.parse_args()
    cfg,dir=profile(a.profile)
    lock=json.loads((dir/"results/locked.json").read_text())
    if lock["config"]!=cfg:
        raise ValueError("Cấu hình hiện tại lệch tệp khóa")
    path=dir/"models/D.npz"
    with np.load(path) as saved:
        if tuple(saved["frame_samples"])!=pre.framing(cfg) or saved["spec"].tolist()!=lock["spec"]:
            raise ValueError("Mô hình không khớp framing hoặc cấu hình khóa")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",wavfile.WavFileWarning)
        sr,pcm=wavfile.read(a.wav)
    if sr!=pre.FS or pcm.dtype!=np.int16 or pcm.ndim!=1:
        raise ValueError("Cần WAV mono PCM16 16 kHz")
    s=pre.segment(pcm/32768,frame_spec=pre.framing(cfg))
    x=mfcc(s,cfg,dimensions=lock["spec"][0])
    scores={k:float(m.score(x)) for k,m in load_hmms(path).items()}
    print(json.dumps(dict(label=max(scores,key=scores.get),frames=len(x),scores=scores),indent=2))

if __name__=="__main__":
    main()
