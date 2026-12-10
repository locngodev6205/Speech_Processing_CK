"""Append the lecturer figures to an existing editable BT3 canvas once."""
import base64
from hashlib import sha256
import json
from pathlib import Path

from PIL import Image
from generate_excalidraw import element

ROOT = Path(__file__).resolve().parents[1]
PANELS = (
    ("09_gmm_convergence", "09  Gaussian của từng state qua EM",
     ("01_em_snapshots_a", "01_em_snapshots_i", "01_em_snapshots_u",
      "02_mean_trajectories", "03_log_likelihood_and_stability", "04_parameter_changes")),
    ("10_vowel_distributions", "10  Năm nguyên âm trên c1–c2",
     ("01_mfcc_c1_c2", "03_all_vowels_same_axes", *[f"02_viterbi_states_{v}" for v in "aeiou"])),
)


def add(root=ROOT):
    target=root/"BT3_Experiments.excalidraw"
    old=target.read_bytes()
    scene=json.loads(old)
    elements=scene["elements"]
    x=max(e["x"]+e["width"]+(e["height"] if e.get("angle") else 0)
          for e in elements if not e.get("isDeleted"))+220
    for section,title,names in PANELS:
        if any(e.get("text")==title and not e.get("isDeleted") for e in elements):
            continue
        header=element("text",section,x,65,2000,54,len(elements))
        header.update(text=title,originalText=title,rawText=title,fontSize=44,fontFamily=2,
                      textAlign="left",verticalAlign="top",containerId=None,autoResize=True,lineHeight=1.2)
        elements.append(header)
        y=150
        for i in range(0,len(names),2):
            heights=[]
            for j,name in enumerate(names[i:i+2]):
                p=root/"outputs"/section/f"{name}.png"
                raw=p.read_bytes()
                digest=sha256(raw).hexdigest()
                with Image.open(p) as im:
                    height=970*im.height/im.width
                e=element("image",f"{section}/{name}",x+j*1010,y,970,height,len(elements))
                e.update(fileId=digest,status="saved",scale=[1,1],crop=None)
                elements.append(e)
                scene["files"][digest]=dict(id=digest,mimeType="image/png",
                    dataURL="data:image/png;base64,"+base64.b64encode(raw).decode("ascii"),created=1,lastRetrieved=1)
                heights.append(height)
            y+=max(heights)+40
        x+=2150
    assert len(elements)==len({e["id"] for e in elements})
    if target.read_bytes()!=old:
        raise RuntimeError("Canvas vừa được chỉnh sửa. Chạy lại trên bản mới.")
    temp=target.with_suffix(".pending")
    temp.write_text(json.dumps(scene,ensure_ascii=False,separators=(",",":"))+"\n")
    temp.replace(target)


if __name__=="__main__":
    add()
