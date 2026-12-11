"""Append the four supplementary areas without changing historical content."""
import base64
import hashlib
import json
from pathlib import Path

from PIL import Image

from build_excalidraw import element

ROOT=Path(__file__).resolve().parents[1]
PHASES=(("speaker_I_analysis","Speaker I · Chẩn đoán"),
        ("extended_states","Lưới mở rộng · 3–10 state"),
        ("em_iteration_study","EM · 45 và 100 vòng"),
        ("selection","So sánh mô hình trước và sau"))
PREFIX="bt4-extension/"


def main():
    path=ROOT/"BT4_Experiments.excalidraw"
    original=path.read_bytes()
    scene=json.loads(original)
    elements=scene["elements"]
    old_ids={e["fileId"] for e in elements if e["type"]=="image" and e.get("customData",{}).get("section","").startswith(PREFIX)}
    elements[:]=[e for e in elements if not e.get("customData",{}).get("section","").startswith(PREFIX)]
    historical={e["fileId"] for e in elements if e["type"]=="image"}
    for file_id in old_ids-historical:
        scene["files"].pop(file_id,None)
    x=max(e["x"]+e["width"] for e in elements)+180
    width=980
    new=[]
    for folder,title in PHASES:
        section=PREFIX+folder
        header=element("text",section,x,65,width,56,len(elements))
        header.update(text=title,rawText=title,originalText=title,fontSize=38,fontFamily=2,
                      textAlign="left",verticalAlign="top",containerId=None,autoResize=True,lineHeight=1.2,
                      customData={"section":section})
        elements.append(header)
        y=150
        photos=sorted((ROOT/"experiments"/folder/"figures").glob("*.png"))
        assert photos
        for photo in photos:
            source=photo.relative_to(ROOT).as_posix()
            blob=photo.read_bytes()
            digest=hashlib.sha256(blob).hexdigest()
            with Image.open(photo) as image:
                h=width*image.height/image.width
                image.verify()
            node=element("image",PREFIX+source,x,y,width,h,len(elements))
            node.update(fileId=digest,status="saved",scale=[1,1],crop=None,customData={"section":section})
            elements.append(node)
            scene["files"].setdefault(digest,dict(id=digest,mimeType="image/png",
                dataURL="data:image/png;base64,"+base64.b64encode(blob).decode(),
                created=1,lastRetrieved=1))
            new.append(dict(stage=folder,path=source,sha256=digest))
            y+=h+46
        x+=width+160
    assert len(elements)==len({e["id"] for e in elements})
    if path.read_bytes()!=original:
        raise ValueError("Canvas vừa có thay đổi")
    temp=path.with_suffix(".pending")
    temp.write_text(json.dumps(scene,ensure_ascii=False,separators=(",",":"))+"\n")
    temp.replace(path)
    (ROOT/"experiments/extension_canvas_manifest.json").write_text(json.dumps(new,indent=2)+"\n")
    print(f"Added {len(new)} supplementary figures")


if __name__=="__main__":
    main()
