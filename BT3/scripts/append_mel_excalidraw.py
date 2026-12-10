"""Append generated charts while preserving every element already on the user's canvas."""
import base64
import hashlib
import json
from pathlib import Path

from PIL import Image

from .generate_excalidraw import element, WIDTH, GAP

TITLE = "08  Đối chứng phổ biên độ và công suất"
SECTION = "08_magnitude_vs_power"


def append_mel_excalidraw(root, out):
    path = root / "BT3_Experiments.excalidraw"
    initial = path.read_bytes()
    scene = json.loads(initial)
    generated_ids = set()
    manifest_path = out / "excalidraw_manifest.json"
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        generated_ids.update(previous["element_ids"])
        # Obsidian may replace the text element ID when serializing the drawing.
        first_image_id = previous["images"][0]["element_id"]
        old_x = next((e["x"] for e in scene["elements"] if e["id"] == first_image_id), None)
        generated_ids.update(e["id"] for e in scene["elements"]
                             if e["type"] == "text" and e.get("text") == TITLE and e["x"] == old_x)
    retained = [e for e in scene["elements"] if e["id"] not in generated_ids]
    retained_refs = {e.get("fileId") for e in retained}
    for old in scene["elements"]:
        if old["id"] in generated_ids and old.get("fileId") not in retained_refs:
            scene["files"].pop(old.get("fileId"), None)
    # Reserve extra horizontal room for any user-drawn rotated elements.
    x = max(e["x"]+e["width"]+(e["height"] if e.get("angle") else 0)
            for e in retained if not e.get("isDeleted")) + 230
    title = element("text",SECTION,x,65,WIDTH,60,len(retained))
    title.update(id="m0lSp083",text=TITLE,originalText=TITLE,rawText=TITLE,fontSize=46,fontFamily=2,
                 textAlign="left",verticalAlign="top",containerId=None,autoResize=True,lineHeight=1.2)
    new = [title]
    images = []
    top=152
    height=0
    for i,p in enumerate(sorted(out.glob("*.png"))):
        src=p.read_bytes()
        digest=hashlib.sha256(src).hexdigest()
        with Image.open(p) as image:
            w,h=image.size
            image.verify()
        if i and i%2 == 0:
            top += height + GAP
            height = 0
        h_display=WIDTH*h/w
        height=max(height,h_display)
        relative=p.relative_to(root).as_posix()
        e=element("image",relative,x+(i%2)*(WIDTH+GAP),top,WIDTH,h_display,len(retained)+len(new))
        e.update(fileId=digest,status="saved",scale=[1,1],crop=None)
        scene["files"][digest]=dict(id=digest,mimeType="image/png",dataURL="data:image/png;base64,"
                                   +base64.b64encode(src).decode("ascii"),created=1,lastRetrieved=1)
        new.append(e)
        images.append(dict(path=relative,sha256=digest,element_id=e["id"]))
    assert images and len(new)==len(list(out.glob("*.png")))+1
    scene["elements"]=retained+new
    assert len({e["id"] for e in scene["elements"]})==len(scene["elements"])
    staged=path.with_suffix(".pending")
    staged.write_text(json.dumps(scene,ensure_ascii=False,separators=(",",":"))+"\n")
    if path.read_bytes()!=initial:
        staged.unlink()
        raise RuntimeError("Canvas thay đổi trong lúc ghi. Chạy lại bước nhúng hình.")
    staged.replace(path)
    manifest_path.write_text(json.dumps(dict(element_ids=[e["id"] for e in new],images=images,
                                               preserved_elements=len(retained)),
                                        ensure_ascii=False,indent=2)+"\n")
