"""Group the original PNGs into an Excalidraw scene. All attachments are embedded."""
import argparse
import base64
import hashlib
import json
from pathlib import Path

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
PHASES = (
    ("00_baseline_bt1", "00  Baseline BT1"),
    ("01_fft_to_mfcc", "01  FFT → MFCC"),
    ("02_mean_to_hmm", "02  Mean → HMM"),
    ("03_euclidean_to_log_likelihood", "03  Euclidean → Log-likelihood"),
    ("04_delta_delta_delta", "04  Delta và Delta-Delta"),
    ("05_hmm_hyperparameter_tuning", "05  Lưới siêu tham số HMM"),
    ("06_final_test", "06  Final Test"),
    ("07_summary", "07  Tổng hợp"),
)
WIDTH, GAP, PHASE_GAP = 830, 36, 168


def element(kind, name, x, y, w, h, index):
    ident = hashlib.sha256(name.encode()).hexdigest()[:20]
    return dict(id=ident, type=kind, x=x, y=y, width=w, height=h, angle=0,
                strokeColor="#18324a", backgroundColor="transparent", fillStyle="solid",
                strokeWidth=1, strokeStyle="solid", roughness=0, opacity=100, groupIds=[],
                frameId=None, roundness=None, seed=index+1, version=1, versionNonce=index+1,
                isDeleted=False, boundElements=[], updated=1, link=None, locked=False)


def generate(root=ROOT):
    elements, files, manifest, blanks = [], {}, [], []
    x = 80
    for folder, title in PHASES:
        originals = sorted((root / "outputs" / folder).rglob("*.png"))
        assets = []
        for path in originals:
            blob = path.read_bytes()
            digest = hashlib.sha256(blob).hexdigest()
            if digest in files:
                blanks.append(dict(path=path.relative_to(root).as_posix(), same_as=digest))
                continue
            with Image.open(path) as im:
                w, h = im.size
                im.verify()
            assets.append((path.relative_to(root).as_posix(), digest, w, h))
            b64 = base64.b64encode(blob).decode("ascii")
            files[digest] = dict(id=digest, mimeType="image/png", dataURL="data:image/png;base64,"+b64,
                                 created=1, lastRetrieved=1)
        if not assets:
            raise ValueError(f"Giai đoạn chưa có hình mới: {folder}")
        header = element("text", folder, x, 65, WIDTH, 59, len(elements))
        header.update(text=title, originalText=title, rawText=title, fontSize=50, fontFamily=2,
                      textAlign="left", verticalAlign="top", containerId=None, autoResize=True, lineHeight=1.2)
        elements.append(header)
        ncols = 2 if len(assets) > 5 else 1
        top = 152
        for i in range(0,len(assets),ncols):
            row = assets[i:i+ncols]
            heights=[]
            for j,(source,digest,w,h) in enumerate(row):
                left = x + j*(WIDTH+GAP)
                height = WIDTH*h/w
                node = element("image", source, left, top, WIDTH, height, len(elements))
                node.update(fileId=digest, status="saved", scale=[1,1], crop=None)
                elements.append(node)
                manifest.append(dict(stage=folder,path=source,sha256=digest,x=left,y=top,width=WIDTH,height=height,
                                     original_width=w,original_height=h))
                heights.append(height)
            top+=max(heights)+GAP
        x += ncols * WIDTH + (ncols-1)*GAP + PHASE_GAP
    validate(root, elements, files, manifest, blanks)
    scene = dict(type="excalidraw", version=2, source="https://excalidraw.com",
                 elements=elements, appState=dict(viewBackgroundColor="#ffffff", gridSize=None,
                 zoom={"value":.48}, scrollX=0, scrollY=0), files=files)
    target = root/"BT3_Experiments.excalidraw"
    target.write_text(json.dumps(scene,ensure_ascii=False,separators=(",",":"))+"\n")
    (root/"results/excalidraw_manifest.json").write_text(
        json.dumps(dict(images=manifest, duplicates_removed=blanks, count=len(manifest)),
                   ensure_ascii=False,indent=2)+"\n")
    return target


def validate(root, elements, files, manifest, blanks):
    images=[e for e in elements if e["type"]=="image"]
    all_png=sum(len(list((root/"outputs"/p).rglob("*.png"))) for p,_ in PHASES)
    if len(files)!=len(images) or len(manifest)!=len(images) or len(images)+len(blanks)!=all_png:
        raise ValueError("Số hình nhúng không khớp")
    for i,(e,row) in enumerate(zip(images, manifest)):
        blob=base64.b64decode(files[e["fileId"]]["dataURL"].split(",",1)[1],validate=True)
        if hashlib.sha256(blob).hexdigest()!=row["sha256"] or blob!=(root/row["path"]).read_bytes():
            raise ValueError(f"Sai dữ liệu nhúng: {row['path']}")
        if abs(e["width"]/e["height"]-row["original_width"]/row["original_height"])>1e-10:
            raise ValueError(f"Sai tỷ lệ hình: {row['path']}")
        for f in images[:i]:
            if (max(e["x"],f["x"])<min(e["x"]+e["width"],f["x"]+f["width"]) and
                max(e["y"],f["y"])<min(e["y"]+e["height"],f["y"]+f["height"])):
                raise ValueError("Các hình đè lên nhau")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=ROOT)
    print(generate(parser.parse_args().root))
