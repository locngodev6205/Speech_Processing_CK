"""Build a standalone Excalidraw with the original PNG and animated GIF bytes."""
import base64
import hashlib
import json

from PIL import Image

from study import ROOT, RESULTS
from scripts.generate_excalidraw import element

SECTIONS = (
    ("01_log_mel","01  Log-Mel đầu vào"),
    ("02_cosine_bases","02  26 hàm cosine"),
    ("03_coefficients","03  Tính hệ số DCT"),
    ("04_matrix","04  Ma trận DCT"),
    ("05_idct_components","05  Đóng góp từng hệ số"),
    ("06_reconstruction","06  Tái tạo 1–26 hệ số"),
    ("07_cut_vs_dct","07  Cắt Log-Mel và DCT"),
    ("08_pca_and_dct","08  PCA và DCT"),
    ("09_correlation","09  Tương quan trên Train"),
    ("10_hmm_control","10  Đối chứng HMM"),
)


def generate():
    elements, files, images, sections = [], {}, [], []
    w = 650
    gap = 35
    block_width = 2*w+gap
    start_y = 80
    for row in range(2):
        bottom = start_y
        for col, (folder,name) in enumerate(SECTIONS[row*5:row*5+5]):
            paths = sorted(p for p in (ROOT/"outputs"/folder).iterdir() if p.suffix in (".png",".gif"))
            assert paths
            x = 80 + col*(block_width+150)
            top = start_y+85
            e=element("text",folder,x,start_y,block_width,55,len(elements))
            e["id"]=f"dctHdr{row*5+col:02}"
            e.update(text=name,originalText=name,rawText=name,fontSize=46,fontFamily=2,
                     textAlign="left",verticalAlign="top",containerId=None,autoResize=True,lineHeight=1.2)
            elements.append(e)
            sections.append(dict(stage=folder,title=name,x=x,y=start_y,image_count=len(paths)))
            ncols=2 if len(paths)>2 else 1
            for i in range(0,len(paths),ncols):
                tallest=0
                for j,p in enumerate(paths[i:i+ncols]):
                    raw=p.read_bytes()
                    digest=hashlib.sha256(raw).hexdigest()
                    with Image.open(p) as img:
                        iw,ih=img.size
                        frame_count=img.n_frames if getattr(img,"is_animated",False) else 1
                        img.verify()
                    mime="image/gif" if p.suffix==".gif" else "image/png"
                    files[digest]=dict(id=digest,mimeType=mime,
                                      dataURL=f"data:{mime};base64,"+base64.b64encode(raw).decode("ascii"),
                                      created=1,lastRetrieved=1)
                    width=block_width if ncols==1 else w
                    height=width*ih/iw
                    left=x+j*(w+gap)
                    relative=p.relative_to(ROOT).as_posix()
                    e=element("image",relative,left,top,width,height,len(elements))
                    e.update(fileId=digest,status="saved",scale=[1,1],crop=None)
                    elements.append(e)
                    images.append(dict(path=relative,id=e["id"],digest=digest,width=iw,height=ih,frames=frame_count))
                    tallest=max(tallest,height)
                top+=tallest+gap
            bottom=max(bottom,top)
        start_y=bottom+180
    for i,e in enumerate(elements):
        if e["type"]!="image":
            continue
        for a in elements[:i]:
            assert (max(a["x"],e["x"])>=min(a["x"]+a["width"],e["x"]+e["width"])
                    or max(a["y"],e["y"])>=min(a["y"]+a["height"],e["y"]+e["height"]))
    assert len(files)==len(images)
    assert len(images)==sum(1 for p in (ROOT/"outputs").rglob("*") if p.suffix in (".gif",".png"))
    for i in images:
        decoded=base64.b64decode(files[i["digest"]]["dataURL"].split(",",1)[1],validate=True)
        assert decoded==(ROOT/i["path"]).read_bytes()
    assert sum(i["frames"]==26 for i in images)==1
    scene=dict(type="excalidraw",version=2,source="https://excalidraw.com",
               elements=elements,files=files,
               appState=dict(viewBackgroundColor="#ffffff",gridSize=None,zoom={"value":.44},scrollX=0,scrollY=0))
    target=ROOT/"DCT_Study.excalidraw"
    target.write_text(json.dumps(scene,ensure_ascii=False,separators=(",",":"))+"\n")
    (RESULTS/"canvas_manifest.json").write_text(json.dumps(dict(images=images,sections=sections),
                                                           ensure_ascii=False,indent=2)+"\n")
    return target


if __name__=="__main__":
    generate()
