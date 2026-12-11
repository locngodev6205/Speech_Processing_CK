"""Append technical evidence as embedded images, keeping historical elements."""
import base64,hashlib,json,sys
from pathlib import Path
from PIL import Image
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/'scripts'))
from build_excalidraw import element
path=root/'BT4_Experiments.excalidraw'
scene=json.loads(path.read_bytes())
prefix='bt4-technical/'
elements=scene['elements']
if any(e.get('customData',{}).get('group','').startswith(prefix) for e in elements):
    raise SystemExit('Technical area is already present')
x=max(e['x']+e['width'] for e in elements)+210
for folder in sorted((root/'presentation_assets').glob('[0-9][0-9]_*')):
    photos=sorted(folder.glob('*.png'))
    if not photos:continue
    key=prefix+folder.name
    label=folder.name.replace('_',' ')
    h=element('text',key,x,65,850,55,len(elements))
    h.update(text=label,rawText=label,originalText=label,fontSize=36,fontFamily=2,
             textAlign='left',verticalAlign='top',containerId=None,autoResize=True,lineHeight=1.2,
             customData={'group':key})
    elements.append(h)
    y=145
    for photo in photos:
        blob=photo.read_bytes()
        digest=hashlib.sha256(blob).hexdigest()
        with Image.open(photo) as im:
            height=840*im.height/im.width
            im.verify()
        e=element('image',key+'/'+photo.name,x,y,840,height,len(elements))
        e.update(fileId=digest,status='saved',scale=[1,1],crop=None,customData={'group':key})
        elements.append(e)
        scene['files'].setdefault(digest,dict(id=digest,mimeType='image/png',
                     dataURL='data:image/png;base64,'+base64.b64encode(blob).decode(),created=1,lastRetrieved=1))
        y+=height+28
    x+=970
assert len({e['id'] for e in elements})==len(elements)
pending=path.with_suffix('.pending')
pending.write_text(json.dumps(scene,ensure_ascii=False,separators=(',',':'))+'\n')
pending.replace(path)
