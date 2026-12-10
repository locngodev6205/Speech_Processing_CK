"""Append the five framing comparison figures to the existing BT3 canvas."""
import base64
import hashlib
import json
from pathlib import Path
import sys

from PIL import Image

BASE = Path(__file__).resolve().parents[1]
ROOT = BASE.parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from generate_excalidraw import element


def main():
    target = ROOT / "BT3_Experiments.excalidraw"
    old = target.read_bytes()
    scene = json.loads(old)
    elements = scene["elements"]
    title = "11  Framing MFCC · 10 / 2,5 ms và 25 / 10 ms"
    if any(e.get("text") == title and not e.get("isDeleted") for e in elements):
        return
    x = max(e["x"] + e["width"] + (e["height"] if e.get("angle") else 0)
            for e in elements if not e.get("isDeleted")) + 220
    heading = element("text", "framing_comparison", x, 65, 2000, 54, len(elements))
    heading.update(text=title, originalText=title, rawText=title, fontSize=44,
                   fontFamily=2, textAlign="left", verticalAlign="top",
                   containerId=None, autoResize=True, lineHeight=1.2)
    elements.append(heading)
    panels = sorted((BASE / "figures").glob("0*.png"))
    assert len(panels) == 5
    y = 150
    for panel in panels:
        raw = panel.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        with Image.open(panel) as image:
            height = 1650 * image.height / image.width
        item = element("image", f"framing/{panel.stem}", x, y, 1650, height, len(elements))
        item.update(fileId=digest, status="saved", scale=[1, 1], crop=None)
        elements.append(item)
        scene["files"][digest] = dict(id=digest, mimeType="image/png",
            dataURL="data:image/png;base64," + base64.b64encode(raw).decode(),
            created=1, lastRetrieved=1)
        y += height + 55
    assert len({e["id"] for e in elements}) == len(elements)
    if target.read_bytes() != old:
        raise RuntimeError("Canvas vừa thay đổi")
    temp = target.with_suffix(".pending")
    temp.write_text(json.dumps(scene, ensure_ascii=False, separators=(",", ":")) + "\n")
    temp.replace(target)


if __name__ == "__main__":
    main()
