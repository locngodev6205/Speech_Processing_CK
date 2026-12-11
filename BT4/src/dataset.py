"""Official VC mapping and audit of raw WAVs."""
from collections import Counter
import csv
from dataclasses import dataclass
import hashlib
from pathlib import Path
import re
import unicodedata
import wave
from xml.etree import ElementTree
from zipfile import ZipFile

CODE = re.compile(r"VC\d{3}", re.I)
NAME = re.compile(r"([A-Z]+)[_-]?(?:VC)?(\d{2,3})", re.I)


@dataclass(frozen=True)
class Recording:
    path: Path
    file: str
    speaker: str
    code: str


def vocabulary(path):
    if path.suffix.lower() == ".docx":
        with ZipFile(path) as source:
            xml = ElementTree.fromstring(source.read("word/document.xml"))
        fields = ["".join(t.text or "" for t in p.findall(".//{*}t")).strip()
                  for p in xml.findall(".//{*}p")]
        fields = [f for f in fields if f]
    else:
        raw = path.read_bytes()
        encoding = "utf-16" if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
        fields = [s.strip() for row in csv.reader(raw.decode(encoding).splitlines())
                  for s in row if s.strip()]
    if len(fields) % 2 or any(not CODE.fullmatch(x) for x in fields[::2]):
        raise ValueError(f"TextLabels không đúng cặp mã VC / từ: {path.name}")
    words = {k.upper(): unicodedata.normalize("NFC", v) for k, v in zip(fields[::2], fields[1::2])}
    if len(words) != len(fields)//2 or len(set(words.values())) != len(words):
        raise ValueError("TextLabels có mã hoặc từ trùng")
    return dict(sorted(words.items()))


def discover(root, words, *, infer_labels=True):
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() != ".wav":
            continue
        match = NAME.fullmatch(path.stem)
        speaker = path.parent.name.upper() if path.parent != root else ""
        code = ""
        if match:
            prefix, number = match.groups()
            speaker = prefix.upper() if prefix.upper() != "VC" else speaker
            candidate = f"VC{int(number):03d}"
            if infer_labels and candidate in words:
                code = candidate
        elif CODE.fullmatch(path.stem) and infer_labels and path.stem.upper() in words:
            code = path.stem.upper()
        yield Recording(path, path.relative_to(root).as_posix(), speaker, code)


def audit(records):
    manifest, issues, hashes = [], [], {}
    keys = Counter((r.speaker, r.code) for r in records)
    for r in records:
        try:
            with wave.open(str(r.path), "rb") as w:
                rate, channels, bits, samples = w.getframerate(), w.getnchannels(), w.getsampwidth()*8, w.getnframes()
                pcm = w.readframes(samples)
            if not samples or len(pcm) != samples * channels * bits//8:
                raise ValueError("WAV rỗng hoặc thiếu mẫu")
            digest = hashlib.sha256(r.path.read_bytes()).hexdigest()
            pcm_hash = hashlib.sha256(pcm).hexdigest()
            if pcm_hash in hashes:
                issues.append(dict(file=r.file, issue="PCM trùng", other=hashes[pcm_hash]))
            hashes[pcm_hash] = r.file
            if keys[r.speaker, r.code] > 1:
                issues.append(dict(file=r.file, issue="trùng speaker/mã từ"))
            if not r.code:
                issues.append(dict(file=r.file, issue="thiếu ánh xạ nhãn"))
            if r.path.parent.name in "ABCDEFGHIJKLMNOPQRST" and r.path.parent.name != r.speaker:
                issues.append(dict(file=r.file, issue="mã speaker lệch thư mục"))
            manifest.append(dict(file=r.file, speaker=r.speaker, code=r.code,
                                 sample_rate=rate, channels=channels, bits=bits, samples=samples,
                                 duration_s=samples/rate, sha256=digest))
        except (OSError, EOFError, ValueError, wave.Error) as exc:
            issues.append(dict(file=r.file, issue=str(exc)))
    return manifest, issues
