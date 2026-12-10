"""Các hàm tiền xử lý và FFT sao chép từ BT1 8e1846b để giữ phép đối chứng."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import warnings

import numpy as np
from scipy.io import wavfile

HERE = Path(__file__).resolve().parent
SPLITS = {"Train": "NguyenAmHuanLuyen-16k", "Test": "NguyenAmKiemThu-16k"}
LABELS = tuple("aeiou")
FS = 16000
LEGACY_FRAMING = (160, 40)

def framing(config):
    values = tuple(config.get(key, default) * FS / 1000 for key, default in
                   (("frame_size_ms", 10), ("frame_shift_ms", 2.5)))
    if any(not v.is_integer() or v < 1 for v in values) or values[1] > values[0]:
        raise ValueError("Frame/hop cần là số mẫu nguyên dương và hop ≤ frame")
    return tuple(map(int, values))

ENDPOINT_HOP = 160
RELATIVE_BASELINE_FRAME = 400
FFTS = (512, 1024, 2048)
ENDPOINT_FRAME = 480  # 30 ms, Time-domain lab §3, pp. 8–9.
ENDPOINT_WINDOW = np.hamming(ENDPOINT_FRAME)
METHOD = "lab_mean_energy"
BASELINE_DB = -20
BANDS = (0, 500, 1000, 2000, 4000, 8000)
@dataclass
class Recording:
    name: str
    speaker: str
    label: str
    signal: np.ndarray
    pcm_sha256: str


@dataclass
class Segment:
    x: np.ndarray
    starts: np.ndarray
    energy: np.ndarray
    threshold: float
    endpoint_frame: int
    active: np.ndarray
    bounds: tuple[int, int]
    thirds: tuple[int, int]
    frame_starts: np.ndarray
    frames: np.ndarray
    padded: int


def load_split(root, split):
    folder = root / SPLITS[split]
    records = []
    for path in sorted(p for p in folder.rglob("*") if p.suffix.lower() == ".wav"):
        name = path.relative_to(folder).as_posix()
        if len(Path(name).parts) != 2 or path.stem not in LABELS:
            raise ValueError(f"Nhãn hoặc cấu trúc WAV không hợp lệ: {name}")
        with warnings.catch_warnings():
            # Hai WAV chứa metadata phụ. SciPy vẫn đọc khung PCM.
            warnings.filterwarnings("ignore", message=r"Chunk \(non-data\) not understood, skipping it.",
                                    category=wavfile.WavFileWarning)
            fs, pcm = wavfile.read(path)
        if fs != FS or pcm.ndim != 1 or pcm.dtype != np.int16 or pcm.size < ENDPOINT_FRAME:
            raise ValueError(f"Cần WAV 16 kHz mono PCM16, tối thiểu {ENDPOINT_FRAME} mẫu: {name}")
        digest = hashlib.sha256(pcm.astype("<i2", copy=False).tobytes()).hexdigest()
        records.append(Recording(name, path.parent.name, path.stem, pcm / 32768.0, digest))
    speakers = {r.speaker for r in records}
    if not speakers or len(records) != len(speakers) * len(LABELS) or {
        (r.speaker, r.label) for r in records
    } != {(s, label) for s in speakers for label in LABELS}:
        raise ValueError(f"Mỗi mã người nói cần đúng một WAV cho mỗi nhãn trong {folder}")
    return records


def segment(signal, shift_middle=0, *, method=METHOD, remove_dc=True, frame_spec=None):
    """Dải nguyên âm và khung FFT, với biên phải loại trừ."""
    x = signal - signal.mean() if remove_dc else signal
    if method == METHOD:
        length = ENDPOINT_FRAME
        starts = np.arange(0, len(x) - length + 1, ENDPOINT_HOP)
        if not starts.size:
            raise ValueError("Phân đoạn cần ít nhất 30 ms")
        windows = np.lib.stride_tricks.sliding_window_view(x, length)[starts]
        energy = np.mean((windows * ENDPOINT_WINDOW) ** 2, axis=1)
        threshold = float(energy.mean() / 2)
        # Lab đặt phép đo ở tâm. Gán một ô rộng một hop quanh mỗi tâm.
        endpoint_margin = (length - ENDPOINT_HOP) // 2
    elif method == "relative_baseline":
        length = RELATIVE_BASELINE_FRAME
        starts = np.arange(0, len(x) - length + 1, ENDPOINT_HOP)
        windows = np.lib.stride_tricks.sliding_window_view(x, length)[starts]
        energy = np.mean(windows ** 2, axis=1)
        threshold = float(energy.max() * 10 ** (BASELINE_DB / 10))
        endpoint_margin = 0
    else:
        raise ValueError(f"Phương pháp phân đoạn không hợp lệ: {method}")
    if not threshold > 0:
        raise ValueError("WAV không có biến thiên năng lượng")
    active = energy >= threshold
    indices = np.flatnonzero(active)
    runs = np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1)
    longest = max(runs, key=len)
    start = int(starts[longest[0]] + endpoint_margin)
    end = int(starts[longest[-1]] + length - endpoint_margin)
    duration = end - start
    left, right = start + duration // 3, start + (2 * duration) // 3
    # Dịch vùng giữa chỉ dùng để đo độ nhạy trên Train.
    width = right - left
    left = int(np.clip(left + shift_middle, 0, len(x) - width))
    right = left + width
    stable = x[left:right]
    if frame_spec is None:
        import json
        frame_spec = framing(json.loads((HERE.parent/"config.json").read_text()))
    frame, hop = frame_spec
    missing = max(0, frame - len(stable))
    if missing and frame_spec != LEGACY_FRAMING:
        raise ValueError(f"Vùng giữa {len(stable)} mẫu ngắn hơn frame {frame} mẫu")

    if missing:
        frames = np.pad(stable, (0, missing))[None, :]
        frame_starts = np.array([left])
    else:
        offsets = np.arange(0, len(stable) - frame + 1, hop)
        frames = np.lib.stride_tricks.sliding_window_view(stable, frame)[offsets]
        frame_starts = left + offsets
    return Segment(x, starts, energy, threshold, length, active, (start, end), (left, right),
                   frame_starts, frames, missing)


def frame_gain(seg, normalize):
    """RMS của đoạn giữa, mỗi mẫu được tính đúng một lần."""
    if not normalize:
        return 1.0
    left, right = seg.thirds
    source = seg.frames if normalize == "frame_weighted" else seg.x[left:right]
    rms = float(np.sqrt(np.mean(source ** 2)))
    if rms == 0:
        raise ValueError("Vùng ổn định không có năng lượng")
    return rms


def magnitude_frames(seg, nfft, normalize, window=None):
    taper = np.hamming(seg.frames.shape[1]) if window is None else window
    windowed = seg.frames / frame_gain(seg, normalize) * taper
    return np.abs(np.fft.fft(windowed, n=nfft, axis=1))


def feature(seg, nfft, normalize, window=None):
    return magnitude_frames(seg, nfft, normalize, window).mean(axis=0)


def centroids(features, labels):
    return np.stack([features[labels == label].mean(axis=0) for label in LABELS])


def classify(features, prototypes):
    d = np.linalg.norm(features[:, None, :] - prototypes[None, :, :], axis=-1)
    return np.asarray(LABELS)[np.argmin(d, axis=1)], d


def feature_matrix(segments, nfft, normalize, window=None):
    return np.stack([feature(seg, nfft, normalize, window) for seg in segments])


def leave_one_speaker_out(features, records, queries=None):
    speakers = np.asarray([r.speaker for r in records])
    labels = np.asarray([r.label for r in records])
    queries = features if queries is None else queries
    predictions = np.empty_like(labels)
    for speaker in np.unique(speakers):
        held = speakers == speaker
        prototypes = centroids(features[~held], labels[~held])
        predictions[held], _ = classify(queries[held], prototypes)
    return predictions
