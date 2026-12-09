"""BT1: một vector phổ FFT đầy đủ cho mỗi nguyên âm của mỗi người nói."""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import warnings

import numpy as np
from scipy.io import wavfile

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "Dataset_vowels"
OUTPUT = HERE / "outputs"
SPLITS = {"Train": "NguyenAmHuanLuyen-16k", "Test": "NguyenAmKiemThu-16k"}
LABELS = tuple("aeiou")
FS, FRAME, HOP = 16000, 160, 40
ENDPOINT_HOP = 160
RELATIVE_BASELINE_FRAME = 400
FFTS = (512, 1024, 2048)
WINDOW = np.hamming(FRAME)
ENDPOINT_FRAME = 480  # 30 ms, Time-domain lab §3, pp. 8–9.
ENDPOINT_WINDOW = np.hamming(ENDPOINT_FRAME)
METHOD = "lab_mean_energy"
BASELINE_DB = -20
BANDS = (0, 500, 1000, 2000, 4000, 8000)
# Mốc quan sát trên waveform + spectrogram Train, làm tròn đến 10 ms.
# Lấy đều 10 mã theo thứ tự thư mục, luân phiên a/e/i/o/u; không dùng để chọn ngưỡng.
VISUAL_BOUNDS = {
    "01MDA/a.wav": (.42, .76), "04MHB/e.wav": (.03, .46),
    "07FTC/i.wav": (.49, .76), "10MSD/o.wav": (.64, .85),
    "14FHH/u.wav": (.38, .72), "17MTH/a.wav": (.70, 1.10),
    "20MVK/e.wav": (.57, .77), "23MTL/i.wav": (.45, .81),
    "27MCM/o.wav": (1.16, 1.51), "30FTN/u.wav": (.45, .75),
}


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


def segment(signal, shift_middle=0, *, method=METHOD, remove_dc=True):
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
    missing = max(0, FRAME - len(stable))
    if missing:
        frames = np.pad(stable, (0, missing))[None, :]
        frame_starts = np.array([left])
    else:
        offsets = np.arange(0, len(stable) - FRAME + 1, HOP)
        frames = np.lib.stride_tricks.sliding_window_view(stable, FRAME)[offsets]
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


def magnitude_frames(seg, nfft, normalize, window=WINDOW):
    windowed = seg.frames / frame_gain(seg, normalize) * window
    return np.abs(np.fft.fft(windowed, n=nfft, axis=1))


def feature(seg, nfft, normalize, window=WINDOW):
    return magnitude_frames(seg, nfft, normalize, window).mean(axis=0)


def centroids(features, labels):
    return np.stack([features[labels == label].mean(axis=0) for label in LABELS])


def classify(features, prototypes):
    d = np.linalg.norm(features[:, None, :] - prototypes[None, :, :], axis=-1)
    return np.asarray(LABELS)[np.argmin(d, axis=1)], d


def feature_matrix(segments, nfft, normalize, window=WINDOW):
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


def study_train(train, reference):
    """Đối chứng từng bước bằng LOSO, với phương pháp lab đã định trước."""
    labels = np.asarray([r.label for r in train])
    baseline = [segment(r.signal, method="relative_baseline") for r in train]
    no_dc = [segment(r.signal, remove_dc=False) for r in train]
    variants = (
        ("baseline", baseline, "frame_weighted", WINDOW),
        ("chi_doi_phan_doan", reference, "frame_weighted", WINDOW),
        ("lab", reference, True, WINDOW),
        ("lab_khong_rms", reference, False, WINDOW),
        ("lab_khong_hamming_fft", reference, True, np.ones(FRAME)),
        ("lab_khong_dc", no_dc, True, WINDOW),
    )
    rows = []
    for name, segments, normalize, window in variants:
        counts = {
            f"correct_{nfft}": int(np.count_nonzero(leave_one_speaker_out(
                feature_matrix(segments, nfft, normalize, window), train) == labels))
            for nfft in FFTS
        }
        rows.append(dict(variant=name, **counts, total=len(train),
                         padded_files=sum(seg.padded > 0 for seg in segments)))
    return rows, baseline


def train_diagnostics(train, reference):
    labels = np.asarray([r.label for r in train])
    perturbations = {
        "tham_chieu": reference,
        "giua_dich_trai_20_ms": [segment(r.signal, -320) for r in train],
        "giua_dich_phai_20_ms": [segment(r.signal, 320) for r in train],
        "gain_x0.5": [segment(r.signal * .5) for r in train],
        "gain_x2": [segment(r.signal * 2) for r in train],
    }
    result = []
    for use_norm in (False, True):
        for nfft in FFTS:
            train_vectors = feature_matrix(reference, nfft, use_norm)
            reference_preds = leave_one_speaker_out(train_vectors, train)
            for name, segments in perturbations.items():
                preds = leave_one_speaker_out(
                    train_vectors, train, feature_matrix(segments, nfft, use_norm))
                result.append(dict(rms=use_norm, nfft=nfft, intervention=name,
                                   correct=int(np.count_nonzero(preds == labels)),
                                   changed=int(np.count_nonzero(preds != reference_preds)),
                                   total=len(train)))
    return result


def confusion_counts(true, predicted):
    return np.array([[np.count_nonzero((true == a) & (predicted == b)) for b in LABELS]
                     for a in LABELS])


def evaluate(train, test, train_seg=None):
    if train_seg is None:
        train_seg = [segment(r.signal) for r in train]
    test_seg = [segment(r.signal) for r in test]
    true = np.asarray([r.label for r in test])
    train_labels = np.asarray([r.label for r in train])
    results = {}
    for nfft in FFTS:
        train_features = feature_matrix(train_seg, nfft, True)
        test_features = feature_matrix(test_seg, nfft, True)
        prototypes = centroids(train_features, train_labels)
        predict, distances = classify(test_features, prototypes)
        cm = confusion_counts(true, predict)
        results[nfft] = dict(train_features=train_features, test_features=test_features,
                             prototypes=prototypes, predict=predict, distances=distances, cm=cm)
    return train_seg, test_seg, results


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def describe(records, segments):
    lengths = np.array([len(r.signal) for r in records]) / FS
    peaks = [20 * np.log10(np.max(np.abs(r.signal))) for r in records]
    return dict(files=len(records), speakers=len({r.speaker for r in records}),
                sample_rate_hz=FS, channels=1, encoding="PCM16",
                counts={label: sum(r.label == label for r in records) for label in LABELS},
                duration_seconds=dict(zip(("min", "q25", "median", "q75", "max"),
                                          np.quantile(lengths, [0, .25, .5, .75, 1]).tolist())),
                clipped_files=sum(bool(np.any((r.signal == -1) | (r.signal == 32767/32768)))
                                  for r in records),
                peak_dbfs_range=[float(np.min(peaks)), float(np.max(peaks))],
                median_vowel_ms=float(np.median([(s.bounds[1] - s.bounds[0]) * 1000 / FS
                                               for s in segments])),
                median_frames=float(np.median([len(s.frames) for s in segments])),
                range_frames=[min(len(s.frames) for s in segments),
                              max(len(s.frames) for s in segments)],
                padded_files=sum(s.padded > 0 for s in segments))


def visual_audit(train, segments, method=METHOD):
    rows = []
    for rec, seg in zip(train, segments):
        if rec.name not in VISUAL_BOUNDS:
            continue
        s, e = np.asarray(seg.bounds) / FS
        vs, ve = VISUAL_BOUNDS[rec.name]
        overlap = max(0, min(e, ve) - max(s, vs))
        rows.append(dict(method=method, file=rec.name, visual_start=vs, visual_stop=ve, ste_start=s, ste_stop=e,
                         onset_delta_ms=round(1000*(s-vs), 3),
                         offset_delta_ms=round(1000*(e-ve), 3),
                         iou=overlap/(max(e, ve)-min(s, vs)),
                         middle_inside=vs <= seg.thirds[0]/FS <= seg.thirds[1]/FS <= ve))
    return rows


def error_cases(test, best, result):
    """Lấy tối đa hai hướng nhầm thường gặp, mỗi hướng chọn mẫu gần biên nhất."""
    cm = result["cm"]
    pairs = sorted(((i, j) for i in range(5) for j in range(5) if i != j and cm[i, j]),
                   key=lambda ij: (-cm[ij], ij))
    freq = np.fft.rfftfreq(best, d=1 / FS)
    weights = np.ones(best // 2 + 1)
    weights[1:-1] = 2
    cases = []
    for i, j in pairs[:2]:
        candidates = [k for k, r in enumerate(test)
                      if r.label == LABELS[i] and result["predict"][k] == LABELS[j]]
        d = result["distances"]
        k = min(candidates, key=lambda k: (d[k, i] ** 2 - d[k, j] ** 2, test[k].name))
        v = result["test_features"][k, :len(freq)]
        a, b = result["prototypes"][[i, j], :len(freq)]
        diff = weights * ((v - a) ** 2 - (v - b) ** 2)
        bands = []
        for lower, upper in zip(BANDS, BANDS[1:]):
            mask = (freq >= lower) & ((freq < upper) if upper < FS/2 else (freq <= upper))
            bands.append(float(diff[mask].sum()))
        cases.append(dict(index=k, file=test[k].name, true=LABELS[i], predicted=LABELS[j],
                          pair_count=int(cm[i, j]), d_true=float(d[k, i]), d_pred=float(d[k, j]),
                          delta=float(diff.sum()), band_delta=bands,
                          peak_bin_hz=float(freq[np.argmax(diff)])))
    return cases


def run(root=DATA, output=OUTPUT):
    output.mkdir(parents=True, exist_ok=True)
    train = load_split(root, "Train")
    train_seg = [segment(r.signal) for r in train]
    calibration, baseline = study_train(train, train_seg)
    diagnostic_rows = train_diagnostics(train, train_seg)
    lab_row = next(row for row in calibration if row["variant"] == "lab")
    train_nfft = max(FFTS, key=lambda n: lab_row[f"correct_{n}"])
    # Phần hiệu chỉnh đã kết thúc trước khi chương trình mở Test.
    test = load_split(root, "Test")
    shared_speakers = sorted({r.speaker for r in train} & {r.speaker for r in test})
    shared_pcm = sorted({r.pcm_sha256 for r in train} & {r.pcm_sha256 for r in test})
    if shared_speakers or shared_pcm:
        raise ValueError("Phát hiện WAV hoặc mã người nói trùng giữa Train và Test")
    train_seg, test_seg, results = evaluate(train, test, train_seg)
    best = max(FFTS, key=lambda n: int(results[n]["cm"].trace()))
    cases = error_cases(test, best, results[best])
    audit = visual_audit(train, train_seg)
    old_audit = visual_audit(train, baseline, "relative_baseline")
    summary = {"visual_audit": audit, "baseline_visual_audit": old_audit,
               "train_loso": calibration, "train_selected_nfft": train_nfft,
               "test_previously_observed": True, "train": describe(train, train_seg), "test": describe(test, test_seg),
               "speaker_overlap": shared_speakers, "pcm_overlap": shared_pcm,
               "endpoint_method": METHOD, "endpoint_frame": ENDPOINT_FRAME, "endpoint_hop": ENDPOINT_HOP,
               "fft_frame": FRAME, "fft_hop": HOP, "rms": "middle_samples", "best_nfft": best,
               "error_cases": cases, "best_confusion": results[best]["cm"].tolist()}
    test_labels = np.asarray([r.label for r in test])
    train_labels = np.asarray([r.label for r in train])
    # Đối chiếu chồng lấn giữa các lớp trên Train với NFFT 512 tham chiếu đã định trước.
    loso_reference = leave_one_speaker_out(results[FFTS[0]]["train_features"], train)
    summary["train_loso_confusion_512"] = confusion_counts(train_labels, loso_reference).tolist()
    summary["prediction_agreement"] = all(
        np.array_equal(results[FFTS[0]]["predict"], results[n]["predict"]) for n in FFTS[1:])
    accuracy = []
    for nfft, result in results.items():
        correct = int(result["cm"].trace())
        baseline, _ = classify(feature_matrix(test_seg, nfft, False),
                               centroids(feature_matrix(train_seg, nfft, False), train_labels))
        baseline_correct = int(np.count_nonzero(baseline == test_labels))
        accuracy.append(dict(nfft=nfft, correct=correct, total=len(test),
                             accuracy_pct=100 * correct / len(test), report_matrix=nfft == best,
                             raw_correct=baseline_correct,
                             raw_accuracy_pct=100 * baseline_correct / len(test)))
        write_csv(output / f"predictions_{nfft}.csv", [
            dict(file=r.name, speaker=r.speaker, true=r.label, predicted=p,
                 result="Đúng" if r.label == p else "Sai",
                 **{f"d_{label}": float(value) for label, value in zip(LABELS, d)})
            for r, p, d in zip(test, result["predict"], result["distances"])
        ])
        write_csv(output / f"confusion_{nfft}.csv", [
            dict(true=label, **dict(zip(LABELS, row)))
            for label, row in zip(LABELS, result["cm"])
        ])
    write_csv(output / "accuracy.csv", accuracy)
    write_csv(output / "train_loso.csv", calibration)
    write_csv(output / "train_sensitivity.csv", diagnostic_rows)
    if audit:
        write_csv(output / "train_visual_audit.csv", audit + old_audit)
    write_csv(output / "dataset.csv", [
        dict(split=split, file=r.name, speaker=r.speaker, label=r.label,
             samples=len(r.signal), seconds=len(r.signal)/FS, pcm_sha256=r.pcm_sha256,
             onset=s.bounds[0], offset_exclusive=s.bounds[1], stable_start=s.thirds[0],
             stable_stop_exclusive=s.thirds[1], frames=len(s.frames), short_pad=s.padded,
             endpoint_threshold=s.threshold, endpoint_peak=float(s.energy.max()),
             fft_input_rms=frame_gain(s, True))
        for split, records, segments in (("Train", train, train_seg), ("Test", test, test_seg))
        for r, s in zip(records, segments)
    ])
    np.savez_compressed(output / "centroids.npz", labels=np.asarray(LABELS),
                        **{f"nfft_{n}": result["prototypes"] for n, result in results.items()})
    summary["accuracy"] = accuracy
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                         encoding="utf-8")
    from figures import make_figures
    make_figures(output / "presentation", train, test, train_seg, test_seg, results,
                 summary, calibration, diagnostic_rows)
    from presentation_evidence import build
    build(train, train_seg, output / "presentation")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    result = run(args.data, args.output)
    print(json.dumps(result["accuracy"], ensure_ascii=False, indent=2))
