"""Audit BT1 errors using the frozen 10 ms / 2.5 ms pipeline at FFT 512."""
import argparse
import csv
import json
import subprocess
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parents[2]
LABELS = tuple("aeiou")
NFFT, FS = 512, 16000
BANDS = (0, 500, 1000, 2000, 4000, 8000)
SHIFTS = (-20, -10, 0, 10, 20)
LIFTERS = (1.5, 2.0, 2.5)
FREQ = np.abs(np.fft.fftfreq(NFFT, 1 / FS))
COLORS = {"a": "#76548c", "e": "#117a65", "i": "#2175b0", "o": "#ac6742", "u": "#9d5037"}
WRONG = "#ac522f"
TRUE = "#21669a"


@dataclass
class Corpus:
    records: list
    segments: list
    paths: list
    features: np.ndarray
    labels: np.ndarray
    speakers: np.ndarray


def read_csv(path, delimiter=","):
    with path.open(encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream, delimiter=delimiter))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load(core, split):
    records = core.load_split(core.DATA, split)
    segments = [core.segment(record.signal) for record in records]
    return Corpus(
        records, segments,
        [core.DATA / core.SPLITS[split] / record.name for record in records],
        core.feature_matrix(segments, NFFT, True),
        np.asarray([r.label for r in records]), np.asarray([r.speaker for r in records]),
    )


def acoustic_tracks(paths):
    script = Path(__file__).with_name("measure.praat")
    with TemporaryDirectory(prefix="bt1-praat-") as root:
        manifest, output = Path(root) / "wavs.txt", Path(root) / "tracks.tsv"
        manifest.write_text("".join(f"{path}\n" for path in paths), encoding="utf-8")
        subprocess.run(["praat", "--no-pref-files", "--run", script, manifest, output], check=True)
        groups = [{} for _ in paths]
        for row in read_csv(output, delimiter="\t"):
            track = groups[int(row["file"]) - 1]
            key = row["measure"], int(row["setting"])
            track.setdefault(key, []).append(
                [float(row[i]) for i in ("time", "hz1", "hz2", "bw1", "bw2") if row[i]]
            )
    return [{key: np.asarray(v) for key, v in group.items()} for group in groups]


def track_in_nucleus(rows, seg, margin=0):
    if not rows.size:
        return rows
    left, right = np.asarray(seg.thirds) / FS
    start, stop = np.asarray(seg.bounds) / FS
    lo, hi = max(left, start + margin), min(right, stop - margin)
    return rows[(rows[:, 0] >= lo) & (rows[:, 0] < hi)]


def quartiles(values):
    return np.percentile(values, [25, 50, 75]).tolist() if len(values) else [None] * 3


def summarize_acoustics(track, seg):
    pitch = {}
    for floor in (60, 90):
        v = track_in_nucleus(track.get(("F0", floor), np.empty((0, 2))), seg)
        pitch[floor] = dict(n=len(v), hz=quartiles(v[:, 1]))
    f0 = pitch[60]["hz"][1]
    other = pitch[90]["hz"][1]
    duration = (seg.thirds[1] - seg.thirds[0]) / FS
    fraction = min(1, pitch[60]["n"] / (duration / .005))
    f0_ok = (pitch[60]["n"] >= 5 and fraction >= .7 and other is not None
             and abs(f0 - other) / f0 <= .10
             and (pitch[60]["hz"][2] - pitch[60]["hz"][0]) / f0 <= .12)

    burg = {}
    for ceiling in (4500, 5000, 5500, 6000):
        v = track_in_nucleus(track.get(("Burg", ceiling), np.empty((0, 5))), seg, margin=.025)
        plausible = ((v[:, 1] >= 150) & (v[:, 1] <= 1300)
                     & (v[:, 2] <= 3800) & (v[:, 2] >= v[:, 1] + 180)
                     & (v[:, 3] <= 500) & (v[:, 4] <= 700))
        accepted = v[plausible]
        burg[ceiling] = dict(n=len(v), kept=len(accepted), f1=quartiles(accepted[:, 1]),
                            f2=quartiles(accepted[:, 2]),
                            b1=quartiles(accepted[:, 3]), b2=quartiles(accepted[:, 4]))
    good = [v for v in burg.values() if v["n"] >= 5 and v["kept"] / v["n"] >= .70]
    # Evaluate cross-ceiling agreement including the endpoints of the sweep.
    # A missing F2 or a pole split can change which resonance receives the rank "2".
    f1s = [v["f1"][1] for v in good]
    f2s = [v["f2"][1] for v in good]
    f1_ok = (len(good) >= 3 and np.ptp(f1s) <= 100
             and max(v["f1"][2] - v["f1"][0] for v in good) <= 100)
    f2_ok = (len(good) >= 3 and np.ptp(f2s) <= 220
             and max(v["f2"][2] - v["f2"][0] for v in good) <= 160)
    return dict(pitch=pitch, f0=f0 if f0_ok else None, voiced_fraction=fraction,
                burg=burg, f1=float(np.median(f1s)) if f1_ok else None,
                f2=float(np.median(f2s)) if f2_ok else None)


def envelope(values, keep_ms):
    """Real cepstrum of log|FFT|; retain small quefrencies symmetrically."""
    radius = round(keep_ms * FS / 1000)
    cepstrum = np.fft.ifft(np.log(np.maximum(values, 1e-6)), axis=-1).real
    distance = np.minimum(np.arange(NFFT), NFFT - np.arange(NFFT))
    cepstrum[..., distance > radius] = 0
    return np.fft.fft(cepstrum, axis=-1).real * (20 / np.log(10))


def closest_by_label(vector, train):
    d = np.linalg.norm(train.features - vector, axis=1)
    return {label: int(np.argmin(np.where(train.labels == label, d, np.inf))) for label in LABELS}, d


def rank_row(vector, prototypes, true, wrong):
    d = np.linalg.norm(prototypes - vector, axis=1)
    return dict(predicted=LABELS[np.argmin(d)],
                delta=float(d[LABELS.index(true)] - d[LABELS.index(wrong)]),
                **{f"d_{label}": float(x) for label, x in zip(LABELS, d)})


def files_for_comparison(test, train, accepted, index, true, wrong, nearest):
    person = test.speakers[index]
    same = int(np.flatnonzero((test.speakers == person) & (test.labels == wrong))[0])
    distance = np.linalg.norm(test.features - test.features[index], axis=1)
    correct = {label: int(np.argmin(np.where(accepted & (test.labels == label), distance, np.inf)))
               for label in (true, wrong)}
    # Keep the same-speaker sample and ensure independent references are visible.
    if correct[wrong] == same:
        correct[wrong] = int(np.argmin(np.where(
            accepted & (test.labels == wrong) & (test.speakers != person), distance, np.inf)))
    return [("WAV sai", "Test", index), ("Cùng người nói", "Test", same),
            ("Test đúng – nhãn thật", "Test", correct[true]),
            ("Test đúng – nhãn dự đoán", "Test", correct[wrong]),
            ("Train gần nhất – nhãn thật", "Train", nearest[true]),
            ("Train gần nhất – nhãn dự đoán", "Train", nearest[wrong])]


def audit(core, train, test, train_ac, test_ac, official, proto, out):
    predictions, distances = core.classify(test.features, proto)
    correct = predictions == test.labels
    assert [r.name for r in test.records] == [r["file"] for r in official]
    np.testing.assert_array_equal(predictions, [r["predicted"] for r in official])
    np.testing.assert_allclose(distances, [[float(r[f"d_{label}"]) for label in LABELS]
                                          for r in official], rtol=1e-12, atol=1e-12)
    assert len(train.records) == 140 and len(test.records) == 70 and np.sum(correct) == 64
    envelopes = {cut: (envelope(test.features, cut),
                       core.centroids(envelope(train.features, cut), train.labels)) for cut in LIFTERS}
    rows, bands, shifts, smooth, neighbors, comparisons, frames = [], [], [], [], [], [], []
    ablations, bin_rows = [], []
    cases = []
    for i in sorted(np.flatnonzero(~correct), key=lambda j: (test.labels[j], predictions[j], j)):
        rec, seg = test.records[i], test.segments[i]
        name = rec.name.replace("/", "_").removesuffix(".wav")
        actual, wrong = rec.label, predictions[i]
        actual_i, wrong_i = LABELS.index(actual), LABELS.index(wrong)
        wave, vector = rec.signal, test.features[i]
        d = distances[i]
        current_ac = test_ac[i]
        nearest, all_d = closest_by_label(vector, train)
        pairwise = (vector - proto[actual_i]) ** 2 - (vector - proto[wrong_i]) ** 2
        np.testing.assert_allclose(pairwise.sum(), d[actual_i] ** 2 - d[wrong_i] ** 2)
        centers = (seg.starts + seg.endpoint_frame / 2) / FS
        mid = (centers >= seg.thirds[0] / FS) & (centers < seg.thirds[1] / FS)
        rms_frames = np.sqrt(np.mean(seg.frames ** 2, axis=1))
        coverage = int(seg.frame_starts[-1] + core.FRAME - seg.frame_starts[0] - seg.padded)
        row = dict(file=rec.name, speaker=rec.speaker, true=actual, predicted=wrong,
                   **{f"d_{label}": float(x) for label, x in zip(LABELS, d)},
                   delta=float(d[actual_i] - d[wrong_i]), delta_squared=float(pairwise.sum()),
                   raw=str(test.paths[i]), middle_audio=f"audio/official512/{name}_middle.wav",
                   voiced_audio=f"audio/official512/{name}_vowel.wav",
                   vowel_start=int(seg.bounds[0]), vowel_end=int(seg.bounds[1]),
                   middle_start=int(seg.thirds[0]), middle_end=int(seg.thirds[1]),
                   frames=len(seg.frame_starts), samples_covered=coverage, padded=seg.padded,
                   threshold=seg.threshold, n_energy_middle=int(mid.sum()),
                   n_energy_middle_above=int(seg.active[mid].sum()),
                   e_min_over_threshold=float(seg.energy[mid].min() / seg.threshold),
                   min_frame_rms_over_median=float(rms_frames.min() / np.median(rms_frames)),
                   pitch_voiced_fraction=current_ac["voiced_fraction"],
                   f0=current_ac["f0"], f1=current_ac["f1"], f2=current_ac["f2"],
                   nearest_true=train.records[nearest[actual]].name,
                   nearest_wrong=train.records[nearest[wrong]].name,
                   d_nearest_true=float(all_d[nearest[actual]]),
                   d_nearest_wrong=float(all_d[nearest[wrong]]),
                   nearest_label=train.labels[np.argmin(all_d)])
        rows.append(row)
        for start, stop, target in ((*seg.bounds, "vowel"), (*seg.thirds, "middle")):
            pcm = np.rint(wave[start:stop] * 32768).astype(np.int16)
            wavfile.write(out / f"audio/official512/{name}_{target}.wav", FS, pcm)
        for number, start in enumerate(seg.frame_starts, 1):
            frames.append(dict(file=rec.name, number=number, start=int(start),
                               end=int(start + core.FRAME - seg.padded)))
        for k, (frequency, contribution) in enumerate(zip(FREQ, pairwise)):
            bin_rows.append(dict(file=rec.name, fft_bin=k, frequency_hz=frequency,
                                 wav=float(vector[k]), centroid_true=float(proto[actual_i, k]),
                                 centroid_pred=float(proto[wrong_i, k]), delta_squared=float(contribution)))
        case_bands = []
        by_ablation = []
        for low, high in zip(BANDS[:-1], BANDS[1:]):
            mask = (FREQ >= low) & ((FREQ <= high) if high == FS / 2 else (FREQ < high))
            q = float(pairwise[mask].sum())
            case_bands.append(q)
            reduced = rank_row(vector[~mask], proto[:, ~mask], actual, wrong)
            by_ablation.append(reduced)
            ablations.append(dict(file=rec.name, remove_low_hz=low, remove_high_hz=high, **reduced))
            bands.append(dict(file=rec.name, low_hz=low, high_hz=high, bins=int(mask.sum()),
                              d2_true=float(np.sum((vector[mask] - proto[actual_i, mask]) ** 2)),
                              d2_pred=float(np.sum((vector[mask] - proto[wrong_i, mask]) ** 2)),
                              delta_squared=q))
        np.testing.assert_allclose(sum(case_bands), pairwise.sum(), atol=1e-8)

        by_shift = []
        for ms in SHIFTS:
            shifted = core.segment(wave, shift_middle=ms * FS // 1000)
            result = rank_row(core.feature(shifted, NFFT, True), proto, actual, wrong)
            by_shift.append(result)
            shifts.append(dict(file=rec.name, shift_ms=ms, start=shifted.thirds[0],
                               end=shifted.thirds[1], **result))
        assert by_shift[2]["predicted"] == wrong
        by_smooth = []
        for cut, (vectors, centroids) in envelopes.items():
            result = rank_row(vectors[i], centroids, actual, wrong)
            by_smooth.append(result)
            smooth.append(dict(file=rec.name, cutoff_ms=cut, **result))
        for rank, index in enumerate(np.argsort(all_d), 1):
            neighbors.append(dict(file=rec.name, rank=rank, train_wav=train.records[index].name,
                                  speaker=train.speakers[index], label=train.labels[index],
                                  distance=float(all_d[index]), path=str(train.paths[index])))

        comp = files_for_comparison(test, train, correct, i, actual, wrong, nearest)
        for source, split, index in comp:
            pool, ac = (test, test_ac) if split == "Test" else (train, train_ac)
            comparisons.append(dict(file=rec.name, role=source, split=split,
                                    wav=pool.records[index].name, label=pool.labels[index],
                                    prediction=predictions[index] if split == "Test" else "",
                                    path=str(pool.paths[index]),
                                    f0=ac[index]["f0"], f1=ac[index]["f1"], f2=ac[index]["f2"]))
        cases.append(dict(row=row, band=case_bands, shifts=by_shift, smooth=by_smooth,
                          cases_for_comparison=comp, index=int(i), vector=vector, pairwise=pairwise,
                          ablations=by_ablation))

    for filename, data in (("six_errors", rows), ("frequency_bands", bands),
                           ("middle_shift", shifts), ("envelope_control", smooth),
                           ("train_neighbors", neighbors), ("acoustic_comparisons", comparisons),
                           ("fft_frames", frames), ("band_ablation", ablations),
                           ("fft_bin_contributions", bin_rows)):
        write_csv(out / f"{filename}.csv", data)
    return cases, predictions, envelopes


def pitch_control(core, cases, test, proto, out):
    """Use the same FFT frame starts after resynthesis, including the unity control."""
    script = Path(__file__).with_name("shift_pitch.praat")
    with TemporaryDirectory(prefix="bt1-psola-") as root:
        folder = Path(root)
        manifest = folder / "wavs.txt"
        manifest.write_text("".join(f"{test.paths[c['index']]}\n" for c in cases), encoding="utf-8")
        subprocess.run(["praat", "--no-pref-files", "--run", script, manifest, folder], check=True)
        paths = [folder / f"{i}_{k}.wav" for i in range(1, len(cases) + 1) for k in range(3)]
        tracks = acoustic_tracks(paths)
        rows = []
        for i, case in enumerate(cases):
            row = case["row"]
            original = test.segments[case["index"]]
            for k, factor in enumerate((.8, 1., 1.2)):
                idx = 3 * i + k
                fs, pcm = wavfile.read(paths[idx])
                assert fs == FS and pcm.ndim == 1 and pcm.dtype == np.int16
                assert abs(len(pcm) - len(original.x)) <= 1
                x = pcm.astype(float) / 32768
                x -= x.mean()
                starts = original.frame_starts
                assert starts[-1] + core.FRAME <= len(x) and not original.padded
                frames = np.lib.stride_tricks.sliding_window_view(x, core.FRAME)[starts]
                seg = replace(original, x=x, frames=frames)
                measures = summarize_acoustics(tracks[idx], seg)
                vector = core.feature(seg, NFFT, True)
                rows.append(dict(file=row["file"], pitch_factor=factor, f0=measures["f0"],
                                 f1=measures["f1"], f2=measures["f2"],
                                 fft_distance_to_original=float(np.linalg.norm(vector - case["vector"])),
                                 **rank_row(vector, proto, row["true"], row["predicted"])))
    write_csv(out / "pitch_control.csv", rows)


def train_overlap(core, train, out):
    size = len(train.records)
    distance = np.linalg.norm(train.features[:, None] - train.features[None, :], axis=-1)
    distance[train.speakers[:, None] == train.speakers[None, :]] = np.inf
    closest = distance.argmin(axis=1)
    loso = core.leave_one_speaker_out(train.features, train.records)
    nn_pred = train.labels[closest]
    results = []
    for i in range(size):
        true = train.labels[i]
        same = np.min(np.where(train.labels == true, distance[i], np.inf))
        other = np.min(np.where(train.labels != true, distance[i], np.inf))
        results.append(dict(file=train.records[i].name, true=true,
                            loso_centroid=loso[i], loso_1nn=nn_pred[i],
                            d_same=float(same), d_other=float(other),
                            nearest=train.records[closest[i]].name))
    write_csv(out / "train_loso_overlap.csv", results)
    return dict(centroid=core.confusion_counts(train.labels, loso).tolist(),
                nearest=core.confusion_counts(train.labels, nn_pred).tolist())


def write_acoustics(out, train, test, train_ac, test_ac):
    rows, pitch = [], []
    for split, pool, summaries in (("Train", train, train_ac), ("Test", test, test_ac)):
        for rec, summary in zip(pool.records, summaries):
            for ceiling, v in summary["burg"].items():
                rows.append(dict(split=split, file=rec.name, label=rec.label, ceiling=ceiling,
                                 frames=v["n"], accepted=v["kept"],
                                 f1_q25=v["f1"][0], f1_med=v["f1"][1], f1_q75=v["f1"][2],
                                 f2_q25=v["f2"][0], f2_med=v["f2"][1], f2_q75=v["f2"][2],
                                 b1_med=v["b1"][1], b2_med=v["b2"][1],
                                 stable_f1=summary["f1"], stable_f2=summary["f2"]))
            for floor, v in summary["pitch"].items():
                pitch.append(dict(split=split, file=rec.name, label=rec.label, floor=floor,
                                  frames=v["n"], f0_q25=v["hz"][0], f0_med=v["hz"][1],
                                  f0_q75=v["hz"][2], stable_f0=summary["f0"],
                                  voiced_fraction_at_floor_60=summary["voiced_fraction"]))
    write_csv(out / "burg_formants.csv", rows)
    write_csv(out / "pitch_f0.csv", pitch)
    train_stats = []
    for label in LABELS:
        for measure in ("f0", "f1", "f2"):
            vals = [v[measure] for v, lab in zip(train_ac, train.labels)
                    if lab == label and v[measure] is not None]
            q25, median, q75 = quartiles(vals)
            train_stats.append(dict(label=label, measure=measure, accepted=len(vals),
                                    q25=q25, median=median, q75=q75))
    write_csv(out / "train_acoustics.csv", train_stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bt1", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    out = (args.out or args.bt1 / "outputs/error_analysis").resolve()
    (out / "audio/official512").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(exist_ok=True)
    sys.path.insert(0, str(args.bt1.resolve()))
    import vowel_fft as core
    assert (core.FS, core.FRAME, core.HOP, core.ENDPOINT_FRAME, core.ENDPOINT_HOP) == (FS, 160, 40, 480, 160)

    train, test = load(core, "Train"), load(core, "Test")
    assert not set(train.speakers) & set(test.speakers)
    model = args.bt1 / "outputs"
    with np.load(model / "centroids.npz") as centroids:
        proto = centroids["nfft_512"]
    np.testing.assert_allclose(proto, core.centroids(train.features, train.labels), rtol=1e-12, atol=1e-12)
    official = read_csv(model / "predictions_512.csv")
    train_count = len(train.records)
    tracks = acoustic_tracks(train.paths + test.paths)
    train_tracks, test_tracks = tracks[:train_count], tracks[train_count:]
    train_ac = [summarize_acoustics(t, seg) for t, seg in zip(train_tracks, train.segments)]
    test_ac = [summarize_acoustics(t, seg) for t, seg in zip(test_tracks, test.segments)]
    cases, predictions, envelopes = audit(core, train, test, train_ac, test_ac, official, proto, out)
    pitch_control(core, cases, test, proto, out)
    overlap = train_overlap(core, train, out)
    write_acoustics(out, train, test, train_ac, test_ac)
    confusion = core.confusion_counts(test.labels, predictions)
    (out / "validation.json").write_text(json.dumps(dict(
        pipeline=dict(nfft=NFFT, fft_frame=core.FRAME, fft_hop=core.HOP,
                      endpoint_frame=core.ENDPOINT_FRAME, endpoint_hop=core.ENDPOINT_HOP,
                      endpoint_method=core.METHOD),
        train=len(train.records), test=len(test.records), correct=int(confusion.trace()),
        confusion=confusion.tolist(), train_loso=overlap,
        praat=subprocess.check_output(["praat", "--version"], text=True).strip(),
        cases=[{k: case[k] for k in ("row", "band", "shifts", "smooth", "ablations")} for case in cases],
    ), ensure_ascii=False, indent=2) + "\n")
    from plot_six import make_figures
    make_figures(out / "figures", cases, train, test, train_ac, test_ac, test_tracks, proto, confusion)
    print(f"{len(cases)} lỗi được kiểm chứng, {int(confusion.trace())}/{len(test.records)} dự đoán đúng.")


if __name__ == "__main__":
    main()
