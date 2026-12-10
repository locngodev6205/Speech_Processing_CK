"""Đối chiếu framing 25/10 và 10/2,5 bằng các vector và centroid tương ứng."""
import numpy as np

from figures import error_plot
from preprocessing_study import BASE, features, region
from vowel_fft import (BANDS, DATA, FS, LABELS, OUTPUT, centroids, classify, evaluate,
                       frame_gain, leave_one_speaker_out, load_split, segment, write_csv)


def main():
    train, test = (load_split(DATA, split) for split in ("Train", "Test"))
    train_seg, test_seg, results = evaluate(train, test)
    labels = np.array([rec.label for rec in train])
    nfft = 512
    result = results[nfft]
    length, hop = BASE[1:]
    count, shift = int(length*FS/1000), int(hop*FS/1000)
    old_window = np.hamming(count)
    old_train, old_test = (
        features([seg.x[slice(*region(seg, BASE[0]))] for seg in segs],
                 count, shift, old_window, nfft)[0]
        for segs in (train_seg, test_seg)
    )
    old_centroids = centroids(old_train, labels)
    old_labels, old_distances = classify(old_test, old_centroids)
    mask = np.fft.fftfreq(nfft, 1/FS)
    mask = np.abs(mask)
    new_window = np.hamming(train_seg[0].frames.shape[-1])
    out = OUTPUT/"framing_error_analysis"
    out.mkdir(parents=True, exist_ok=True)
    rows, band_rows = [], []
    for k, rec in enumerate(test):
        if old_labels[k] == result["predict"][k] == rec.label:
            continue
        i, j = LABELS.index(rec.label), LABELS.index(old_labels[k])
        if i == j:
            j = LABELS.index(result["predict"][k])
        new = result["distances"][k]
        old = old_distances[k]
        old_v, v = old_test[k], result["test_features"][k]
        old_delta=(old_v-old_centroids[j])**2-(old_v-old_centroids[i])**2
        delta=(v-result["prototypes"][j])**2-(v-result["prototypes"][i])**2
        rows.append(dict(file=rec.name,true=rec.label,old_prediction=old_labels[k],
                         prediction=result["predict"][k],compared_label=LABELS[j],
                         old_true_dist=old[i],old_compared_dist=old[j],true_dist=new[i],
                         compared_dist=new[j], old_margin_ratio=(old[j]-old[i])/(old[j]+old[i]),
                         margin_ratio=(new[j]-new[i])/(new[j]+new[i]),
                         frames_old=max(1, 1+(test_seg[k].thirds[1]-test_seg[k].thirds[0]-count)//shift),
                         frames_new=len(test_seg[k].frames)))
        bands = []
        for lo,hi in zip(BANDS,BANDS[1:]):
            bins=(mask>=lo) & ((mask<hi) if hi<FS/2 else (mask<=hi))
            br = dict(file=rec.name,lo_hz=lo,hi_hz=hi,old_margin_sq=float(old_delta[bins].sum()),
                      margin_sq=float(delta[bins].sum()))
            br["old_scaled_margin_sq"]=br["old_margin_sq"]/old_window.sum()**2
            br["scaled_margin_sq"]=br["margin_sq"]/new_window.sum()**2
            band_rows.append(br)
            bands.append(-br["margin_sq"])
        if rec.name=="42FQT/i.wav":
            case=dict(index=k,file=rec.name,true=rec.label,predicted=LABELS[j],delta=-float(delta.sum()),
                      band_delta=bands)
            # Tên riêng cho hình cần truy vết, tách khỏi ví dụ được chọn tự động.
            error_plot(out,rec,test_seg[k],case,nfft,result,"42FQT")
            np.testing.assert_allclose(-sum(bands), new[j]**2-new[i]**2)
    write_csv(out/"comparison_512.csv",rows)
    write_csv(out/"bands_512.csv",band_rows)
    index=next(i for i,rec in enumerate(train) if rec.name=="01MDA/a.wav")
    held=np.array([rec.speaker==train[index].speaker for rec in train])
    mean=centroids(result["train_features"][~held],labels[~held])
    pred,d=classify(result["train_features"][[index]],mean)
    print("01MDA",train_seg[index].frame_starts.tolist(),frame_gain(train_seg[index],True),pred,d)
    print("LOSO",np.count_nonzero(leave_one_speaker_out(result["train_features"],train)==labels))


if __name__=="__main__":
    main()
