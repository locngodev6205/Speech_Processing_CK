"""Train, predict one WAV, or evaluate a supplied directory with a locked BT4 bundle."""
import argparse
import json
from pathlib import Path
from struct import error as StructError
from time import perf_counter

from src import dataset, evaluation, recognition
from src.feature_extraction import mfcc
from src.preprocessing import read_wav, segment

ROOT = Path(__file__).resolve().parent


def feature(path, cfg):
    return mfcc(segment(read_wav(path,cfg["sample_rate"]),cfg),cfg,dimensions=39)


def find_labels(directory):
    return next((parent/name for parent in (directory,directory.parent)
                 for name in ("TextLabels.docx","TextLabels.csv","TextLabels.txt")
                 if (parent/name).is_file()), None)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase",choices=("train","predict","test"),required=True)
    parser.add_argument("--data",type=Path)
    parser.add_argument("--labels",type=Path)
    parser.add_argument("--wav",type=Path)
    parser.add_argument("--model",type=Path,default=ROOT/"models/final/words.npz")
    parser.add_argument("--out",type=Path,default=ROOT/"outputs/official_test")
    parser.add_argument("--workers",type=int,default=5)
    parser.add_argument("--unlabeled",action="store_true",help="Chỉ dự đoán, kể cả tên file có mã.")
    args=parser.parse_args()
    if args.phase=="train":
        if not args.data or not args.data.is_dir():
            parser.error("train cần --data trỏ tới thư mục WAV Train")
        args.labels=args.labels or find_labels(args.data)
        if not args.labels:
            parser.error("train cần --labels TextLabels.docx")
        from src.training import train
        train(args.data,args.labels,json.loads((ROOT/"config.json").read_text()),ROOT,args.workers)
        return
    lock,models=recognition.load(args.model)
    if lock["pipeline_sha256"]!=recognition.pipeline_hash():
        raise ValueError("Pipeline hiện tại khác pipeline đi cùng mô hình")
    cfg,words=lock["config"],lock["vocabulary"]
    if args.phase=="predict":
        if not args.wav:
            parser.error("predict cần --wav")
        x=feature(args.wav,cfg)
        matrix=recognition.scores([x],models)
        result=next(evaluation.prediction_rows([dataset.Recording(args.wav,args.wav.name,"","")],words,matrix))
        print(json.dumps(dict(result,frames=len(x),scores=dict(zip(words,matrix[0]))),ensure_ascii=False))
        return
    if not args.data or not args.data.is_dir():
        parser.error("test cần --data trỏ tới thư mục WAV Test")
    label_path = args.labels or (None if args.unlabeled else find_labels(args.data))
    if label_path and dataset.vocabulary(label_path)!=words:
        raise ValueError("TextLabels Test lệch từ vựng của mô hình")
    records=list(dataset.discover(args.data,words,infer_labels=not args.unlabeled))
    if not records:
        parser.error("Không tìm thấy WAV")
    good,features,issues=[],[],[]
    start=perf_counter()
    for r in records:
        try:
            x=feature(r.path,cfg)
        except (OSError,ValueError,EOFError,StructError) as error:
            issues.append(dict(file=r.file,error=str(error)))
            continue
        good.append(r)
        features.append(x)
    feature_s=perf_counter()-start
    start=perf_counter()
    matrix=recognition.scores(features,models)
    infer_s=perf_counter()-start
    rows=list(evaluation.prediction_rows(good,words,matrix))
    metrics=evaluation.report(args.out,"test",rows,words,matrix,issues)
    metrics.update(feature_s=feature_s,inference_s=infer_s,model_kind=lock["kind"],
                   unlabeled_files=[r.file for r in good if not r.code])
    evaluation.dump(args.out/"test_metrics.json",metrics)
    accuracy="Chưa xác định" if metrics["accuracy"] is None else f'{metrics["accuracy"]:.2%}'
    (args.out/"TEST_REPORT.md").write_text(
        f'# Kết quả nhận dạng BT4\n\nModel: {lock["kind"]}\n\n'
        f'- Accuracy: {accuracy}\n- Có nhãn: {metrics["labeled"]}/{len(rows)}\n'
        f'- Lỗi đọc WAV: {len(issues)}\n- Điểm Forward của {len(models)} mô hình: test_scores.csv\n',
        encoding="utf-8")
    print(json.dumps(metrics,ensure_ascii=False))


if __name__=="__main__":
    main()
