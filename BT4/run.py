"""Train, predict one WAV, or evaluate a supplied directory with a locked BT4 bundle."""
import argparse
import json
import sys

import numpy as np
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
        cfg=json.loads((ROOT/"config.json").read_text())
        if "official_selection" in cfg:
            from src.training import refit_locked
            refit_locked(args.data,args.labels,cfg,ROOT)
        else:
            from src.training import train
            train(args.data,args.labels,cfg,ROOT,args.workers)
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
    loaded=0
    start=perf_counter()
    for r in records:
        try:
            signal=read_wav(r.path,cfg["sample_rate"])
            loaded+=1
        except (OSError,ValueError,EOFError,StructError) as error:
            issues.append(dict(file=r.file,stage="read",error=str(error)))
            continue
        try:
            x=mfcc(segment(signal,cfg),cfg,dimensions=39)
        except (ValueError,FloatingPointError) as error:
            issues.append(dict(file=r.file,stage="features",error=str(error)))
            continue
        good.append(r)
        features.append(x)
    feature_s=perf_counter()-start
    start=perf_counter()
    try:
        matrix=recognition.scores(features,models)
    except (ValueError,FloatingPointError):
        # Isolate numerical failures per WAV while preserving all successful scores.
        scored,points=[],[]
        for r,x in zip(good,features):
            try:
                points.append(recognition.scores([x],models)[0])
                scored.append(r)
            except (ValueError,FloatingPointError) as error:
                issues.append(dict(file=r.file,stage="score",error=str(error)))
        good=scored
        matrix=np.asarray(points).reshape(-1,len(models))
    infer_s=perf_counter()-start
    rows=list(evaluation.prediction_rows(good,words,matrix))
    metrics=evaluation.report(args.out,"test",rows,words,matrix,issues)
    metrics.update(detected=len(records),read_success=loaded,feature_s=feature_s,
                   inference_s=infer_s,model_kind=lock["kind"],
                   unlabeled_files=[r.file for r in good if not r.code])
    alerts=[]
    if len(rows)<len(records):
        alerts.append(f'Chỉ chấm được {len(rows)}/{len(records)} WAV. Xem danh sách lỗi.')
    if metrics["labeled"]<len(records):
        alerts.append(f'Chỉ {metrics["labeled"]}/{len(records)} WAV có nhãn hợp lệ và được chấm. '
                      'Accuracy tính trên các WAV này.')
    metrics["warnings"]=alerts
    evaluation.dump(args.out/"test_metrics.json",metrics)
    accuracy="Chưa xác định" if metrics["accuracy"] is None else f'{metrics["accuracy"]:.2%}'
    for alert in alerts:
        print(f"CẢNH BÁO: {alert}",file=sys.stderr)
    details="".join(f'- {item["file"]} ({item["stage"]}): {item["error"]}\n' for item in issues)
    warning_text="".join(f'- **Cảnh báo** {alert}\n' for alert in alerts)
    (args.out/"TEST_REPORT.md").write_text(
        f'# Kết quả nhận dạng BT4\n\nModel: {lock["kind"]}\n\n'
        f'- Phát hiện: {len(records)} WAV\n- Đọc thành công: {loaded}\n'
        f'- Chấm được: {len(rows)}\n- Có nhãn hợp lệ và được chấm: {metrics["labeled"]}\n'
        f'- Accuracy trên WAV được chấm và có nhãn: {accuracy}\n'
        f'- Điểm Forward của {len(models)} mô hình: test_scores.csv\n'
        +warning_text+(f'\n## Tệp lỗi\n\n{details}' if details else ""),encoding="utf-8")
    print(json.dumps(metrics,ensure_ascii=False))


if __name__=="__main__":
    main()
