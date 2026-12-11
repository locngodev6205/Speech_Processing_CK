"""Write reproducible Markdown summaries from the actual BT4 result files."""
from collections import Counter
import csv
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
R=ROOT/"results"


def read_csv(path):
    with path.open(encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def read_json(name):
    return json.loads((R/name).read_text())


grid=read_csv(R/"cv_grid.csv")
runs=[json.loads(p.read_text()) for p in sorted((R/"cv_folds").glob("*.json"))]
best=grid[0]
states,mixes=map(int,(best["states"],best["mixtures"]))
picked=[r for r in runs if (r["states"],r["mixtures"])==(states,mixes)]
em=read_json("final_em.json")
summary=read_json("run_summary.json")
mock=read_json("mock_cli/test_metrics.json")
pairs=read_csv(R/"confusion_pairs.csv")
speakers=read_csv(R/"validation_accuracy_by_speaker.csv")
words=read_csv(R/"validation_accuracy_by_word.csv")
st=Counter(d["status"] for d in em.values())
status=", ".join(f"{k} {v}" for k,v in st.most_common())
mock_rows=read_csv(R/"mock_cli/test_predictions.csv")
example=next((p for p in mock_rows if p["correct"]=="False"),mock_rows[0])
ranks=lambda rows,key: sorted(rows,key=lambda r:int(r["correct"])/int(r["total"]))
per_word=ranks(words,"word")
per_speaker=ranks(speakers,"speaker")
minimum=min(min(d["initialization_frames"])//r["mixtures"]
            for r in runs if "diagnostics" in r for d in r["diagnostics"].values())
folds=", ".join(f'fold {r["fold"]} {r["correct"]}/{r["total"]}' for r in picked)
baseline=next(r for r in grid if (r["states"],r["mixtures"])==("5","1"))
top=", ".join(f'{x["true_word"]} → {x["predicted_word"]} ({x["count"]})' for x in pairs[:4])
header=f'''# Kết quả thực nghiệm BT4

## Quyết định từ Train

Cross-validation đủ **{len(grid)} tổ hợp** và **{len(runs)} lượt cấu hình–fold**. Baseline 5×1 đạt **{baseline["correct"]}/{baseline["total"]} ({float(baseline["accuracy"]):.2%})**. Cao nhất là **{states} state × {mixes} Gaussian/state**, **{best["correct"]}/{best["total"]} ({float(best["accuracy"]):.2%})**. Độ lệch chuẩn giữa các fold là {100*float(best["fold_sd"]):.2f} điểm phần trăm. Kết quả theo fold gồm {folds}.

| State | Gaussian/state | Đúng/Tổng OOF | Accuracy | SD (đpt) | Tham số | Tổng thời gian fit các fold (s) | Tổng thời gian chấm các fold (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|
'''
table="\n".join(
 f'| {r["states"]} | {r["mixtures"]} | {r["correct"]}/{r["total"]} | {float(r["accuracy"]):.2%} | '
 f'{100*float(r["fold_sd"]):.2f} | {r["parameters"]} | {float(r["fit_s"]):.2f} | {float(r["infer_s"]):.3f} |'
 for r in grid)
tail=f'''

## Refit và diễn tập

- Fit 52 mô hình trên **{summary["train_wavs"]} WAV**, **{summary["train_frames"]} frame**. Trích xuất đặc trưng khoảng **{summary["feature_s"]:.2f} s**, refit mất **{summary["fit_s"]:.2f} s**. Cả 52 mô hình có lịch sử EM. Trạng thái cuối gồm {status}. Số vòng EM dao động {min(x["iterations"] for x in em.values())}–{max(x["iterations"] for x in em.values())}.
- Qua toàn lưới, nhóm mixture nhỏ nhất khi khởi tạo có ít nhất {minimum} frame. Đây là số quan sát gom ở cấp từ và phase trước EM, tương quan giữa frame có thể làm số quan sát hiệu dụng thấp hơn.
- Mock CLI dùng model fit ngoài fold 1 đạt **{mock["correct"]}/{mock["labeled"]} ({mock["accuracy"]:.2%})**. Trích xuất {mock["feature_s"]:.2f} s và chấm {mock["inference_s"]:.2f} s. Chương trình xuất đủ 52 score cho từng WAV. Đây là Validation diễn tập, mô hình cuối dùng toàn bộ Train.
- Ví dụ lỗi Mock **{example["file"]}**, nhãn thật “{example["true_word"]}”, dự đoán “{example["predicted_word"]}”, margin hai score đầu **{float(example["margin"]):.2f}**. Hai score rất khác nhau hoặc gần nhau đều chưa tương ứng với xác suất tin cậy. Đối chiếu [Forward](../outputs/05_decoding/forward.svg) và [waveform/MFCC](../outputs/07_validation/mock_error_detail.svg).
- Test chính thức chờ dữ liệu giảng viên.

## Phân bố lỗi

Các cặp nhầm thường gặp có hướng gồm **{top}**. Từ khó nhất trong bản xếp hạng là “{per_word[0]["word"]}” ({per_word[0]["correct"]}/{per_word[0]["total"]}); cao nhất là “{per_word[-1]["word"]}” ({per_word[-1]["correct"]}/{per_word[-1]["total"]}). Speaker thấp nhất là {per_speaker[0]["speaker"]} ({per_speaker[0]["correct"]}/{per_speaker[0]["total"]}), cao nhất là {per_speaker[-1]["speaker"]} ({per_speaker[-1]["correct"]}/{per_speaker[-1]["total"]}). Các nhóm đồng hạng vẫn có đầy đủ trong CSV.

Sai số trên các nhóm chưa thấy khi fit cho thấy kết quả phụ thuộc nhóm người nói. Dữ liệu chưa đủ để quy nguyên nhân cho giọng vùng miền, thiết bị hoặc cách phát âm riêng. Dùng [bảng từng từ](../results/validation_accuracy_by_word.csv), [bảng từng speaker](../results/validation_accuracy_by_speaker.csv) và [phân tích hình](EXPERIMENT_ANALYSIS.md) để kiểm tra từng nhận xét.
'''
(ROOT/"analysis/EXPERIMENT_RESULTS.md").write_text(header+table+tail,encoding="utf-8")
(ROOT/"analysis/CURRENT_STATUS.md").write_text(f"""# Trạng thái BT4

- Đã kiểm kê Train gồm 20 speaker, 52 lớp và 1.040 WAV.
- Đã chạy {len(grid)} tổ hợp với năm fold độc lập người nói. Chốt {states} state × {mixes} Gaussian/state, MFCC 39 chiều.
- OOF {best["correct"]}/{best["total"]} ({float(best["accuracy"]):.2%}). Đã refit 52 mô hình trên toàn Train.
- Đã diễn tập CLI trên fold 1, {mock["correct"]}/{mock["labeled"]} ({mock["accuracy"]:.2%}). Test chính thức chờ dữ liệu.
- [Kết quả](EXPERIMENT_RESULTS.md) · [Sản phẩm](ARTIFACT_INDEX.md) · [Chạy tại buổi thi](../QUICK_TEST.md)
""",encoding="utf-8")
