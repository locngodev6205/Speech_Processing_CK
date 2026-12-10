# Chạy tại buổi thi

Mở terminal trong thư mục BT4. Trên laptop đã chuẩn bị, dùng môi trường `.venv` và xác nhận có `models/final/words.npz`. Chạy:

```bash
.venv/bin/python run.py --phase test --data "/đường/dẫn/đến/thư_mục_Test"
```

Đọc `outputs/official_test/TEST_REPORT.md`, `test_metrics.json`, `test_predictions.csv` và `test_confusion.png`. Bảng CSV mở với UTF-8. `test_scores.csv` chứa 52 điểm theo mã VC. Cột margin là hiệu hai log-likelihood cao nhất. Nếu thư mục có TextLabels, thêm `--labels "/đường/dẫn/TextLabels.docx"` để xác minh từ vựng. Mặc định đọc mã từ tên chuẩn như `X01.wav` → VC001. Nếu tên chỉ để nhận dạng tệp và không mang nhãn thật, dùng `--unlabeled`.

Nếu đã kích hoạt môi trường bằng `source .venv/bin/activate`, dùng lệnh `python` trực tiếp. Có thể chỉ định `--out "/đường/dẫn/kết_quả"` mới cho mỗi lượt. Nhận dạng WAV lẻ bằng `python run.py --phase predict --wav "/đường/dẫn/audio.wav"`. Lỗi đọc WAV và tên chưa ánh xạ nằm trong JSON. Accuracy tính trên các file đọc được và có nhãn hợp lệ. So sánh số WAV đầu vào, số đã chấm và số có nhãn trước khi báo cáo điểm.

Diễn tập bằng `--model models/mock/words.npz` trên các speaker fold 1 đã ghi trong `results/speaker_folds.csv`. Đây là Mock Validation. Tập Test chính thức sẽ được cấp tại buổi thi.
