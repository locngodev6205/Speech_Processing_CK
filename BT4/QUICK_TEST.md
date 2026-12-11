# Chạy tại buổi thi

<!-- extended-bt4 -->

> Phiên bản bổ sung chọn **S9_G1, tối đa 45 vòng EM**, OOF **867/1.040 (83.37%)**, Mock **86.06%**. CLI mặc định nạp bundle mới. Các nhận xét ghi trước đợt bổ sung ở phần dưới mô tả baseline S7_G2 / 45. [So sánh trước/sau](experiments/selection/README.md) · [Lưới 24 cấu hình](experiments/extended_states/README.md) · [Giới hạn EM](experiments/em_iteration_study/README.md) · [Speaker I](experiments/speaker_I_analysis/ANALYSIS.md). Báo cáo Test ghi riêng số WAV phát hiện, đọc được, chấm được và có nhãn hợp lệ. Cảnh báo hiển thị ở terminal và TEST_REPORT.md.

<!-- extended-bt4 -->

Mở terminal trong thư mục BT4. Trên laptop đã chuẩn bị, dùng môi trường `.venv` và xác nhận có `models/final/words.npz`. Chạy:

```bash
.venv/bin/python run.py --phase test --data "/đường/dẫn/đến/thư_mục_Test"
```

Đọc `outputs/official_test/TEST_REPORT.md`, `test_metrics.json`, `test_predictions.csv` và `test_confusion.png`. Bảng CSV mở với UTF-8. `test_scores.csv` chứa 52 điểm theo mã VC. Cột margin là hiệu hai log-likelihood cao nhất. Nếu thư mục có TextLabels, thêm `--labels "/đường/dẫn/TextLabels.docx"` để xác minh từ vựng. Mặc định đọc mã từ tên chuẩn như `X01.wav` → VC001. Nếu tên chỉ để nhận dạng tệp và không mang nhãn thật, dùng `--unlabeled`.

Nếu đã kích hoạt môi trường bằng `source .venv/bin/activate`, dùng lệnh `python` trực tiếp. Có thể chỉ định `--out "/đường/dẫn/kết_quả"` mới cho mỗi lượt. Nhận dạng WAV lẻ bằng `python run.py --phase predict --wav "/đường/dẫn/audio.wav"`. Lỗi đọc WAV và tên chưa ánh xạ nằm trong JSON. Accuracy tính trên các file đọc được và có nhãn hợp lệ. So sánh số WAV đầu vào, số đã chấm và số có nhãn trước khi báo cáo điểm.

Diễn tập bằng `--model models/mock/words.npz` trên các speaker fold 1 đã ghi trong `results/speaker_folds.csv`. Đây là Mock Validation. [Kết quả Test chính thức](results/test_official/README.md) trên tập giảng viên cấp đạt **196/260 (75,38%)**.
