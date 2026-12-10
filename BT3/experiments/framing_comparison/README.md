# Framing BT3

Cấu hình chính thức dùng frame 25 ms (400 mẫu), hop 10 ms (160 mẫu), overlap 60%, NFFT 512. HMM được khóa trên Train là MFCC+Delta 26 chiều, 4 state, 1 Gaussian/state. Cấu hình cũ dùng 10 ms / 2,5 ms và khóa MFCC 13 chiều, 4 state, 1 Gaussian/state.

Chạy từ BT3 với `python run.py --phase train --data DATASET`, rồi `python run.py --phase test --data DATASET`. Thêm `--profile 10ms` cho cả hai lệnh để tái lập baseline. `python scripts/predict.py WAV` dùng mô hình chính thức. Thêm `--profile 10ms` để nghe/kiểm thử với mô hình baseline. `python scripts/lecturer_visuals.py --profile 25ms --data DATASET` tạo hình EM và Viterbi của cấu hình mới. Chạy `python experiments/framing_comparison/scripts/compare.py DATASET` và `python experiments/framing_comparison/scripts/audit.py` để tạo lại bảng đối chứng. Chạy `python experiments/framing_comparison/scripts/append_canvas.py` để nhúng hình đối chứng vào Excalidraw.

[Phân tích chi tiết](ANALYSIS.md) · [Quy trình](protocol.json) · [Bảng accuracy và thời gian](comparison.csv) · [Thay đổi từng WAV](changed_predictions.csv) · [Thống kê frame](frame_statistics.csv)

Mỗi thư mục cấu hình chứa model NPZ, khóa kèm băm Train, lưới CV, dự đoán, confusion matrix và log EM. `outputs/`, `results/`, `models/` ở gốc BT3 và tám notebook cũ là bộ tài liệu tham chiếu 10 / 2,5 ms. Đối chứng Magnitude/Power và DCT Study cũng thuộc bộ tham chiếu đó.
