# Tổng quan BT3

> **Phiên bản hiện hành** dùng frame 25 ms (400 mẫu), hop 10 ms (160 mẫu), overlap 60%. Mô hình được chọn trên 7 fold Train là MFCC+Delta 26 chiều, 4 state, 1 Gaussian/state. Kết quả CV 124/140 (88,57%) và Test 58/70 (82,86%). Test đã được sử dụng trước đó. Xem [đối chứng framing](../experiments/framing_comparison/README.md), gồm khóa, mô hình, CSV, đồ thị và cách tái lập baseline. Các số liệu 10 ms / 2,5 ms bên dưới mô tả phiên bản lịch sử.

Nhận dạng độc lập người nói cho /a e i o u/. Đề môn yêu cầu thử 13/26/39 chiều, 3/4/5 trạng thái, 1/2/3 Gaussian, xuất dự đoán từng WAV, accuracy, confusion matrix và quá trình học. Đề gốc nằm tại CK/K23KTMT_Yêu cầu bài thi CK_Phân tích phổ và nhận dạng tiếng nói.docx trong workspace. Kho công bố phần mô tả yêu cầu.

Luồng triển khai đi từ WAV 16 kHz qua phân đoạn, lấy 1/3 giữa, RMS, chia khung, MFCC hoặc đặc trưng đối chứng, sau đó dùng Forward log-likelihood của năm HMM để chọn nhãn. BT3 chứa bản sao các hàm cần thiết từ BT1.

- [src](../src) chứa các bước xử lý.
- [run.py](../run.py) điều phối Train, khóa cấu hình, Test và dựng hình.
- [notebooks](../notebooks) trình bày từng giai đoạn.
- [results](../results), [models](../models), [outputs](../outputs) lưu kết quả, tham số và hình.
- [DCT Study](../DCT_Study/README.md) phân tích riêng DCT, PCA và Log-Mel.
