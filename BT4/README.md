# BT4 – Nhận dạng tiếng nói rời rạc không phụ thuộc người nói (MFCC + GMM–HMM)

> **Trạng thái:** Đang thực hiện – chưa tích hợp vào nhánh `main`.

## Thông tin chung

- **Phụ trách:** Ngô Văn Lộc ([`@locngodev6205`](https://github.com/locngodev6205))
- **Nhánh phát triển dự kiến:** `ngovanloc` (hoặc nhánh tính năng BT4 riêng của thành viên phụ trách)
- **Phạm vi theo yêu cầu học phần:**
  - Mở rộng mô hình GMM–HMM từ bài toán 5 nguyên âm (BT3) sang bài toán nhận dạng **từ đơn rời rạc** (tập huấn luyện gồm 20 người nói có mã A–T, mỗi người 52 từ kèm `TextLabels`; tập kiểm thử do giảng viên cung cấp đầu buổi thi).
  - Đặc trưng MFCC cố định **39 chiều** (`MFCC + Δ + ΔΔ`), khảo sát số trạng thái `nStates` theo độ dài âm vị của từ và số thành phần Gaussian `nMixes ∈ {1, 2, 3}`.
  - Báo cáo độ chính xác validation/CV, đường hội tụ log-likelihood EM, ma trận nhầm lẫn và chuỗi trạng thái tối ưu Viterbi trên 5 mẫu kiểm thử ngẫu nhiên.

## Quy ước khi tích hợp vào `main`

1. Đặt toàn bộ mã nguồn, notebook, cấu hình, hình ảnh và bảng kết quả của BT4 trong thư mục `BT4/` (không sửa đổi mã nguồn hoặc kết quả của `BT1/`, `BT2/`, `BT3/`, `speech_processing/`, `results/`).
2. Tích hợp bằng `git merge --no-ff` (không squash) để bảo toàn lịch sử commit và thông tin tác giả của thành viên.
3. Sau khi merge, cập nhật `README.md` gốc (bảng kết quả, cấu trúc thư mục, hướng dẫn chạy BT4) và cập nhật báo cáo cuối kỳ tại các vị trí đã đánh dấu comment.
