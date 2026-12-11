# Sẵn sàng tại buổi thi

Chạy theo [QUICK_TEST](../QUICK_TEST.md) với bundle `models/final/words.npz` và thư mục Test do giảng viên cung cấp. Khóa mang config trích xuất, phiên bản thư viện, thứ tự 52 từ, seed, checksum Train và checksum pipeline. Phân lớp chỉ nạp mô hình và tính Forward.

Mock là fold Validation số 1, dùng model fit trên 16 speaker ở bốn fold còn lại. Xem [kết quả Mock](../results/mock_cli/test_metrics.json). Kết quả mô phỏng chỉ kiểm tra khâu nhận dữ liệu, dự đoán và xuất báo cáo. Test chính thức đang chờ dữ liệu.
